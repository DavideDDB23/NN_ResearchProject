"""Wrap a frozen pretrained ResNet-50 with eight linear early-exit heads and MAC counting."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
from torchvision.models import ResNet50_Weights, resnet50

# 1-based positions among ResNet-50's 16 bottleneck blocks; block 16 is exit 9.
EXIT_BLOCKS = [2, 4, 6, 8, 10, 12, 14, 15]
N_CLASSES = 1000


class ResNet50Exits(nn.Module):
    """Attach eight global-average-pooled linear exit heads to a pretrained ResNet-50 backbone."""

    def __init__(self, pretrained=True):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.blocks = nn.ModuleList(
            list(backbone.layer1) + list(backbone.layer2) + list(backbone.layer3) + list(backbone.layer4)
        )
        self.fc = backbone.fc
        self.heads = nn.ModuleList(
            [nn.Linear(self.blocks[block_num - 1].conv3.out_channels, N_CLASSES) for block_num in EXIT_BLOCKS]
        )

    def features(self, images):
        """Return global-average-pooled feature tensors for exits 1..8 and the final block."""
        out = self.stem(images)
        head_features = []
        for block_num, block in enumerate(self.blocks, 1):
            out = block(out)
            if block_num in EXIT_BLOCKS:
                head_features.append(out.mean(dim=(2, 3)))
        return head_features, out.mean(dim=(2, 3))

    def forward(self, images):
        """Return `(B, 9, 1000)` logits for exits 1..8 and the pretrained exit 9."""
        head_features, final_features = self.features(images)
        head_logits = [head(features) for head, features in zip(self.heads, head_features)]
        return torch.stack(head_logits + [self.fc(final_features)], dim=1)

    def plain(self, images):
        """Run plain ResNet-50 without intermediate exit heads as the MAC reference."""
        out = self.stem(images)
        for block in self.blocks:
            out = block(out)
        return self.fc(out.mean(dim=(2, 3)))

    def early_exit(self, images, stop):
        """Run up to 0-indexed exit `stop` (`8` = exit 9), evaluating intermediate heads along the way."""
        out = self.stem(images)
        head_index = 0
        for block_num, block in enumerate(self.blocks, 1):
            out = block(out)
            if block_num in EXIT_BLOCKS:
                score = F.softmax(self.heads[head_index](out.mean(dim=(2, 3))), dim=1).max().item()
                # `score > 2.0` is never true; it keeps softmax and max ops in the FLOP counter trace.
                if head_index == stop or score > 2.0:
                    return head_index
                head_index += 1
        return self.fc(out.mean(dim=(2, 3))).argmax(1).item()


def mac_fractions(model, size=224):
    """Return cumulative FLOP ratios for exits 1..9 relative to `model.plain`, and total plain FLOPs."""
    sample = torch.zeros(1, 3, size, size)
    model.eval()
    with torch.no_grad():
        with FlopCounterMode(display=False) as counter:
            model.plain(sample)
        total = counter.get_total_flops()
        fractions = []
        for stop in range(9):
            with FlopCounterMode(display=False) as counter:
                model.early_exit(sample, stop)
            fractions.append(counter.get_total_flops() / total)
    return fractions, total
