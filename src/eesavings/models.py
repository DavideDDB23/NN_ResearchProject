"""Define the 9-exit CIFAR ResNet-20 model, MAC counters, and batched inference."""

import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import init
from torch.utils.flop_counter import FlopCounterMode

N_EXITS = 9
# Flattened 4x4 pooled feature sizes for intermediate exits 1..8.
FEATURE_DIMS = [16 * 16] * 3 + [32 * 16] * 3 + [64 * 16] * 2


# ---- Imported verbatim from Yerlan Idelbayev (akamaster/pytorch_resnet_cifar10, resnet.py);
# ---- Pomponi et al. 2022 (jaryP/ConfidenceBranchNetwok, models/resnet.py, commit 405d273) derive from the same code.
def _weights_init(m):
    classname = m.__class__.__name__
    #print(classname)
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        init.kaiming_normal_(m.weight)


class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, option='A'):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            if option == 'A':
                """
                For CIFAR10 ResNet paper uses option A.
                """
                self.shortcut = LambdaLayer(lambda x:
                                            F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, planes//4, planes//4), "constant", 0))
            elif option == 'B':
                self.shortcut = nn.Sequential(
                     nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                     nn.BatchNorm2d(self.expansion * planes)
                )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out
# ---- End of imported code ----


class PooledHead(nn.Module):
    """Pool a feature map to 4x4 with a learnable max/average mix and classify it."""

    def __init__(self, channels, size, num_classes):
        super().__init__()
        # Keep alpha unconstrained to match the pooled-head design.
        self.alpha = nn.Parameter(torch.rand(1))
        # Fixed kernels match adaptive 4x4 pooling for 32x32, 16x16, and 8x8 CIFAR feature maps.
        self.max_pool = nn.MaxPool2d(size // 4)
        self.avg_pool = nn.AvgPool2d(size // 4)
        self.classifier = nn.Linear(channels * 16, num_classes)
        # Keep this unused layer so saved checkpoints load with strict=True.
        self.confidence = nn.Linear(channels * 16, 1)

    def features(self, x):
        """Return flattened 4x4 pooled features from a block output feature map."""
        mixed = self.alpha * self.max_pool(x) + (1 - self.alpha) * self.avg_pool(x)
        return mixed.flatten(1)

    def forward(self, x):
        """Return class logits, unused sigmoid confidence, and pooled features for one exit."""
        features = self.features(x)
        return self.classifier(features), torch.sigmoid(self.confidence(features)).squeeze(1), features


class MultiExitResNet20(nn.Module):
    """Wrap a 9-block CIFAR ResNet-20 backbone with 8 pooled early exits and exit 9."""

    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = nn.ModuleList([BasicBlock(16, 16), BasicBlock(16, 16), BasicBlock(16, 16)])
        self.layer2 = nn.ModuleList([BasicBlock(16, 32, stride=2), BasicBlock(32, 32), BasicBlock(32, 32)])
        self.layer3 = nn.ModuleList([BasicBlock(32, 64, stride=2), BasicBlock(64, 64), BasicBlock(64, 64)])
        self.fc = nn.Linear(64, num_classes)
        # Apply Kaiming normal init to the backbone before creating heads, matching the upstream backbone setup.
        self.apply(_weights_init)

        shapes = [(16, 32)] * 3 + [(32, 16)] * 3 + [(64, 8)] * 2
        self.heads = nn.ModuleList([PooledHead(channels, size, num_classes) for channels, size in shapes])

        self.backbone_frozen = False

    def blocks(self):
        return list(self.layer1) + list(self.layer2) + list(self.layer3)

    def forward(self, x, return_features=False):
        """Return `(B, 9, C)` logits, `(B, 9)` confidences, and optionally the 8 pooled feature tensors."""
        out = F.relu(self.bn1(self.conv1(x)))
        logits, confidences, features = [], [], []
        for index, block in enumerate(self.blocks()):
            out = block(out)
            if index < N_EXITS - 1:
                head_logits, head_confidence, head_features = self.heads[index](out)
                logits.append(head_logits)
                confidences.append(head_confidence)
                features.append(head_features)
        pooled = F.avg_pool2d(out, out.size(3)).flatten(1)
        logits.append(self.fc(pooled))
        # Fix exit-9 confidence to 1 so any threshold <= 1 always exits by exit 9.
        confidences.append(torch.ones_like(confidences[0]))

        logits, confidences = torch.stack(logits, dim=1), torch.stack(confidences, dim=1)
        if return_features:
            return logits, confidences, features
        return logits, confidences

    def backbone_modules(self):
        return [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.fc]

    def backbone_parameters(self):
        return [parameter for module in self.backbone_modules() for parameter in module.parameters()]

    def head_parameters(self):
        return list(self.heads.parameters())

    def freeze_backbone(self):
        """Disable backbone gradients and keep backbone BatchNorm layers in evaluation mode."""
        self.backbone_frozen = True
        for parameter in self.backbone_parameters():
            parameter.requires_grad = False
        self.train(self.training)

    def train(self, mode=True):
        """Set module mode while keeping frozen backbone BatchNorm statistics fixed."""
        super().train(mode)
        # Keep frozen backbone modules in eval mode so model.train() does not overwrite running BatchNorm statistics.
        if self.backbone_frozen:
            for module in self.backbone_modules():
                module.eval()
        return self


def exit_macs(model):
    """Count per-block, per-head, and final-layer MACs on one 32x32 input without mutating `model`."""
    model = copy.deepcopy(model).to("cpu").eval()
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    # FlopCounterMode counts multiply-add pairs as 2 FLOPs; divide by 2 for MACs.
    counts = {name: sum(per_operation.values()) // 2 for name, per_operation in counter.get_flop_counts().items()}
    prefix = type(model).__name__

    block_names = [f"layer{stage}.{block}" for stage in (1, 2, 3) for block in range(3)]
    block_macs = [counts[f"{prefix}.{name}"] for name in block_names]
    # Include the stem convolution in block 1 because every input executes it before exit 1.
    block_macs[0] += counts[f"{prefix}.conv1"]
    head_macs = [counts[f"{prefix}.heads.{head}"] for head in range(N_EXITS - 1)]
    fc_macs = counts[f"{prefix}.fc"]

    assert sum(block_macs) + sum(head_macs) + fc_macs == counts["Global"]
    return block_macs, head_macs, fc_macs


def exit_costs(model):
    """Return cumulative MACs for exits 1..9 and the plain backbone cost without exit heads."""
    block_macs, head_macs, fc_macs = exit_macs(model)
    costs = []
    for exit_index in range(N_EXITS):
        cost = sum(block_macs[:exit_index + 1]) + sum(head_macs[:min(exit_index + 1, N_EXITS - 1)])
        if exit_index == N_EXITS - 1:
            cost += fc_macs
        costs.append(cost)
    # Exclude intermediate heads from the reference denominator so savings measure net compute reduction.
    full_cost = sum(block_macs) + fc_macs
    return costs, full_cost


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def predict(model, images, dataset, device, batch_size=1000, return_features=False):
    """Run batched evaluation on uint8 images and return logits, confidences, and optional head features."""
    from eesavings.data import to_tensor_batch

    model.eval()
    logits, confidences, features = [], [], []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = to_tensor_batch(images[start:start + batch_size], dataset).to(device)
            if return_features:
                batch_logits, batch_confidences, batch_features = model(batch, return_features=True)
                features.append(torch.cat(batch_features, dim=1).cpu())
            else:
                batch_logits, batch_confidences = model(batch)
            logits.append(batch_logits.cpu())
            confidences.append(batch_confidences.cpu())
    outputs = [torch.cat(logits).numpy(), torch.cat(confidences).numpy()]
    if return_features:
        outputs.append(torch.cat(features).numpy())
    return tuple(outputs)
