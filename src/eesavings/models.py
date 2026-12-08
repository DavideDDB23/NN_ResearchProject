# Multi exit ResNet20 for CIFAR.
#
# Backbone: the CIFAR ResNet-20 of He et al. 2016 with option A shortcuts, imported verbatim from Yerlan Idelbayev
# (akamaster/pytorch_resnet_cifar10, resnet.py); Pomponi et al. 2022 (jaryP/ConfidenceBranchNetwok, models/resnet.py,
# commit 405d273) derive their ResNet-20 backbone from the same code with identical layer names (conv1, bn1, layer1..3),
# so checkpoints stay compatible.
#
# Exits: one after each of the 9 residual blocks.
#   - exits 1..8: pooled head following Kubaty et al. 2025
#     (kamadforge/early-exit-benchmark, architectures/early_exits/heads.py, "pooled_head" = SDN pooling):
#     a learnable mix of max and average pooling down to 4x4, flatten, one linear layer.
#     We add a confidence unit (one linear output and a sigmoid) on the same features, as in Pomponi et al. 2022.
#   - exit 9: the usual global average pooling and linear layer, so the backbone alone is a standard ResNet-20.

import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import init
from torch.utils.flop_counter import FlopCounterMode

N_EXITS = 9
# size of the features of the pooled heads of exits 1..8 (channels x 4 x 4)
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
    # SDN pooling (Kubaty et al. 2025): alpha * maxpool + (1 - alpha) * avgpool down to 4x4 with unconstrained alpha.
    # Uses fixed pool kernels (8, 4, 2 for 32x32, 16x16, 8x8 feature maps), matching adaptive pooling to 4x4.
    def __init__(self, channels, size, num_classes):
        super().__init__()
        self.alpha = nn.Parameter(torch.rand(1))
        self.max_pool = nn.MaxPool2d(size // 4)
        self.avg_pool = nn.AvgPool2d(size // 4)
        self.classifier = nn.Linear(channels * 16, num_classes)
        # Inherited from Pomponi et al. 2022 and kept so the 24 saved checkpoints load with strict=True;
        # all evaluations use max_softmax on the classifier logits instead.
        self.confidence = nn.Linear(channels * 16, 1)

    def features(self, x):
        mixed = self.alpha * self.max_pool(x) + (1 - self.alpha) * self.avg_pool(x)
        return mixed.flatten(1)

    def forward(self, x):
        features = self.features(x)
        return self.classifier(features), torch.sigmoid(self.confidence(features)).squeeze(1), features


class MultiExitResNet20(nn.Module):
    # Standard 9-block CIFAR ResNet-20 with a PooledHead after blocks 1..8 and the plain GAP + fc head as exit 9.
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = nn.ModuleList([BasicBlock(16, 16), BasicBlock(16, 16), BasicBlock(16, 16)])
        self.layer2 = nn.ModuleList([BasicBlock(16, 32, stride=2), BasicBlock(32, 32), BasicBlock(32, 32)])
        self.layer3 = nn.ModuleList([BasicBlock(32, 64, stride=2), BasicBlock(64, 64), BasicBlock(64, 64)])
        self.fc = nn.Linear(64, num_classes)  # exit 9
        self.apply(_weights_init)

        # Heads of exits 1..8: (channels, spatial size) after each of the first 8 residual blocks
        shapes = [(16, 32)] * 3 + [(32, 16)] * 3 + [(64, 8)] * 2
        self.heads = nn.ModuleList([PooledHead(channels, size, num_classes) for channels, size in shapes])

        self.backbone_frozen = False

    def blocks(self):
        return list(self.layer1) + list(self.layer2) + list(self.layer3)

    def forward(self, x, return_features=False):
        # Returns logits (B, 9, C) and confidences (B, 9) with exit 9 fixed to 1.
        # With return_features=True also returns the list of 8 pooled-head feature tensors (B, 256/512/1024).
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
        confidences.append(torch.ones_like(confidences[0]))

        logits, confidences = torch.stack(logits, dim=1), torch.stack(confidences, dim=1)
        if return_features:
            return logits, confidences, features
        return logits, confidences

    # Parameter groups for the backbone (including exit 9) and for intermediate heads 1..8
    def backbone_modules(self):
        return [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.fc]

    def backbone_parameters(self):
        return [parameter for module in self.backbone_modules() for parameter in module.parameters()]

    def head_parameters(self):
        return list(self.heads.parameters())

    def freeze_backbone(self):
        # Used in the "heads" phase (disjoint regime): stop backbone gradients and keep its BatchNorm in eval mode
        self.backbone_frozen = True
        for parameter in self.backbone_parameters():
            parameter.requires_grad = False
        self.train(self.training)

    def train(self, mode=True):
        # Keep frozen backbone BatchNorm layers in eval mode even when model.train() is called
        super().train(mode)
        if self.backbone_frozen:
            for module in self.backbone_modules():
                module.eval()
        return self


def exit_macs(model):
    # Count per-block and per-head MACs on one 32x32 input via FlopCounterMode (1 MAC = 2 FLOPs, conv + linear only).
    # Returns (block_macs[9], head_macs[8], fc_macs) without mutating the caller's model.
    model = copy.deepcopy(model).to("cpu").eval()
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    counts = {name: sum(per_operation.values()) // 2 for name, per_operation in counter.get_flop_counts().items()}
    prefix = type(model).__name__

    block_names = [f"layer{stage}.{block}" for stage in (1, 2, 3) for block in range(3)]
    block_macs = [counts[f"{prefix}.{name}"] for name in block_names]
    block_macs[0] += counts[f"{prefix}.conv1"]  # the stem conv1 is paid by every input
    head_macs = [counts[f"{prefix}.heads.{head}"] for head in range(N_EXITS - 1)]
    fc_macs = counts[f"{prefix}.fc"]

    assert sum(block_macs) + sum(head_macs) + fc_macs == counts["Global"]
    return block_macs, head_macs, fc_macs


def exit_costs(model):
    # Cumulative MACs for leaving at each exit 1..9 (blocks 1..l + heads 1..l; exit 9 also pays fc).
    # full_cost is the plain ResNet-20 without intermediate heads, used as the baseline for compute savings.
    block_macs, head_macs, fc_macs = exit_macs(model)
    costs = []
    for exit_index in range(N_EXITS):
        cost = sum(block_macs[:exit_index + 1]) + sum(head_macs[:min(exit_index + 1, N_EXITS - 1)])
        if exit_index == N_EXITS - 1:
            cost += fc_macs
        costs.append(cost)
    full_cost = sum(block_macs) + fc_macs
    return costs, full_cost


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def predict(model, images, dataset, device, batch_size=1000, return_features=False):
    # images: uint8 (N, 32, 32, 3). Returns logits (N, 9, C) float32, confidences (N, 9) float32
    # and, if asked, the concatenated pooled-head features (N, 4352) float32 (exits 1..8).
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
