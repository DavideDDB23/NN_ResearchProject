"""ResNet-20 per CIFAR con 8 exit intermedi e un classifier finale. B è il batch size e C il numero di classi."""

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from eesavings.data import to_tensor_batch

# Ogni coppia è (channels, size) dopo uno dei primi 8 blocchi; size = height = width (feature map quadrate: 32×32, 16×16, 8×8).
HEAD_SHAPES = [(16, 32)] * 3 + [(32, 16)] * 3 + [(64, 8)] * 2
# Dopo il pooling 4 × 4, ogni exit fornisce 256, 512 o 1024 feature.
FEATURE_DIMS = [channels * 4 * 4 for channels, _ in HEAD_SHAPES]
N_EXITS = len(HEAD_SHAPES) + 1


# Inizializzazione e blocco residuo adattati dalla ResNet per CIFAR.
def _weights_init(module):
    """Inizializza i pesi di Conv2d e Linear con He initialization."""
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.kaiming_normal_(module.weight)


class BasicBlock(nn.Module):
    """Somma lo shortcut all'output di due convoluzioni 3 × 3 con BatchNorm."""

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.stride = stride

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.stride == 2:
            # Lo shortcut A dimezza il lato con il subsampling e raddoppia i channels senza pesi aggiuntivi.
            # Lo zero padding aggiunge 8 channels per lato nel blocco 4 e 16 per lato nel blocco 7.
            pad = x.shape[1] // 2
            x = F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, pad, pad))
        return F.relu(out + x)


class PooledHead(nn.Module):
    """La head in stile SDN combina max e average pooling su una griglia 4 × 4 prima del classifier lineare."""

    def __init__(self, channels, size, num_classes):
        super().__init__()
        self.alpha = nn.Parameter(torch.rand(1))
        # Kernel 8, 4 o 2 per ridurre feature map 32 × 32, 16 × 16 o 8 × 8 alla stessa griglia 4 × 4.
        self.max_pool = nn.MaxPool2d(size // 4)
        self.avg_pool = nn.AvgPool2d(size // 4)
        self.classifier = nn.Linear(channels * 16, num_classes)
        # Il layer confidence serve per caricare i checkpoint e riprodurre i MAC riportati.
        self.confidence = nn.Linear(channels * 16, 1)

    def forward(self, x):
        # Da (B, channels, height, width) a (B, channels, 4, 4). Il peso alpha è appreso senza vincoli.
        mixed = self.alpha * self.max_pool(x) + (1 - self.alpha) * self.avg_pool(x)
        # Il flatten produce (B, channels * 16). Il classifier restituisce i logits (B, C).
        features = mixed.flatten(1)
        # Il layer confidence produce (B, 1): conta nei MAC, ma il suo output è scartato.
        # Per l'early exit usiamo la max softmax o lo score cost-aware, entrambi ricavati dai logits.
        self.confidence(features)
        return self.classifier(features), features


class MultiExitResNet20(nn.Module):
    """Tre stage di tre blocchi residui. I primi otto blocchi hanno una head e il nono usa fc."""

    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = nn.ModuleList([BasicBlock(16, 16), BasicBlock(16, 16), BasicBlock(16, 16)])
        self.layer2 = nn.ModuleList([BasicBlock(16, 32, stride=2), BasicBlock(32, 32), BasicBlock(32, 32)])
        self.layer3 = nn.ModuleList([BasicBlock(32, 64, stride=2), BasicBlock(64, 64), BasicBlock(64, 64)])
        self.fc = nn.Linear(64, num_classes)
        # He initialization solo sul backbone. Le head create dopo mantengono l'inizializzazione di PyTorch.
        self.apply(_weights_init)

        self.heads = nn.ModuleList([PooledHead(channels, size, num_classes) for channels, size in HEAD_SHAPES])

        self.backbone_frozen = False

    def blocks(self):
        """Elenca i nove blocchi residui in ordine di esecuzione."""
        return list(self.layer1) + list(self.layer2) + list(self.layer3)

    def forward(self, x, return_features=False):
        """Restituisce i logits (B, 9, C) e, su richiesta, la lista delle otto feature pooled."""
        # Lo stem porta le immagini da (B, 3, 32, 32) a (B, 16, 32, 32).
        out = F.relu(self.bn1(self.conv1(x)))
        logits, features = [], []
        for index, block in enumerate(self.blocks()):
            out = block(out)
            if index < N_EXITS - 1:
                head_logits, head_features = self.heads[index](out)
                logits.append(head_logits)
                features.append(head_features)
        # All'exit 9 il global average pooling porta (B, 64, 8, 8) a (B, 64) prima di fc.
        pooled = F.avg_pool2d(out, out.size(3)).flatten(1)
        logits.append(self.fc(pooled))

        # Lo stack dei nove tensori (B, C) produce un tensore (B, 9, C).
        logits = torch.stack(logits, dim=1)
        if return_features:
            return logits, features
        return logits

    def backbone_modules(self):
        """Il backbone comprende anche fc, il classifier dell'exit 9."""
        return [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.fc]

    def backbone_parameters(self):
        """Raccoglie i parametri da aggiornare nella prima fase di disjoint e mixed."""
        return [parameter for module in self.backbone_modules() for parameter in module.parameters()]

    def freeze_backbone(self):
        """Blocca sia i pesi sia le statistiche delle BatchNorm del backbone."""
        self.backbone_frozen = True
        for parameter in self.backbone_parameters():
            parameter.requires_grad = False
        self.train(self.training)

    def train(self, mode=True):
        """Con il backbone frozen, model.train() deve lasciare le BatchNorm in eval anche dopo la validation."""
        super().train(mode)
        # In modalità train le BatchNorm aggiornano le running statistics anche con i pesi frozen.
        if self.backbone_frozen:
            for module in self.backbone_modules():
                module.eval()
        return self


def exit_macs(model):
    """Conta i MAC dei blocchi (9 valori), delle head (8 valori) e di fc (uno scalare)."""
    # Il profiling su una copia lascia invariati il device e la modalità train/eval di ogni layer.
    model = deepcopy(model).cpu().eval()
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    # PyTorch conta due operazioni per ogni moltiplicazione con accumulo (MAC).
    counts = {name: sum(per_operation.values()) // 2 for name, per_operation in counter.get_flop_counts().items()}
    prefix = type(model).__name__

    block_names = [f"layer{stage}.{block}" for stage in (1, 2, 3) for block in range(3)]
    block_macs = [counts[f"{prefix}.{name}"] for name in block_names]
    # Ogni immagine attraversa la convoluzione iniziale prima del primo blocco.
    block_macs[0] += counts[f"{prefix}.conv1"]
    head_macs = [counts[f"{prefix}.heads.{head}"] for head in range(N_EXITS - 1)]
    fc_macs = counts[f"{prefix}.fc"]

    # La somma delle parti deve coincidere con il totale, altrimenti i savings sarebbero errati.
    assert sum(block_macs) + sum(head_macs) + fc_macs == counts["Global"]
    return block_macs, head_macs, fc_macs


def exit_costs(model):
    """Restituisce i MAC cumulativi dei nove exit e il costo della ResNet-20 plain."""
    block_macs, head_macs, fc_macs = exit_macs(model)
    # Il costo di un exit include le head già valutate. Il nono blocco aggiunge il costo di fc.
    costs = []
    cost = 0
    for block, classifier in zip(block_macs, head_macs + [fc_macs]):
        cost += block + classifier
        costs.append(cost)
    # Il riferimento per i savings è la ResNet-20 senza le head intermedie.
    full_cost = sum(block_macs) + fc_macs
    return costs, full_cost


def default_device():
    """Sceglie la GPU NVIDIA, la GPU Apple o la CPU, in ordine di preferenza."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def predict(model, images, dataset, device, batch_size=1000, return_features=False):
    """Dalle immagini (N, 32, 32, 3) ricava i logits (N, 9, C) e, se richieste, le feature (N, 4352)."""
    model.eval()
    logits, features = [], []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = to_tensor_batch(images[start:start + batch_size], dataset).to(device)
            if return_features:
                batch_logits, batch_features = model(batch, return_features=True)
                # Le otto matrici da 256, 512 o 1024 colonne si concatenano in (B, 4352).
                features.append(torch.cat(batch_features, dim=1).cpu())
            else:
                batch_logits = model(batch)
            logits.append(batch_logits.cpu())
    return torch.cat(logits).numpy(), (torch.cat(features).numpy() if return_features else None)
