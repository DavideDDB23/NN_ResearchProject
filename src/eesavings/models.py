"""Definisce la ResNet-20 CIFAR con 9 exit, il conteggio dei MAC e l'inferenza a batch.

Gli exit 1..8 sono PooledHead attaccate dopo i primi 8 blocchi residui; exit 9 è il
classifier finale della ResNet-20.
"""

import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import init
from torch.utils.flop_counter import FlopCounterMode

N_EXITS = 9
# Dimensione delle feature flattened (canali x 4 x 4) degli exit intermedi 1..8: 256, 512 o 1024.
FEATURE_DIMS = [16 * 16] * 3 + [32 * 16] * 3 + [64 * 16] * 2


# Codice copiato senza modifiche da Yerlan Idelbayev, anche Pomponi (jaryP/ConfidenceBranchNetwok, models/resnet.py) parte dallo stesso codice.

# Initialization Kaiming normal dei weight di ogni Linear e Conv2d (applicata con model.apply).
def _weights_init(m):
    classname = m.__class__.__name__
    #print(classname)
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        init.kaiming_normal_(m.weight)


# Modulo che applica una funzione qualsiasi a x: serve allo shortcut option A di BasicBlock.
class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)


# Blocco residuo della ResNet-20: due conv 3x3 con BatchNorm più lo shortcut. Quando cambiano risoluzione o canali,
# l'option A dimezza la feature map (x[:, :, ::2, ::2]) (fa subsampling) e aggiunge zero padding, senza parametri trainable.
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, option='A'):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        # Cambio dimensione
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
# ---- Fine del codice copiato ----


# Exit head intermedia (pooled head di Kubaty): porta la feature map a 4x4 con un mix apprendibile
# di max e average pooling, poi la classifica con un layer lineare.
class PooledHead(nn.Module):

    # Crea alpha, i due pooling, il classifier e il layer confidence (non usato).
    def __init__(self, channels, size, num_classes):
        super().__init__()
        # alpha non è vincolato in [0, 1], come nel design originale della pooled head.
        self.alpha = nn.Parameter(torch.rand(1))
        # Kernel fisso size // 4 (8, 4 o 2): su feature map 32x32, 16x16 e 8x8 l'output è sempre 4x4,
        # come con un adaptive pooling 4x4.
        self.max_pool = nn.MaxPool2d(size // 4)
        self.avg_pool = nn.AvgPool2d(size // 4)
        self.classifier = nn.Linear(channels * 16, num_classes)
        # Layer non usato, tenuto solo perché i checkpoint salvati si carichino con strict=True.
        self.confidence = nn.Linear(channels * 16, 1)

    # Feature pooled di un exit: (B, canali, size, size) -> mix 4x4 (B, canali, 4, 4) -> flattened (B, canali * 16).
    def features(self, x):
        mixed = self.alpha * self.max_pool(x) + (1 - self.alpha) * self.avg_pool(x)
        return mixed.flatten(1)

    # Restituisce logits (B, C), la confidence sigmoid non usata (B,) e le feature pooled (B, canali * 16).
    def forward(self, x):
        features = self.features(x)
        return self.classifier(features), torch.sigmoid(self.confidence(features)).squeeze(1), features


# ResNet-20 CIFAR con 9 blocchi residui: dopo i blocchi 1..8 c'è una PooledHead (exit 1..8),
# dopo il blocco 9 ci sono average pooling e fc, cioè exit 9 (il classifier originale).
class MultiExitResNet20(nn.Module):

    # Costruisce stem, i 3 stage da 3 blocchi (16, 32 e 64 canali), fc e le 8 exit head.
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = nn.ModuleList([BasicBlock(16, 16), BasicBlock(16, 16), BasicBlock(16, 16)])
        self.layer2 = nn.ModuleList([BasicBlock(16, 32, stride=2), BasicBlock(32, 32), BasicBlock(32, 32)])
        self.layer3 = nn.ModuleList([BasicBlock(32, 64, stride=2), BasicBlock(64, 64), BasicBlock(64, 64)])
        self.fc = nn.Linear(64, num_classes)
        # Kaiming normal sul backbone, come nel codice originale; le head, create dopo,
        # restano con l'initialization di default di PyTorch.
        self.apply(_weights_init)

        # (canali, lato della feature map) dopo i blocchi 1..8: 32x32 nel primo stage, 16x16 nel secondo, 8x8 nel terzo.
        shapes = [(16, 32)] * 3 + [(32, 16)] * 3 + [(64, 8)] * 2
        self.heads = nn.ModuleList([PooledHead(channels, size, num_classes) for channels, size in shapes])

        # Diventa True con freeze_backbone (fase "heads" del regime disjoint).
        self.backbone_frozen = False

    # Flattened list dei 9 blocchi residui, nell'ordine in cui vengono eseguiti.
    def blocks(self):
        return list(self.layer1) + list(self.layer2) + list(self.layer3)

    # Restituisce logits (B, 9, C) e confidence (B, 9); con return_features=True anche la lista delle 8 feature pooled.
    def forward(self, x, return_features=False):
        # Stem: conv 3x3 da 3 a 16 canali, (B, 3, 32, 32) -> (B, 16, 32, 32).
        out = F.relu(self.bn1(self.conv1(x)))
        logits, confidences, features = [], [], []
        for index, block in enumerate(self.blocks()):
            out = block(out)
            # Dopo ciascuno dei blocchi 1..8 si calcola l'exit corrispondente; il blocco 9 non ha head.
            if index < N_EXITS - 1:
                head_logits, head_confidence, head_features = self.heads[index](out)
                logits.append(head_logits)
                confidences.append(head_confidence)
                features.append(head_features)
        # Exit 9: average pooling globale (B, 64, 8, 8) -> (B, 64), poi fc.
        pooled = F.avg_pool2d(out, out.size(3)).flatten(1)
        logits.append(self.fc(pooled))
        # La confidence di exit 9 vale sempre 1: con una threshold <= 1 ogni input esce al più tardi a exit 9.
        confidences.append(torch.ones_like(confidences[0]))

        # Liste di 9 elementi con shape (B, C) e (B,) -> tensor (B, 9, C) e (B, 9).
        logits, confidences = torch.stack(logits, dim=1), torch.stack(confidences, dim=1)
        if return_features:
            return logits, confidences, features
        return logits, confidences

    # Moduli del backbone, incluso fc (exit 9): tutto tranne le 8 head intermedie.
    def backbone_modules(self):
        return [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.fc]

    # Parametri del backbone (trained nella fase "backbone").
    def backbone_parameters(self):
        return [parameter for module in self.backbone_modules() for parameter in module.parameters()]

    # Parametri delle 8 head intermedie (trained nella fase "heads").
    def head_parameters(self):
        return list(self.heads.parameters())

    # Freeze del backbone: niente gradient sui suoi weight e BatchNorm del backbone sempre in eval.
    def freeze_backbone(self):
        self.backbone_frozen = True
        for parameter in self.backbone_parameters():
            parameter.requires_grad = False
        # Richiama train con la modalità attuale per mettere subito in eval i moduli del backbone.
        self.train(self.training)

    # Override di nn.Module.train: con il backbone frozen tiene i suoi moduli in eval anche dopo model.train().
    def train(self, mode=True):
        super().train(mode)
        # Senza questo override, model.train() rimetterebbe in training le BatchNorm del backbone e il forward
        # aggiornerebbe running_mean e running_var anche con i weight frozen.
        if self.backbone_frozen:
            for module in self.backbone_modules():
                module.eval()
        return self


# Conta i MAC di ogni blocco, di ogni head intermedia e di fc su un input 32x32, lavorando su una copia del model.
# Restituisce (block_macs con 9 valori, head_macs con 8 valori, fc_macs).
def exit_macs(model):
    model = copy.deepcopy(model).to("cpu").eval()
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    # FlopCounterMode conta ogni multiply-add come 2 FLOPs: dividiamo per 2 per avere i MAC.
    # counts ha una voce per ogni modulo, con nomi come "MultiExitResNet20.layer1.0", più il totale "Global".
    counts = {name: sum(per_operation.values()) // 2 for name, per_operation in counter.get_flop_counts().items()}
    prefix = type(model).__name__

    block_names = [f"layer{stage}.{block}" for stage in (1, 2, 3) for block in range(3)]
    block_macs = [counts[f"{prefix}.{name}"] for name in block_names]
    # La conv dello stem viene sommata al blocco 1, perché ogni input la esegue prima di exit 1.
    block_macs[0] += counts[f"{prefix}.conv1"]
    head_macs = [counts[f"{prefix}.heads.{head}"] for head in range(N_EXITS - 1)]
    fc_macs = counts[f"{prefix}.fc"]

    # Controllo: blocchi, head e fc devono sommare esattamente al totale contato da FlopCounterMode.
    assert sum(block_macs) + sum(head_macs) + fc_macs == counts["Global"]
    return block_macs, head_macs, fc_macs


# Restituisce i MAC cumulativi per uscire a ogni exit 1..9 e il costo della ResNet-20 plain senza head intermedie.
def exit_costs(model):
    block_macs, head_macs, fc_macs = exit_macs(model)
    costs = []
    for exit_index in range(N_EXITS):
        # Uscire all'exit l costa i blocchi 1..l più le head 1..l già calcolate (al massimo 8); exit 9 aggiunge fc.
        cost = sum(block_macs[:exit_index + 1]) + sum(head_macs[:min(exit_index + 1, N_EXITS - 1)])
        if exit_index == N_EXITS - 1:
            cost += fc_macs
        costs.append(cost)
    # Il denominatore esclude le head intermedie: i savings misurano il risparmio netto rispetto alla ResNet-20 plain.
    full_cost = sum(block_macs) + fc_macs
    return costs, full_cost


# Sceglie il device disponibile, in quest'ordine: GPU CUDA, GPU Apple (MPS), CPU.
def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Esegue la network a batch su immagini uint8 (N, 32, 32, 3) e restituisce logits (N, 9, C), confidence (N, 9)
# e, se richiesto, le feature delle 8 head concatenate in (N, 4352).
def predict(model, images, dataset, device, batch_size=1000, return_features=False):
    # Import dentro la funzione: data.py viene caricato solo quando si chiama predict.
    from eesavings.data import to_tensor_batch

    model.eval()
    logits, confidences, features = [], [], []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = to_tensor_batch(images[start:start + batch_size], dataset).to(device)
            if return_features:
                batch_logits, batch_confidences, batch_features = model(batch, return_features=True)
                # Le 8 feature, da 256 a 1024 colonne ciascuna, diventano un'unica matrice (B, 4352).
                features.append(torch.cat(batch_features, dim=1).cpu())
            else:
                batch_logits, batch_confidences = model(batch)
            logits.append(batch_logits.cpu())
            confidences.append(batch_confidences.cpu())
    # I risultati dei singoli batch vengono concatenati sull'asse 0 e convertiti in array numpy.
    outputs = [torch.cat(logits).numpy(), torch.cat(confidences).numpy()]
    if return_features:
        outputs.append(torch.cat(features).numpy())
    return tuple(outputs)
