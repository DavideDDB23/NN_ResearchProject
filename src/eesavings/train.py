"""Training delle ResNet-20 multi-exit. B è il batch size e C il numero di classi. Ciascuno dei quattro regimi dura in totale 320 epoche."""

import os

import torch
import torch.nn.functional as F

from eesavings.models import N_EXITS

PHASES = ["backbone", "all", "all_sd", "heads"]

LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4

# Nella self-distillation alpha è il peso della KL e tau è la temperatura della softmax.
SD_ALPHA = 0.5
SD_TAU = 3.0


def joint_loss(logits, labels):
    """Fa la media delle cross-entropy, una per exit, dando a tutte lo stesso peso."""
    # Dai logits (B, 9, C) o (B, 8, C) si seleziona un exit alla volta, di shape (B, C).
    return torch.stack([F.cross_entropy(logits[:, exit_index], labels) for exit_index in range(logits.shape[1])]).mean()


def self_distillation_loss(logits, labels, alpha=SD_ALPHA, tau=SD_TAU):
    """Nella self-distillation gli exit 1–8 imparano sia dalle label sia dalla distribuzione dell'exit 9."""
    # Il teacher è la softmax dell'exit 9, di shape (B, C). detach blocca il gradiente della KL verso il teacher.
    teacher = F.softmax(logits[:, -1].detach() / tau, dim=1)
    losses = []
    for exit_index in range(logits.shape[1] - 1):
        cross_entropy = F.cross_entropy(logits[:, exit_index], labels)
        # kl_div riceve la log-softmax dello student e le probabilità del teacher. Calcola KL(teacher || student).
        distillation = F.kl_div(F.log_softmax(logits[:, exit_index] / tau, dim=1), teacher, reduction="batchmean")
        # Il fattore tau² compensa la riduzione del gradiente dovuta alla temperatura.
        losses.append((1 - alpha) * cross_entropy + alpha * tau ** 2 * distillation)
    # L'exit 9 usa solo la cross-entropy. Si fa la media delle nove loss scalari.
    losses.append(F.cross_entropy(logits[:, -1], labels))
    return torch.stack(losses).mean()


def phase_loss(phase, logits, labels):
    """Sceglie quali exit contribuiscono alla loss in questa fase del training."""
    if phase == "backbone":
        # La prima fase di disjoint e mixed addestra solo il backbone, compreso il classifier finale.
        return F.cross_entropy(logits[:, -1], labels)
    if phase == "all":
        return joint_loss(logits, labels)
    if phase == "all_sd":
        return self_distillation_loss(logits, labels)
    if phase == "heads":
        # Il classifier finale appartiene al backbone frozen e resta escluso dalla loss delle head.
        return joint_loss(logits[:, :-1], labels)
    raise ValueError(phase)


@torch.no_grad()
def accuracy_per_exit(model, loader, device):
    """Misura l'accuracy top-1 di ciascun exit sul validation set."""
    model.eval()
    correct = torch.zeros(N_EXITS, dtype=torch.long, device=device)
    total = 0
    for images, labels in loader:
        # L'argmax sull'asse delle C classi trasforma i logits (B, 9, C) in predizioni (B, 9).
        predictions = model(images.to(device)).argmax(dim=2)
        # Si confrontano le classi (B, 9) con le label (B, 1). La somma restituisce nove conteggi (9,).
        correct += (predictions == labels.to(device)[:, None]).sum(dim=0)
        total += len(labels)
    return (correct.float() / total).tolist()


def train_phase(model, phase, train_loader, val_loader, epochs, device, seed):
    """Esegue una fase di training e printa loss e accuracy a ogni epoca."""
    # Il seed di fase rende riproducibile l'ordine dei batch anche quando si riusa il checkpoint del backbone.
    phase_seed = 1000 * seed + PHASES.index(phase)
    torch.manual_seed(phase_seed)
    train_loader.generator.manual_seed(phase_seed)
    if phase == "heads":
        model.freeze_backbone()
        parameters = model.heads.parameters()
    elif phase == "backbone":
        parameters = model.backbone_parameters()
    else:
        parameters = model.parameters()
    optimizer = torch.optim.SGD(parameters, lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    # Il learning rate si divide per dieci a metà fase e poi a tre quarti.
    milestones = [max(1, epochs // 2), max(1, (3 * epochs) // 4)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    for epoch in range(1, epochs + 1):
        # Dopo la validation si riattiva il training, comprese le BatchNorm dei layer da addestrare.
        model.train()
        total_loss, n_seen = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            # Un batch produce i logits di tutti gli exit, di shape (B, 9, C).
            logits = model(images)
            loss = phase_loss(phase, logits, labels)
            # PyTorch accumula i gradienti a ogni backward. Qui ogni step usa solo il batch corrente.
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # Per la media dell'epoca ogni immagine deve pesare allo stesso modo, anche nell'ultimo batch.
            total_loss += loss.item() * len(labels)
            n_seen += len(labels)
        scheduler.step()
        val_accuracy = accuracy_per_exit(model, val_loader, device)
        print(f"{phase} epoch {epoch}/{epochs} loss {total_loss / n_seen:.3f} "
              f"val acc exit 1 {val_accuracy[0]:.3f} exit 9 {val_accuracy[-1]:.3f}", flush=True)


def save_model(model, path):
    """Scrive prima un file temporaneo per evitare di lasciare pesi incompleti."""
    temporary_path = path + ".tmp"
    torch.save(model.state_dict(), temporary_path)
    os.replace(temporary_path, path)


def load_model(model, path):
    """Carica sulla CPU i pesi salvati e li assegna alla rete."""
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def train_backbone(make_model, train_loader, val_loader, epochs, device, backbone_dir, seed):
    """Addestra una sola volta il backbone condiviso da disjoint e mixed."""
    backbone_path = os.path.join(backbone_dir, "model.pt")
    if os.path.exists(backbone_path):
        return
    os.makedirs(backbone_dir, exist_ok=True)
    model = make_model().to(device)
    train_phase(model, "backbone", train_loader, val_loader, epochs, device, seed)
    save_model(model, backbone_path)


def train_regime(make_model, regime, train_loader, val_loader, epochs, device, run_dir, backbone_dir, seed):
    """Esegue le fasi del regime scelto e salva i pesi finali."""
    os.makedirs(run_dir, exist_ok=True)

    # joint e joint_sd addestrano tutti gli exit in una sola fase.
    if regime in ("joint", "joint_sd"):
        model = make_model().to(device)
        phase = "all" if regime == "joint" else "all_sd"
        train_phase(model, phase, train_loader, val_loader, 2 * epochs, device, seed)
    else:
        # disjoint e mixed partono dagli stessi pesi. Solo mixed riaddestra anche il backbone.
        train_backbone(make_model, train_loader, val_loader, epochs, device, backbone_dir, seed=seed)
        model = load_model(make_model(), os.path.join(backbone_dir, "model.pt")).to(device)
        phase = "heads" if regime == "disjoint" else "all"
        train_phase(model, phase, train_loader, val_loader, epochs, device, seed)

    save_model(model, os.path.join(run_dir, "model.pt"))
