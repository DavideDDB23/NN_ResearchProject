"""Train multi-exit ResNet-20 models under four exit training regimes.

Each regime runs for `2 * epochs` total epochs, with `disjoint` and `mixed`
sharing the phase-1 backbone checkpoint per dataset and seed.
"""

import csv
import os
import time

import torch
import torch.nn.functional as F

REGIMES = ["joint", "disjoint", "mixed", "joint_sd"]
PHASES = ["backbone", "all", "all_sd", "heads"]

# SGD schedule parameters for every training phase.
LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4

# Self-distillation protocol parameters.
SD_ALPHA = 0.5
SD_TAU = 3.0


def joint_loss(logits, labels, exits=None):
    """Return the mean cross-entropy across the selected exits, or all exits by default."""
    if exits is None:
        exits = range(logits.shape[1])
    return torch.stack([F.cross_entropy(logits[:, exit_index], labels) for exit_index in exits]).mean()


def self_distillation_loss(logits, labels, alpha=SD_ALPHA, tau=SD_TAU):
    """Return the mean loss over all exits with KL distillation from exit 9 to exits 1..8."""
    # Detach exit 9 so distillation gradients do not pull the teacher towards weaker early exits.
    teacher = F.softmax(logits[:, -1].detach() / tau, dim=1)
    losses = []
    for exit_index in range(logits.shape[1] - 1):
        cross_entropy = F.cross_entropy(logits[:, exit_index], labels)
        distillation = F.kl_div(F.log_softmax(logits[:, exit_index] / tau, dim=1), teacher, reduction="batchmean")
        # Multiply KL by tau^2 to restore gradient scale after temperature scaling.
        losses.append((1 - alpha) * cross_entropy + alpha * tau ** 2 * distillation)
    losses.append(F.cross_entropy(logits[:, -1], labels))
    return torch.stack(losses).mean()


def phase_loss(phase, logits, labels):
    """Compute the training loss for one regime phase (`backbone`, `all`, `all_sd`, or `heads`)."""
    n_exits = logits.shape[1]
    if phase == "backbone":
        return F.cross_entropy(logits[:, -1], labels)
    if phase == "all":
        return joint_loss(logits, labels)
    if phase == "all_sd":
        return self_distillation_loss(logits, labels)
    if phase == "heads":
        return joint_loss(logits, labels, exits=range(n_exits - 1))
    raise ValueError(phase)


def phase_parameters(model, phase):
    if phase == "backbone":
        return model.backbone_parameters()
    if phase == "heads":
        return model.head_parameters()
    return list(model.parameters())


def accuracy_per_exit(model, loader, device):
    """Return top-1 accuracy for each exit 1..9 over `loader`."""
    model.eval()
    correct, total = None, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits, _ = model(images)
            hits = (logits.argmax(dim=2) == labels[:, None]).sum(dim=0)
            correct = hits if correct is None else correct + hits
            total += len(labels)
    return (correct.float() / total).tolist()


def train_phase(model, phase, train_loader, val_loader, epochs, device, log_path=None, seed=None):
    """Train `model` for one phase, logging per-exit validation accuracy after every epoch."""
    assert phase in PHASES, phase
    if seed is not None:
        # Offset the seed by phase so phase 2 of `mixed` does not replay phase-1 mini-batch order.
        phase_seed = 1000 * seed + PHASES.index(phase)
        torch.manual_seed(phase_seed)
        if getattr(train_loader, "generator", None) is not None:
            train_loader.generator.manual_seed(phase_seed)
    if phase == "heads":
        # Freeze backbone weights and keep backbone BatchNorm statistics fixed during head training.
        model.freeze_backbone()
    parameters = [parameter for parameter in phase_parameters(model, phase) if parameter.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    # Decay the learning rate at 50% and 75% of the phase, clamped to >= 1 for short smoke runs.
    milestones = [max(1, epochs // 2), max(1, (3 * epochs) // 4)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    rows = []
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        total_loss, n_seen = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            logits, _ = model(images)
            loss = phase_loss(phase, logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            n_seen += len(labels)
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step()
        train_time = time.time() - start

        val_accuracy = accuracy_per_exit(model, val_loader, device)
        row = {"phase": phase, "epoch": epoch, "lr": learning_rate, "train_loss": total_loss / n_seen,
               "train_time": round(train_time, 2), "epoch_time": round(time.time() - start, 2)}
        row.update({f"val_acc_{exit_index + 1}": round(accuracy, 4)
                    for exit_index, accuracy in enumerate(val_accuracy)})
        rows.append(row)
        if log_path is not None:
            write_log(rows, log_path)
        print(f"{phase} epoch {epoch}/{epochs} loss {row['train_loss']:.3f} "
              f"val acc exit 1 {val_accuracy[0]:.3f} exit 9 {val_accuracy[-1]:.3f} ({row['epoch_time']:.0f}s)",
              flush=True)
    return rows


def write_log(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_model(model, path):
    # Replace atomically so an interrupted run never leaves a truncated checkpoint.
    temporary_path = path + ".tmp"
    torch.save(model.state_dict(), temporary_path)
    os.replace(temporary_path, path)


def load_model(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def train_backbone(make_model, train_loader, val_loader, epochs, device, backbone_dir, seed=None):
    """Train and save the shared phase-1 backbone checkpoint if it does not already exist."""
    backbone_path = os.path.join(backbone_dir, "model.pt")
    if os.path.exists(backbone_path):
        print("skip", backbone_dir, "(already trained)")
        return
    os.makedirs(backbone_dir, exist_ok=True)
    model = make_model().to(device)
    train_phase(model, "backbone", train_loader, val_loader, epochs, device, os.path.join(backbone_dir, "log.csv"),
                seed=seed)
    save_model(model, backbone_path)


def train_regime(make_model, regime, train_loader, val_loader, epochs, device, run_dir, backbone_dir, seed=None):
    """Train one regime for `2 * epochs` total epochs, reusing saved checkpoints when present."""
    assert regime in REGIMES, regime
    model_path = os.path.join(run_dir, "model.pt")
    if os.path.exists(model_path):
        print("skip", run_dir, "(already trained)")
        return load_model(make_model(), model_path)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "log.csv")

    if regime in ("joint", "joint_sd"):
        model = make_model().to(device)
        phase = "all" if regime == "joint" else "all_sd"
        train_phase(model, phase, train_loader, val_loader, 2 * epochs, device, log_path, seed=seed)
    else:
        train_backbone(make_model, train_loader, val_loader, epochs, device, backbone_dir, seed=seed)
        model = load_model(make_model(), os.path.join(backbone_dir, "model.pt")).to(device)
        phase = "heads" if regime == "disjoint" else "all"
        train_phase(model, phase, train_loader, val_loader, epochs, device, log_path, seed=seed)

    save_model(model, model_path)
    return model
