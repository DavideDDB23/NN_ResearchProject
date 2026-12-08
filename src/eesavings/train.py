# Training of the multi exit ResNet20 with the regimes of Kubaty et al. 2025 (section 2):
#   phase "backbone": backbone and exit 9 only, cross entropy of the final exit
#   phase "all":      the whole network, mean of the cross entropies of the 9 exits
#   phase "all_sd":   as "all", with self distillation from exit 9 to the other exits
#   phase "heads":    backbone and exit 9 frozen (BatchNorm included), mean of the cross entropies of exits 1..8
# Regimes: joint = all, joint_sd = all_sd, disjoint = backbone + heads, mixed = backbone + all.
# Every regime gets the same total number of epochs (2 x epochs), as in scripts/regimes_resnet.py of
# Kubaty et al.; the backbone phase is shared by disjoint and mixed of the same seed.
# Recipe of He et al. 2016 for every phase: SGD with lr 0.1, momentum 0.9, weight decay 1e-4, batch 128,
# lr divided by 10 at 50% and 75% of the phase. The model of the last epoch is kept.

import csv
import os
import time

import torch
import torch.nn.functional as F

REGIMES = ["joint", "disjoint", "mixed", "joint_sd"]
PHASES = ["backbone", "all", "all_sd", "heads"]

LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4

# self distillation (Zhang et al. 2019 use T = 3; the tau^2 factor is from Hinton et al. and Phuong and Lampert 2019)
SD_ALPHA = 0.5
SD_TAU = 3.0


# ---------------- losses ----------------

def joint_loss(logits, labels, exits=None):
    # mean of the cross entropies of the chosen exits (all of them by default); logits (B, L, C)
    if exits is None:
        exits = range(logits.shape[1])
    return torch.stack([F.cross_entropy(logits[:, exit_index], labels) for exit_index in exits]).mean()


def self_distillation_loss(logits, labels, alpha=SD_ALPHA, tau=SD_TAU):
    # exits 1..8: (1 - alpha) * CE + alpha * tau^2 * KL(teacher || exit), the teacher is exit 9 and is detached;
    # exit 9: CE only. Mean over the 9 exits, like joint_loss.
    teacher = F.softmax(logits[:, -1].detach() / tau, dim=1)
    losses = []
    for exit_index in range(logits.shape[1] - 1):
        cross_entropy = F.cross_entropy(logits[:, exit_index], labels)
        distillation = F.kl_div(F.log_softmax(logits[:, exit_index] / tau, dim=1), teacher, reduction="batchmean")
        losses.append((1 - alpha) * cross_entropy + alpha * tau ** 2 * distillation)
    losses.append(F.cross_entropy(logits[:, -1], labels))
    return torch.stack(losses).mean()


def phase_loss(phase, logits, labels):
    # Dispatch the loss for each training phase (backbone = exit 9 only, heads = exits 1..8, all/all_sd = all 9)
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
    # parameters updated in each phase (the unused confidence units get no gradient here)
    if phase == "backbone":
        return model.backbone_parameters()
    if phase == "heads":
        return model.head_parameters()
    return list(model.parameters())


# ---------------- training loop ----------------

def accuracy_per_exit(model, loader, device):
    # Top-1 validation accuracy of every exit 1..9 over `loader`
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
    # trains `model` for `epochs` epochs; after each epoch evaluates every exit on the val set and logs it
    assert phase in PHASES, phase
    if seed is not None:
        # Give each phase its own random stream so phase 2 of mixed does not replay the exact batches of phase 1;
        # run_trainings.py trains the backbone in its own process so DataLoader workers start cleanly.
        phase_seed = 1000 * seed + PHASES.index(phase)
        torch.manual_seed(phase_seed)
        if getattr(train_loader, "generator", None) is not None:
            train_loader.generator.manual_seed(phase_seed)
    if phase == "heads":
        model.freeze_backbone()  # no gradient for the backbone, and its BatchNorm stays in eval mode
    parameters = [parameter for parameter in phase_parameters(model, phase) if parameter.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    # lr divided by 10 at 50% and 75% of the phase (at least after the first epoch, for very short test runs)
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
    # write to a temporary file first, so an interrupted run never leaves a half written model.pt
    temporary_path = path + ".tmp"
    torch.save(model.state_dict(), temporary_path)
    os.replace(temporary_path, path)


def load_model(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def train_backbone(make_model, train_loader, val_loader, epochs, device, backbone_dir, seed=None):
    # phase 1, shared by disjoint and mixed of the same seed: trained once and saved in backbone_dir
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
    # Trains one regime with equal total budget (2 * epochs): joint/joint_sd run one 2*epochs phase, while
    # disjoint (backbone + frozen-backbone heads) and mixed (backbone + full network) run two epochs-long phases.
    # Skips if run_dir/model.pt already exists; make_model() must return a freshly initialized CPU network.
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
