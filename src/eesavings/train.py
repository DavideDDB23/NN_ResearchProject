"""Allena le ResNet-20 multi-exit con i quattro training regime del progetto.

Ogni regime dura in totale `2 * epochs` epoche; `disjoint` e `mixed` partono dallo stesso
checkpoint di backbone (fase 1) per ogni coppia dataset e seed.
"""

import csv
import os
import time

import torch
import torch.nn.functional as F

REGIMES = ["joint", "disjoint", "mixed", "joint_sd"]
# Fasi di training: "backbone" allena solo exit 9, "all" tutti gli exit, "all_sd" tutti gli exit con
# self-distillation, "heads" solo gli exit 1..8 con backbone congelato.
PHASES = ["backbone", "all", "all_sd", "heads"]

# Parametri di SGD, uguali per ogni fase di training.
LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4

# Parametri della self-distillation: peso della KL (alpha) e temperatura (tau).
SD_ALPHA = 0.5
SD_TAU = 3.0


# Media della cross-entropy sugli exit indicati (di default tutti e 9).
def joint_loss(logits, labels, exits=None):
    if exits is None:
        exits = range(logits.shape[1])
    return torch.stack([F.cross_entropy(logits[:, exit_index], labels) for exit_index in exits]).mean()


# Loss di joint_sd: gli exit 1..8 combinano cross-entropy e KL verso la softmax di exit 9 (il teacher),
# mentre exit 9 usa solo la cross-entropy. Restituisce la media sui 9 exit.
def self_distillation_loss(logits, labels, alpha=SD_ALPHA, tau=SD_TAU):
    # detach su exit 9: il gradiente della KL non deve spingere il teacher verso gli exit precoci, più deboli.
    teacher = F.softmax(logits[:, -1].detach() / tau, dim=1)
    losses = []
    for exit_index in range(logits.shape[1] - 1):
        cross_entropy = F.cross_entropy(logits[:, exit_index], labels)
        # kl_div riceve la log-softmax dello student e le probabilità del teacher: calcola KL(teacher || student).
        distillation = F.kl_div(F.log_softmax(logits[:, exit_index] / tau, dim=1), teacher, reduction="batchmean")
        # La KL è moltiplicata per tau^2 per riportare il gradiente alla scala che aveva prima della temperatura.
        losses.append((1 - alpha) * cross_entropy + alpha * tau ** 2 * distillation)
    losses.append(F.cross_entropy(logits[:, -1], labels))
    return torch.stack(losses).mean()


# Sceglie la loss della fase: solo exit 9 ("backbone"), tutti gli exit ("all"), self-distillation ("all_sd")
# oppure solo gli exit 1..8 ("heads").
def phase_loss(phase, logits, labels):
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


# Sceglie i parametri da passare a SGD: backbone (con exit 9), solo exit head intermedie, oppure tutti.
def phase_parameters(model, phase):
    if phase == "backbone":
        return model.backbone_parameters()
    if phase == "heads":
        return model.head_parameters()
    return list(model.parameters())


# Calcola l'accuracy top-1 di ciascun exit 1..9 su tutto il loader (lista di 9 valori).
def accuracy_per_exit(model, loader, device):
    model.eval()
    correct, total = None, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits, _ = model(images)
            # logits (B, 9, C) -> classi predette (B, 9); il confronto con labels[:, None] vale per tutti gli exit,
            # e la somma sull'asse 0 conta le risposte giuste di ogni exit, shape (9,).
            hits = (logits.argmax(dim=2) == labels[:, None]).sum(dim=0)
            correct = hits if correct is None else correct + hits
            total += len(labels)
    return (correct.float() / total).tolist()


# Allena il model per una fase e registra dopo ogni epoca la training loss e validation accuracy
# di ogni exit. Restituisce la lista delle righe di log, una per epoca.
def train_phase(model, phase, train_loader, val_loader, epochs, device, log_path=None, seed=None):
    assert phase in PHASES, phase
    if seed is not None:
        # Il seed cambia con la fase, così la fase 2 di mixed non ripete l'ordine dei mini-batch della fase 1.
        phase_seed = 1000 * seed + PHASES.index(phase)
        torch.manual_seed(phase_seed)
        if getattr(train_loader, "generator", None) is not None:
            train_loader.generator.manual_seed(phase_seed)
    if phase == "heads":
        # Congela i pesi del backbone e tiene fisse le statistiche BatchNorm del backbone mentre si allenano le head.
        model.freeze_backbone()
    # Con il backbone congelato i suoi parametri hanno requires_grad=False e non vengono passati a SGD.
    parameters = [parameter for parameter in phase_parameters(model, phase) if parameter.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    # Il learning rate scende di 10 volte al 50% e al 75% della fase; max(1, ...) evita milestone a 0 nei test brevi.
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
            # La loss media del batch viene pesata per il numero di immagini, così la media finale è sull'epoca intera.
            total_loss += loss.item() * len(labels)
            n_seen += len(labels)
        # Il learning rate va letto prima di scheduler.step(): è quello usato in questa epoca.
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step()
        train_time = time.time() - start

        val_accuracy = accuracy_per_exit(model, val_loader, device)
        row = {"phase": phase, "epoch": epoch, "lr": learning_rate, "train_loss": total_loss / n_seen,
               "train_time": round(train_time, 2), "epoch_time": round(time.time() - start, 2)}
        row.update({f"val_acc_{exit_index + 1}": round(accuracy, 4)
                    for exit_index, accuracy in enumerate(val_accuracy)})
        rows.append(row)
        # Il log su disco viene riscritto a ogni epoca, così resta aggiornato anche se il training si interrompe.
        if log_path is not None:
            write_log(rows, log_path)
        print(f"{phase} epoch {epoch}/{epochs} loss {row['train_loss']:.3f} "
              f"val acc exit 1 {val_accuracy[0]:.3f} exit 9 {val_accuracy[-1]:.3f} ({row['epoch_time']:.0f}s)",
              flush=True)
    return rows


# Scrive le righe di log (una per epoca) in un file CSV.
def write_log(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# Salva lo state_dict del model.
def save_model(model, path):
    # Scrive prima su un file .tmp e poi lo rinomina: se il run si interrompe non resta un checkpoint troncato.
    temporary_path = path + ".tmp"
    torch.save(model.state_dict(), temporary_path)
    os.replace(temporary_path, path)


# Carica sul model i pesi di un checkpoint (sempre su CPU) e restituisce il model.
def load_model(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


# Allena e salva il backbone della fase 1, condiviso da disjoint e mixed; se il checkpoint esiste già non fa nulla.
def train_backbone(make_model, train_loader, val_loader, epochs, device, backbone_dir, seed=None):
    backbone_path = os.path.join(backbone_dir, "model.pt")
    if os.path.exists(backbone_path):
        print("skip", backbone_dir, "(already trained)")
        return
    os.makedirs(backbone_dir, exist_ok=True)
    model = make_model().to(device)
    train_phase(model, "backbone", train_loader, val_loader, epochs, device, os.path.join(backbone_dir, "log.csv"),
                seed=seed)
    save_model(model, backbone_path)


# Allena un regime per 2 * epochs epoche totali e salva il checkpoint; se esiste già lo carica e basta.
def train_regime(make_model, regime, train_loader, val_loader, epochs, device, run_dir, backbone_dir, seed=None):
    assert regime in REGIMES, regime
    model_path = os.path.join(run_dir, "model.pt")
    if os.path.exists(model_path):
        print("skip", run_dir, "(already trained)")
        return load_model(make_model(), model_path)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "log.csv")

    # joint e joint_sd: una sola fase da 2 * epochs su tutti gli exit.
    if regime in ("joint", "joint_sd"):
        model = make_model().to(device)
        phase = "all" if regime == "joint" else "all_sd"
        train_phase(model, phase, train_loader, val_loader, 2 * epochs, device, log_path, seed=seed)
    # disjoint e mixed: fase 1 sul backbone (epochs), poi fase 2 (epochs) sulle sole head o su tutta la network.
    else:
        train_backbone(make_model, train_loader, val_loader, epochs, device, backbone_dir, seed=seed)
        model = load_model(make_model(), os.path.join(backbone_dir, "model.pt")).to(device)
        phase = "heads" if regime == "disjoint" else "all"
        train_phase(model, phase, train_loader, val_loader, epochs, device, log_path, seed=seed)

    save_model(model, model_path)
    return model
