"""Head adaptation offline senza label. Si aggiornano solo i layer lineari delle otto head."""

import os

import numpy as np
import torch
import torch.nn.functional as F

from eesavings.models import FEATURE_DIMS

L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1]
# Delle 4.000 immagini di adaptation, 3.000 servono per il fit e 1.000 per scegliere L2 sull'holdout.
N_FIT = 3000
MAX_ITER = 100


def cast_features(features):
    """Usa la stessa precisione per le feature salvate e per quelle ricalcolate durante l'adaptation."""
    # Se anche un solo valore è fuori dal range di float16, teniamo le feature
    # di questa severity in float32 per evitare valori infiniti nel fit.
    limit = np.finfo(np.float16).max
    if features.min() < -limit or features.max() > limit:
        return features
    return features.astype(np.float16)


def split_by_exit(features):
    """Divide le feature (N, 4352) in otto array float32 (N, D), uno per exit, con D pari a 256, 512 o 1024."""
    # Le somme cumulative 256, 512, 768, ... indicano i punti di taglio. L'ultima è la fine dell'array.
    ends = np.cumsum(FEATURE_DIMS)
    return np.split(np.asarray(features, dtype=np.float32), ends[:-1], axis=1)


def head_weights(network_dir):
    """Legge dal checkpoint la matrice dei pesi (C, D) e il bias (C,) di ciascun classifier intermedio."""
    state_dict = torch.load(os.path.join(network_dir, "model.pt"), map_location="cpu", weights_only=True)
    weights = [state_dict[f"heads.{head}.classifier.weight"].numpy() for head in range(len(FEATURE_DIMS))]
    biases = [state_dict[f"heads.{head}.classifier.bias"].numpy() for head in range(len(FEATURE_DIMS))]
    return weights, biases


def head_logits(features, weights, biases):
    """Calcola i logits (N, 8, C) delle otto head partendo dalle feature salvate."""
    blocks = split_by_exit(features)
    return np.stack([block @ weight.T + bias for block, weight, bias in zip(blocks, weights, biases)], axis=1)


def distillation_loss(features, teacher, weight, bias):
    """Calcola la KL media tra le probabilità del teacher (exit 9) e quelle della head."""
    return F.kl_div(F.log_softmax(features @ weight.T + bias, dim=1), teacher, reduction="batchmean")


def fit_head(features, teacher, source_weight, source_bias, l2):
    """Adatta una head con L-BFGS full-batch. Con le feature fisse il problema è convesso."""
    anchor = torch.tensor(source_weight)
    weight = anchor.clone().requires_grad_()
    bias = torch.tensor(source_bias, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=MAX_ITER, line_search_fn="strong_wolfe")
    evaluations = 0

    def closure():
        """Ricalcola loss e gradiente a ogni tentativo di L-BFGS. Il contatore serve per stimare i MAC."""
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        # La penalità L2 limita lo spostamento dei pesi rispetto al checkpoint. Il bias resta libero.
        loss = distillation_loss(features, teacher, weight, bias) + l2 * ((weight - anchor) ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach(), bias.detach(), evaluations


def adapt_heads(features, logits, fit_rows, held_rows, weights, biases):
    """Adatta le head usando le feature (N, 4352) e i logits (N, 9, C). Restituisce i nuovi logits e i MAC del fit."""
    # Il teacher usa i logits float32 dell'exit 9. La softmax ha shape (3000, C) per il fit e (1000, C) per l'holdout.
    fit_teacher = F.softmax(torch.from_numpy(logits[fit_rows, -1]), dim=1)
    held_teacher = F.softmax(torch.from_numpy(logits[held_rows, -1]), dim=1)
    new_weights, new_biases, fit_macs = [], [], 0
    fit_blocks, held_blocks = split_by_exit(features[fit_rows]), split_by_exit(features[held_rows])
    for fit_block, held_block, source_weight, source_bias in zip(fit_blocks, held_blocks, weights, biases):
        fit_block, held_block = torch.as_tensor(fit_block), torch.as_tensor(held_block)
        best_loss = None
        for l2 in L2_GRID:
            weight, bias, evaluations = fit_head(fit_block, fit_teacher, source_weight, source_bias, l2)
            # Ogni chiamata della closure richiede due prodotti di matrici, per il forward e per il backward.
            # La stima esclude il controllo sull'holdout, la softmax e la KL.
            fit_macs += evaluations * 2 * fit_block.shape[0] * fit_block.shape[1] * fit_teacher.shape[1]
            # fit_head ha già staccato pesi e bias dal grafo. Scegliamo L2 in base alla sola KL sull'holdout.
            held_loss = distillation_loss(held_block, held_teacher, weight, bias).item()
            if best_loss is None or held_loss < best_loss:
                best_loss = held_loss
                best_weight, best_bias = weight, bias
        new_weights.append(best_weight.numpy())
        new_biases.append(best_bias.numpy())

    # Si uniscono i logits delle head adattate (N, 8, C) e dell'exit 9 originale (N, 1, C) in (N, 9, C).
    adapted = np.concatenate([head_logits(features, new_weights, new_biases), logits[:, -1:]], axis=1)
    return adapted, fit_macs
