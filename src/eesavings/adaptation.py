"""Implementa l'adaptation offline label-free delle exit head (`head_adaptation`) su frozen feature.

Backbone, exit 9 e pooling weights restano frozen: cambiano solo weight e bias del Linear di ogni head 1..8.
Con feature fisse, la KL verso exit 9 più la L2 penalty verso i weight originali è un problema convesso,
quindi ogni head ha un fit veloce e ripetibile.
"""

import os

import numpy as np
import torch
import torch.nn.functional as F

from eesavings.models import FEATURE_DIMS

# Valori candidati della L2 anchor penalty, scelti per singola head su un holdout di adaptation.
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1]
# Delle 4.000 righe di adaptation, le prime N_FIT servono al fit delle head e le altre all'holdout che sceglie L2.
N_FIT = 3000
# Numero massimo di iterazioni L-BFGS per ogni fit (online.fit_vector_scaling usa lo stesso valore).
MAX_ITER = 100


# Spezza la matrice concatenata delle feature con shape (N, 4352) in 8 array float32, uno per ogni exit 1..8.
def split_by_exit(features):
    # I punti di taglio sono le somme cumulative 256, 512, 768, ...; l'ultima (4352) è la fine dell'array.
    ends = np.cumsum(FEATURE_DIMS)
    return np.split(np.asarray(features, dtype=np.float32), ends[:-1], axis=1)


# Legge il checkpoint della network e restituisce weight e bias dei classifier lineari degli exit 1..8.
def head_weights(network_dir):
    state_dict = torch.load(os.path.join(network_dir, "model.pt"), map_location="cpu", weights_only=True)
    weights = [state_dict[f"heads.{head}.classifier.weight"].numpy() for head in range(len(FEATURE_DIMS))]
    biases = [state_dict[f"heads.{head}.classifier.bias"].numpy() for head in range(len(FEATURE_DIMS))]
    return weights, biases


# Calcola i logits con shape (N, 8, C) per gli exit 1..8 a partire dalle feature salvate e dai weight lineari.
def head_logits(features, weights, biases):
    blocks = split_by_exit(features)
    return np.stack([block @ weight.T + bias for block, weight, bias in zip(blocks, weights, biases)], axis=1)


# Calcola la KL divergence media dalle probabilità del teacher (exit 9) a una singola exit head lineare.
def distillation_loss(features, teacher, weight, bias):
    return F.kl_div(F.log_softmax(features @ weight.T + bias, dim=1), teacher, reduction="batchmean")


# Adatta una singola exit head lineare con L-BFGS full-batch e restituisce (weight, bias, evaluations).
# Il problema è convesso perché backbone e feature sono frozen.
def fit_head(features, teacher, source_weight, source_bias, l2):
    weight = torch.tensor(source_weight, requires_grad=True)
    bias = torch.tensor(source_bias, requires_grad=True)
    # Ancoriamo la Frobenius penalty ai weight originali (source_weight) invece che a zero per limitare il drift.
    anchor = torch.tensor(source_weight)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=MAX_ITER, line_search_fn="strong_wolfe")
    evaluations = 0

    # Valuta la loss KL ancorata, calcola il gradient e conta le chiamate della closure per il conto dei MAC.
    def closure():
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        loss = distillation_loss(features, teacher, weight, bias) + l2 * ((weight - anchor) ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach(), bias.detach(), evaluations


# Rifà il training degli exit 1..8 con distillation KL verso exit 9: fit sulle fit_rows e scelta del miglior l2 di ogni
# head sulle held_rows. features (N, 4352) e logits (N, 9, C) sono quelli originali di tutte le righe. Restituisce i
# logits (N, 9, C) con le 8 head adattate e l'exit 9 originale, più i MAC del fit: ogni chiamata della closure di
# L-BFGS fa forward e gradient dei weight del layer lineare (factor 2) sulle fit_rows. Sono esclusi i controlli di l2
# sull'holdout e le operazioni di softmax e KL.
def adapt_heads(features, logits, fit_rows, held_rows, weights, biases):
    # Il teacher è la softmax dei logits di exit 9: probabilità con shape (righe, C) per il fit e per la scelta di l2.
    fit_teacher = F.softmax(torch.as_tensor(np.asarray(logits[fit_rows, -1]), dtype=torch.float32), dim=1)
    held_teacher = F.softmax(torch.as_tensor(np.asarray(logits[held_rows, -1]), dtype=torch.float32), dim=1)
    new_weights, new_biases, fit_macs = [], [], 0
    fit_blocks, held_blocks = split_by_exit(features[fit_rows]), split_by_exit(features[held_rows])
    for fit_block, held_block, source_weight, source_bias in zip(fit_blocks, held_blocks, weights, biases):
        fit_block, held_block = torch.as_tensor(fit_block), torch.as_tensor(held_block)
        best = None
        for l2 in L2_GRID:
            weight, bias, evaluations = fit_head(fit_block, fit_teacher, source_weight, source_bias, l2)
            fit_macs += evaluations * 2 * fit_block.shape[0] * fit_block.shape[1] * fit_teacher.shape[1]
            # Evaluation su holdout senza gradient per selezionare la L2 penalty migliore per questa head.
            with torch.no_grad():
                held_loss = distillation_loss(held_block, held_teacher, weight, bias).item()
            if best is None or held_loss < best["held_loss"]:
                best = {"held_loss": held_loss, "weight": weight, "bias": bias}
        new_weights.append(best["weight"].numpy())
        new_biases.append(best["bias"].numpy())
    # Logits delle 8 head adattate (N, 8, C) più exit 9 invariato (N, 1, C) -> (N, 9, C).
    adapted = np.concatenate([head_logits(features, new_weights, new_biases), logits[:, -1:]], axis=1)
    return adapted, fit_macs
