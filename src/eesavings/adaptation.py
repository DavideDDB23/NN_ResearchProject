"""Implementa l'adattamento offline label-free delle exit head (`M8b`) su feature congelate.

Backbone, exit 9 e pooling weights restano congelati, così ogni testa risolve un
convex KL objective ancorato ai pesi originali del classificatore.
"""

import numpy as np
import torch
import torch.nn.functional as F

from eesavings.models import FEATURE_DIMS

# Valori candidati della penalità di ancoraggio L2, scelti per singola testa su un holdout di adaptation.
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1]
# Numero massimo di iterazioni L-BFGS per ogni fit (online.fit_vector_scaling usa lo stesso valore).
MAX_ITER = 100


# Spezza la matrice concatenata delle feature con shape (N, 4352) in 8 array float32, uno per ogni exit 1..8.
def split_by_exit(features):
    # I punti di taglio sono le somme cumulative 256, 512, 768, ...; l'ultima (4352) è la fine dell'array.
    ends = np.cumsum(FEATURE_DIMS)
    return np.split(np.asarray(features, dtype=np.float32), ends[:-1], axis=1)


# Estrae pesi e bias dei classificatori lineari degli exit 1..8 dallo state_dict del checkpoint.
def head_weights(state_dict):
    weights = [state_dict[f"heads.{head}.classifier.weight"].numpy() for head in range(len(FEATURE_DIMS))]
    biases = [state_dict[f"heads.{head}.classifier.bias"].numpy() for head in range(len(FEATURE_DIMS))]
    return weights, biases


# Calcola i logits con shape (N, 8, C) per gli exit 1..8 a partire dalle feature salvate e dai pesi lineari.
def head_logits(features, weights, biases):
    blocks = split_by_exit(features)
    return np.stack([block @ weight.T + bias for block, weight, bias in zip(blocks, weights, biases)], axis=1)


# Calcola la KL divergence media dalle probabilità del teacher (exit 9) a una singola exit head lineare.
def distillation_loss(features, teacher, weight, bias):
    return F.kl_div(F.log_softmax(features @ weight.T + bias, dim=1), teacher, reduction="batchmean")


# Adatta una singola exit head lineare con L-BFGS full-batch e restituisce (weight, bias, evaluations).
# Il problema è convesso perché backbone e feature sono congelati.
def fit_head(features, teacher, source_weight, source_bias, l2, max_iter=MAX_ITER):
    weight = torch.tensor(source_weight, requires_grad=True)
    bias = torch.tensor(source_bias, requires_grad=True)
    # Ancoriamo la penalità di Frobenius ai pesi originali (source_weight) invece che a zero per limitare il drift.
    anchor = torch.tensor(source_weight)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=max_iter, line_search_fn="strong_wolfe")
    evaluations = 0

    # Valuta la loss KL ancorata, calcola il gradiente e conta le chiamate della closure per il conto dei MAC.
    def closure():
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        loss = distillation_loss(features, teacher, weight, bias) + l2 * ((weight - anchor) ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach(), bias.detach(), evaluations


# Riallena gli exit 1..8 per distillazione KL verso exit 9 e sceglie per ogni testa il miglior l2 su val_features.
def adapt_heads(train_features, train_exit9, val_features, val_exit9, weights, biases, l2_grid=L2_GRID):
    # Il teacher è la softmax dei logits di exit 9: probabilità con shape (N, C) per il fit e per la scelta di l2.
    train_teacher = F.softmax(torch.as_tensor(np.asarray(train_exit9), dtype=torch.float32), dim=1)
    val_teacher = F.softmax(torch.as_tensor(np.asarray(val_exit9), dtype=torch.float32), dim=1)
    new_weights, new_biases, chosen = [], [], []
    train_blocks, val_blocks = split_by_exit(train_features), split_by_exit(val_features)
    for train_block, val_block, source_weight, source_bias in zip(train_blocks, val_blocks, weights, biases):
        train_block, val_block = torch.as_tensor(train_block), torch.as_tensor(val_block)
        best = None
        for l2 in l2_grid:
            weight, bias, _ = fit_head(train_block, train_teacher, source_weight, source_bias, l2)
            # Valutazione su holdout senza gradienti per selezionare la penalità l2 migliore per questa testa.
            with torch.no_grad():
                val_loss = distillation_loss(val_block, val_teacher, weight, bias).item()
            if best is None or val_loss < best["val_loss"]:
                best = {"val_loss": val_loss, "weight": weight, "bias": bias, "l2": l2}
        new_weights.append(best["weight"].numpy())
        new_biases.append(best["bias"].numpy())
        chosen.append(best["l2"])
    return new_weights, new_biases, chosen
