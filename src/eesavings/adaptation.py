# Offline head adaptation on unlabeled data of the target domain (M8b):
# backbone, exit 9, and pooling alpha stay frozen; the linear classifier of each head 1..8 is re-fitted by
# distillation towards the softmax of exit 9 with an L2 penalty towards the source weights.

import numpy as np
import torch
import torch.nn.functional as F

from eesavings.models import FEATURE_DIMS

L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1]
MAX_ITER = 100


def split_by_exit(features):
    # (N, 4352) float16/float32 -> list of the 8 float32 feature blocks, one per exit
    ends = np.cumsum(FEATURE_DIMS)
    return np.split(np.asarray(features, dtype=np.float32), ends[:-1], axis=1)


def head_weights(state_dict):
    # Weights and biases of the linear classifiers of heads 1..8
    weights = [state_dict[f"heads.{head}.classifier.weight"].numpy() for head in range(len(FEATURE_DIMS))]
    biases = [state_dict[f"heads.{head}.classifier.bias"].numpy() for head in range(len(FEATURE_DIMS))]
    return weights, biases


def head_logits(features, weights, biases):
    # logits of exits 1..8 from cached features: (N, 8, C)
    blocks = split_by_exit(features)
    return np.stack([block @ weight.T + bias for block, weight, bias in zip(blocks, weights, biases)], axis=1)


def distillation_loss(features, teacher, weight, bias):
    # KL(softmax of exit 9 || softmax of head), mean over rows
    return F.kl_div(F.log_softmax(features @ weight.T + bias, dim=1), teacher, reduction="batchmean")


def fit_head(features, teacher, source_weight, source_bias, l2, max_iter=MAX_ITER):
    # Full-batch L-BFGS minimizing KL(exit9 || head) + l2 * ||weight - source_weight||^2 from the source head.
    # Also returns the number of closure evaluations so adaptation_cost.py can account for training MACs.
    weight = torch.tensor(source_weight, requires_grad=True)
    bias = torch.tensor(source_bias, requires_grad=True)
    anchor = torch.tensor(source_weight)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=max_iter, line_search_fn="strong_wolfe")
    evaluations = 0

    def closure():
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        loss = distillation_loss(features, teacher, weight, bias) + l2 * ((weight - anchor) ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach(), bias.detach(), evaluations


def adapt_heads(train_features, train_exit9, val_features, val_exit9, weights, biases, l2_grid=L2_GRID):
    # Re-fits every head on the train rows, choosing the L2 strength of each head by the lowest distillation loss on
    # the held-out val rows
    train_teacher = F.softmax(torch.as_tensor(np.asarray(train_exit9), dtype=torch.float32), dim=1)
    val_teacher = F.softmax(torch.as_tensor(np.asarray(val_exit9), dtype=torch.float32), dim=1)
    new_weights, new_biases, chosen = [], [], []
    train_blocks, val_blocks = split_by_exit(train_features), split_by_exit(val_features)
    for train_block, val_block, source_weight, source_bias in zip(train_blocks, val_blocks, weights, biases):
        train_block, val_block = torch.as_tensor(train_block), torch.as_tensor(val_block)
        best = None
        for l2 in l2_grid:
            weight, bias, _ = fit_head(train_block, train_teacher, source_weight, source_bias, l2)
            with torch.no_grad():
                val_loss = distillation_loss(val_block, val_teacher, weight, bias).item()
            if best is None or val_loss < best["val_loss"]:
                best = {"val_loss": val_loss, "weight": weight, "bias": bias, "l2": l2}
        new_weights.append(best["weight"].numpy())
        new_biases.append(best["bias"].numpy())
        chosen.append(best["l2"])
    return new_weights, new_biases, chosen
