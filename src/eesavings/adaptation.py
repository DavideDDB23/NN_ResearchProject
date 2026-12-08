"""Implement offline label-free head distillation (M8b) onto frozen pooled features.

The backbone, exit 9, and pooling weights stay frozen so each exit head fits a
convex KL objective anchored to its source classifier weights.
"""

import numpy as np
import torch
import torch.nn.functional as F

from eesavings.models import FEATURE_DIMS

# Candidate anchor-penalty weights selected per head on held-out adaptation rows.
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1]
MAX_ITER = 100


def split_by_exit(features):
    """Split concatenated `(N, 4352)` head features into eight float32 arrays for exits 1..8."""
    ends = np.cumsum(FEATURE_DIMS)
    return np.split(np.asarray(features, dtype=np.float32), ends[:-1], axis=1)


def head_weights(state_dict):
    """Extract linear classifier weight and bias arrays for exits 1..8 from `state_dict`."""
    weights = [state_dict[f"heads.{head}.classifier.weight"].numpy() for head in range(len(FEATURE_DIMS))]
    biases = [state_dict[f"heads.{head}.classifier.bias"].numpy() for head in range(len(FEATURE_DIMS))]
    return weights, biases


def head_logits(features, weights, biases):
    """Compute `(N, 8, C)` logits for exits 1..8 from cached pooled features and linear heads."""
    blocks = split_by_exit(features)
    return np.stack([block @ weight.T + bias for block, weight, bias in zip(blocks, weights, biases)], axis=1)


def distillation_loss(features, teacher, weight, bias):
    """Return mean KL divergence from `teacher` exit-9 probabilities to one linear head."""
    return F.kl_div(F.log_softmax(features @ weight.T + bias, dim=1), teacher, reduction="batchmean")


def fit_head(features, teacher, source_weight, source_bias, l2, max_iter=MAX_ITER):
    """Fit one linear head with full-batch L-BFGS and return `(weight, bias, evaluations)`."""
    weight = torch.tensor(source_weight, requires_grad=True)
    bias = torch.tensor(source_bias, requires_grad=True)
    # Anchor the Frobenius penalty to source_weight rather than zero to limit drift on finite target sets.
    anchor = torch.tensor(source_weight)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=max_iter, line_search_fn="strong_wolfe")
    evaluations = 0

    def closure():
        """Evaluate the anchored KL objective, run backprop, and count closure calls for MAC accounting."""
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        loss = distillation_loss(features, teacher, weight, bias) + l2 * ((weight - anchor) ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach(), bias.detach(), evaluations


def adapt_heads(train_features, train_exit9, val_features, val_exit9, weights, biases, l2_grid=L2_GRID):
    """Re-fit exits 1..8 by KL distillation and select each head's `l2` penalty on `val_features`."""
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
