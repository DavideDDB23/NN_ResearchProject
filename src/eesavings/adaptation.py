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
    weights = [state_dict[f"heads.{l}.classifier.weight"].numpy() for l in range(len(FEATURE_DIMS))]
    biases = [state_dict[f"heads.{l}.classifier.bias"].numpy() for l in range(len(FEATURE_DIMS))]
    return weights, biases


def head_logits(features, weights, biases):
    # logits of exits 1..8 from cached features: (N, 8, C)
    blocks = split_by_exit(features)
    return np.stack([f @ w.T + b for f, w, b in zip(blocks, weights, biases)], axis=1)


def distillation_loss(x, teacher, w, b):
    # KL(softmax of exit 9 || softmax of head), mean over rows
    return F.kl_div(F.log_softmax(x @ w.T + b, dim=1), teacher, reduction="batchmean")


def fit_head_counted(x, teacher, w0, b0, l2, max_iter=MAX_ITER):
    # Full-batch L-BFGS on distillation loss + l2 * ||w - w0||^2; returns (w, b, closure_evaluations)
    w = torch.tensor(w0, requires_grad=True)
    b = torch.tensor(b0, requires_grad=True)
    w_start = torch.tensor(w0)
    optimizer = torch.optim.LBFGS([w, b], max_iter=max_iter, line_search_fn="strong_wolfe")
    count = [0]

    def closure():
        count[0] += 1
        optimizer.zero_grad()
        loss = distillation_loss(x, teacher, w, b) + l2 * ((w - w_start) ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return w.detach(), b.detach(), count[0]


def fit_head(x, teacher, w0, b0, l2, max_iter=MAX_ITER):
    w, b, _ = fit_head_counted(x, teacher, w0, b0, l2, max_iter=max_iter)
    return w, b


def adapt_heads(train_features, train_exit9, val_features, val_exit9, weights, biases, l2_grid=L2_GRID):
    # Re-fits every head on train rows, choosing L2 per head by lowest distillation loss on held-out val rows
    t_train = F.softmax(torch.as_tensor(np.asarray(train_exit9), dtype=torch.float32), dim=1)
    t_val = F.softmax(torch.as_tensor(np.asarray(val_exit9), dtype=torch.float32), dim=1)
    new_weights, new_biases, chosen = [], [], []
    for x_tr, x_val, w0, b0 in zip(split_by_exit(train_features), split_by_exit(val_features), weights, biases):
        x_tr, x_val = torch.as_tensor(x_tr), torch.as_tensor(x_val)
        best = None
        for l2 in l2_grid:
            w, b = fit_head(x_tr, t_train, w0, b0, l2)
            with torch.no_grad():
                val_loss = distillation_loss(x_val, t_val, w, b).item()
            if best is None or val_loss < best[0]:
                best = (val_loss, w, b, l2)
        new_weights.append(best[1].numpy())
        new_biases.append(best[2].numpy())
        chosen.append(best[3])
    return new_weights, new_biases, chosen
