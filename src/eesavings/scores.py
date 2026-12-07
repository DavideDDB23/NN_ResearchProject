# Exit scores used in the final report:
#   1) max_softmax: top softmax probability of each exit (Fast yet Safe default, last exit = 1).
#   2) Static cost-aware exit rule (M4h): logistic regression per exit l < 9 predicting P(exit l agrees with exit 9)
#      from the output statistics of exits 1..l+1 and pairwise agreement indicators with earlier exits, trained once on
#      the 5,000 clean validation rows, then transformed by
#          score'_l = clip(1 - (1 - p_l) * (c_9 - c_1) / (c_9 - c_l), 0, 1)
#      so that one shared lambda allows earlier (cheaper) exits a proportionally larger disagreement risk.

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eesavings.fys import softmax


def max_softmax(logits):
    # (N, L, C) -> (N, L) max softmax scores in [0, 1], last column fixed to 1
    n, n_exits, _ = logits.shape
    scores = np.ones((n, n_exits))
    for l in range(n_exits - 1):
        scores[:, l] = softmax(logits[:, l], axis=1).max(axis=1)
    return scores


def output_statistics(logits):
    # (N, C) logits of one exit -> (N, 3): log top probability, top1 - top2 margin, entropy
    p = softmax(logits, axis=1)
    top = np.sort(p, axis=1)
    entropy = -np.sum(p * np.log(p + 1e-12), axis=1)
    return np.stack([np.log(top[:, -1] + 1e-12), top[:, -1] - top[:, -2], entropy], axis=1)


def _history_features(logits):
    stats = [output_statistics(logits[:, l]) for l in range(8)]
    preds = logits.argmax(axis=2)
    hist = []
    for l in range(8):
        agree_prev = [(preds[:, l] == preds[:, j]).astype(float)[:, None] for j in range(l)]
        hist.append(np.concatenate(stats[:l + 1] + agree_prev, axis=1))
    return hist


def fit_cost_aware(val_logits):
    # Fit 8 logistic regressions on clean validation logits (5,000 rows, zero adaptation cost)
    feats = _history_features(val_logits)
    preds = val_logits.argmax(axis=2)
    agree = (preds[:, :8] == preds[:, 8:9]).astype(int)
    models = []
    for l in range(8):
        y = agree[:, l]
        if y.min() == y.max():
            models.append(float(y[0]))
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            models.append(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(feats[l], y))
    return models


def cost_aware_scores(models, logits, fr):
    # Returns (N, 8) float32 cost-aware exit scores for exits 1..8
    feats = _history_features(logits)
    p = np.ones((len(logits), 8))
    for l, model in enumerate(models):
        p[:, l] = model if isinstance(model, float) else model.predict_proba(feats[l])[:, 1]
    mult = (fr[8] - fr[0]) / (fr[8] - fr[:8])
    return np.clip(1.0 - (1.0 - p) * mult, 0.0, 1.0).astype(np.float32)
