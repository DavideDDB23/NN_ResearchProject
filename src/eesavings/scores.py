# Exit scores used in the final report:
#   1) max_softmax: top softmax probability of each exit (Fast yet Safe default, last exit = 1).
#   2) Static cost-aware exit rule (M4h): logistic regression per exit l < 9 predicting P(exit l agrees with exit 9)
#      from the output statistics of exits 1..l and the agreement of exit l with each earlier exit, trained once on
#      the 5,000 clean validation rows, then transformed by
#          score'_l = clip(1 - (1 - p_l) * (c_9 - c_1) / (c_9 - c_l), 0, 1)
#      so that one shared lambda allows earlier (cheaper) exits a proportionally larger disagreement risk.

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eesavings.fys import softmax


def max_softmax(logits):
    # (N, L, C) -> (N, L) max softmax scores in [0, 1], last column fixed to 1
    n_inputs, n_exits, _ = logits.shape
    scores = np.ones((n_inputs, n_exits))
    for exit_index in range(n_exits - 1):
        scores[:, exit_index] = softmax(logits[:, exit_index], axis=1).max(axis=1)
    return scores


def output_statistics(logits):
    # (N, C) logits of one exit -> (N, 3): log top probability, top1 - top2 margin, entropy
    probabilities = softmax(logits, axis=1)
    ordered = np.sort(probabilities, axis=1)
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-12), axis=1)
    return np.stack([np.log(ordered[:, -1] + 1e-12), ordered[:, -1] - ordered[:, -2], entropy], axis=1)


def _history_features(logits):
    # Features of each exit l = 1..8: output statistics of exits 1..l and agreement of exit l with each earlier exit
    statistics = [output_statistics(logits[:, exit_index]) for exit_index in range(8)]
    predictions = logits.argmax(axis=2)
    features = []
    for exit_index in range(8):
        agreements = [(predictions[:, exit_index] == predictions[:, earlier]).astype(float)[:, None]
                      for earlier in range(exit_index)]
        features.append(np.concatenate(statistics[:exit_index + 1] + agreements, axis=1))
    return features


def fit_cost_aware(val_logits):
    # Fits 8 logistic regressions on the 5,000 clean validation inputs (zero shift-time adaptation cost).
    # If an exit always (or never) agrees with exit 9 on val, we store that constant probability directly.
    features = _history_features(val_logits)
    predictions = val_logits.argmax(axis=2)
    agree = (predictions[:, :8] == predictions[:, 8:9]).astype(int)
    models = []
    for exit_index in range(8):
        target = agree[:, exit_index]
        if target.min() == target.max():
            models.append(float(target[0]))
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        models.append(model.fit(features[exit_index], target))
    return models


def cost_aware_scores(models, logits, fractions):
    # Cost-aware scores (N, 8) float32: rescale 1 - p_agree by (c_9 - c_1)/(c_9 - c_l) so cheaper exits exit earlier
    features = _history_features(logits)
    probabilities = np.ones((len(logits), 8))
    for exit_index, model in enumerate(models):
        if isinstance(model, float):
            probabilities[:, exit_index] = model
        else:
            probabilities[:, exit_index] = model.predict_proba(features[exit_index])[:, 1]
    multiplier = (fractions[8] - fractions[0]) / (fractions[8] - fractions[:8])
    return np.clip(1.0 - (1.0 - probabilities) * multiplier, 0.0, 1.0).astype(np.float32)
