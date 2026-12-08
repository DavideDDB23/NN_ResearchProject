"""Compute `max_softmax` scores and the static cost-aware exit rule.

The cost-aware rule fits one logistic regression per intermediate exit on clean
validation logits and rescales disagreement probabilities by remaining savings.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eesavings.fys import softmax


def max_softmax(logits):
    """Return `(N, L)` maximum softmax scores with the final exit fixed to 1.0."""
    n_inputs, n_exits, _ = logits.shape
    scores = np.ones((n_inputs, n_exits))
    for exit_index in range(n_exits - 1):
        scores[:, exit_index] = softmax(logits[:, exit_index], axis=1).max(axis=1)
    return scores


def output_statistics(logits):
    """Return `(N, 3)` per-exit features: log top probability, top-2 margin, and entropy."""
    probabilities = softmax(logits, axis=1)
    ordered = np.sort(probabilities, axis=1)
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-12), axis=1)
    return np.stack([np.log(ordered[:, -1] + 1e-12), ordered[:, -1] - ordered[:, -2], entropy], axis=1)


def _history_features(logits):
    """Build causal feature matrices for exits 1..8 using only exits `1..l` and prior agreements."""
    statistics = [output_statistics(logits[:, exit_index]) for exit_index in range(8)]
    predictions = logits.argmax(axis=2)
    features = []
    for exit_index in range(8):
        agreements = [(predictions[:, exit_index] == predictions[:, earlier]).astype(float)[:, None]
                      for earlier in range(exit_index)]
        features.append(np.concatenate(statistics[:exit_index + 1] + agreements, axis=1))
    return features


def fit_cost_aware(val_logits):
    """Fit eight clean-validation logistic regressions predicting agreement with exit 9.

    Stores a constant float when an exit always or never agrees with exit 9 on `val_logits`.
    """
    features = _history_features(val_logits)
    predictions = val_logits.argmax(axis=2)
    agree = (predictions[:, :8] == predictions[:, 8:9]).astype(int)
    models = []
    for exit_index in range(8):
        target = agree[:, exit_index]
        # Avoid scikit-learn single-class fit errors if one exit agrees or disagrees on all inputs.
        if target.min() == target.max():
            models.append(float(target[0]))
            continue
        # Standardize mixed-scale features before L2-penalized logistic regression.
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        models.append(model.fit(features[exit_index], target))
    return models


def cost_aware_scores(models, logits, fractions):
    """Return `(N, 8)` float32 cost-scaled scores for use with one shared threshold."""
    features = _history_features(logits)
    probabilities = np.ones((len(logits), 8))
    for exit_index, model in enumerate(models):
        if isinstance(model, float):
            probabilities[:, exit_index] = model
        else:
            probabilities[:, exit_index] = model.predict_proba(features[exit_index])[:, 1]
    # Scale estimated disagreement (1 - p_l) inversely by remaining savings (c_9 - c_l) for a myopic stop-vs-exit-9 rule.
    multiplier = (fractions[8] - fractions[0]) / (fractions[8] - fractions[:8])
    return np.clip(1.0 - (1.0 - probabilities) * multiplier, 0.0, 1.0).astype(np.float32)
