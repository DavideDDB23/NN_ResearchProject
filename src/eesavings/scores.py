"""Costruisce lo score cost-aware usando solo il validation set clean."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eesavings.fys import softmax


def output_statistics(logits):
    """Dai logits (N, C) ricava una matrice (N, 3) con il log della probabilità top-1, il margin e l'entropy."""
    probabilities = softmax(logits, axis=1)
    # Il margin è la differenza tra le due probabilità più alte, nelle ultime due colonne dopo il sort.
    ordered = np.sort(probabilities, axis=1)
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-12), axis=1)
    return np.stack([np.log(ordered[:, -1] + 1e-12), ordered[:, -1] - ordered[:, -2], entropy], axis=1)


def _history_features(logits):
    """Costruisce le feature di ogni exit usando solo le predizioni già disponibili."""
    statistics = [output_statistics(logits[:, exit_index]) for exit_index in range(8)]
    predictions = logits.argmax(axis=2)
    features = []
    for exit_index in range(8):
        # Al primo exit usiamo solo le sue tre statistiche. Al secondo abbiamo sei statistiche
        # e un indicatore che vale 1 se i due exit predicono la stessa classe.
        agreements = [(predictions[:, exit_index] == predictions[:, earlier]).astype(float)[:, None]
                      for earlier in range(exit_index)]
        features.append(np.concatenate(statistics[:exit_index + 1] + agreements, axis=1))
    return features


def fit_cost_aware(val_logits):
    """Allena una logistic regression per ogni exit intermedio per stimare l'agreement con l'exit 9."""
    features = _history_features(val_logits)
    predictions = val_logits.argmax(axis=2)
    # Il target (N, 8) vale 1 dove la classe predetta coincide con quella dell'exit 9.
    agree = (predictions[:, :8] == predictions[:, 8:9]).astype(int)
    models = []
    for exit_index in range(8):
        target = agree[:, exit_index]
        # La logistic regression richiede due classi. Se questa head concorda sempre
        # o mai con l'exit 9, usiamo direttamente la probabilità osservata (1 o 0).
        if target.min() == target.max():
            models.append(float(target[0]))
            continue
        # StandardScaler rende confrontabili le feature prima della penalità L2.
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        models.append(model.fit(features[exit_index], target))
    return models


def cost_aware_scores(models, logits, fractions):
    """Restituisce gli score cost-aware (N, 8) in float32 da confrontare con una sola threshold."""
    features = _history_features(logits)
    probabilities = np.empty((len(logits), 8))
    for index, model in enumerate(models):
        if isinstance(model, float):
            probabilities[:, index] = model
        else:
            # La seconda colonna stima la probabilità che la head concordi con l'exit 9.
            probabilities[:, index] = model.predict_proba(features[index])[:, 1]
    # Lo score penalizza di più il disagreement stimato (1 − p) quando restano meno MAC da risparmiare.
    # Il moltiplicatore vale 1 al primo exit e cresce negli exit successivi.
    multiplier = (fractions[8] - fractions[0]) / (fractions[8] - fractions[:8])
    return np.clip(1.0 - (1.0 - probabilities) * multiplier, 0.0, 1.0).astype(np.float32)
