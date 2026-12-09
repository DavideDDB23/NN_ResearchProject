"""Calcola lo score `max_softmax` e la regola di uscita statica cost-aware (`M4h`).

La regola cost-aware fitta una logistic regression per ogni exit intermedio sui logits
di clean validation e riscala la probabilità di disaccordo in base ai savings rimanenti.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eesavings.fys import softmax


# Calcola la confidenza max_softmax con shape (N, L) per tutti gli exit.
# L'ultimo exit ha score fisso a 1.0 così ogni input esce al più tardi all'exit finale.
def max_softmax(logits):
    n_inputs, n_exits, _ = logits.shape
    scores = np.ones((n_inputs, n_exits))
    for exit_index in range(n_exits - 1):
        scores[:, exit_index] = softmax(logits[:, exit_index], axis=1).max(axis=1)
    return scores


# Estrae 3 statistiche per immagine, con shape (N, 3), dai logits di un singolo exit:
# log della probabilità top-1, margine tra top-1 e top-2, ed entropia della distribuzione.
def output_statistics(logits):
    probabilities = softmax(logits, axis=1)
    # Ordinamento crescente: ordered[:, -1] è la probabilità top-1 e ordered[:, -2] la top-2.
    ordered = np.sort(probabilities, axis=1)
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-12), axis=1)
    return np.stack([np.log(ordered[:, -1] + 1e-12), ordered[:, -1] - ordered[:, -2], entropy], axis=1)


# Costruisce le matrici di feature causali per gli exit 1..8, usando solo gli exit già calcolati (1..l)
# e l'accordo con le predizioni precedenti, senza mai guardare exit futuri.
def _history_features(logits):
    statistics = [output_statistics(logits[:, exit_index]) for exit_index in range(8)]
    predictions = logits.argmax(axis=2)
    features = []
    for exit_index in range(8):
        # Flag binari (0/1) che indicano se questo exit predice la stessa classe di ciascun exit precedente.
        agreements = [(predictions[:, exit_index] == predictions[:, earlier]).astype(float)[:, None]
                      for earlier in range(exit_index)]
        features.append(np.concatenate(statistics[:exit_index + 1] + agreements, axis=1))
    return features


# Allena 8 logistic regression sui logits di clean validation per stimare se ciascun exit concorda con exit 9.
# Salva un float costante se un exit ha sempre lo stesso target su tutto il validation set.
def fit_cost_aware(val_logits):
    features = _history_features(val_logits)
    predictions = val_logits.argmax(axis=2)
    agree = (predictions[:, :8] == predictions[:, 8:9]).astype(int)
    models = []
    for exit_index in range(8):
        target = agree[:, exit_index]
        # Evita errori di scikit-learn quando target contiene una sola classe (tutti 0 o tutti 1).
        if target.min() == target.max():
            models.append(float(target[0]))
            continue
        # StandardScaler porta le feature (scale diverse) a media 0 e std 1 prima della penalità L2.
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        models.append(model.fit(features[exit_index], target))
    return models


# Restituisce gli score cost-aware con shape (N, 8) in float32 da usare con una singola soglia condivisa.
# Penalizza meno gli exit molto precoci perché offrono un risparmio residuo maggiore rispetto a exit 9.
def cost_aware_scores(models, logits, fractions):
    features = _history_features(logits)
    probabilities = np.ones((len(logits), 8))
    for exit_index, model in enumerate(models):
        if isinstance(model, float):
            probabilities[:, exit_index] = model
        else:
            probabilities[:, exit_index] = model.predict_proba(features[exit_index])[:, 1]
    # Riscala il disaccordo stimato (1 - p_l) in modo inversamente proporzionale al risparmio residuo (c_9 - c_l).
    multiplier = (fractions[8] - fractions[0]) / (fractions[8] - fractions[:8])
    return np.clip(1.0 - (1.0 - probabilities) * multiplier, 0.0, 1.0).astype(np.float32)
