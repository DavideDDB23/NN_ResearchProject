"""Natural shift: valuta su CIFAR-10.1 v6 `clean_threshold`, `recalibrated_threshold` e le map offline sui logits.

Se mancano, esporta prima i logits delle 12 network CIFAR-10 sulle 2.000 immagini di CIFAR-10.1 in
`outputs/cifar101`. Per i confronti con recalibration, sul clean CIFAR-10 si usano fold da 1.000 immagini come quelli
di CIFAR-10.1, così il bound WSR lavora con lo stesso numero di sample. Scrive una riga per network in
`results/cifar101.csv`.
"""

import os

import numpy as np
import pandas as pd
import torch

from eesavings.analysis import REGIMES, SEEDS, fractions_of, load_logits, run_dir
from eesavings.models import MultiExitResNet20, predict
from eesavings.online import first_exit, fit_vector_scaling, restart_lambda, tables, ucb_lambda
from eesavings.train import load_model

DATA_DIR = "data/cifar10.1"
OUT_DIR = "outputs/cifar101"
# Costo cumulativo relativo degli exit 1..9 per CIFAR-10.
FRACTIONS = fractions_of("cifar10")


# Esegue ogni network CIFAR-10 sulle 2.000 immagini di CIFAR-10.1 (su CPU) e salva label e logits (2000, 9, 10).
def export_logits():
    torch.set_num_threads(1)
    os.makedirs(OUT_DIR, exist_ok=True)
    images = np.load(os.path.join(DATA_DIR, "cifar10.1_v6_data.npy"), allow_pickle=False)
    labels = np.load(os.path.join(DATA_DIR, "cifar10.1_v6_labels.npy"), allow_pickle=False).astype(int)
    np.save(os.path.join(OUT_DIR, "labels.npy"), labels)
    for regime in REGIMES:
        for seed in SEEDS:
            model = load_model(MultiExitResNet20(10), os.path.join(run_dir("cifar10", regime, seed), "model.pt")).eval()
            logits, _ = predict(model, images, "cifar10", "cpu")
            np.save(os.path.join(OUT_DIR, f"{regime}_seed{seed}_logits.npy"), logits.astype(np.float32))


# MAC savings rispetto alla ResNet-20 plain e consistency risk alla threshold data, con vector scaling opzionale.
def savings_and_risk(logits, threshold, scale=None, bias=None):
    scores, predictions = tables(logits, scale, bias)
    # Exit 0-based scelto (8 = exit 9) e disagreement con exit 9.
    exits = first_exit(scores, threshold)
    disagree = predictions[np.arange(len(exits)), exits] != predictions[:, 8]
    return 1.0 - FRACTIONS[exits].mean(), float(disagree.mean())


# Recalibration a due fold: calibra la threshold su una metà e misura i savings sull'altra, poi scambia le metà.
# Restituisce la media dei savings sui due fold.
def recalibrated_savings(half_a, half_b):
    return np.mean([savings_and_risk(evaluation, ucb_lambda(calibration))[0]
                    for calibration, evaluation in [(half_a, half_b), (half_b, half_a)]])


# Guadagno di savings delle map offline, fittate su una metà e valutate sull'altra, poi con le metà scambiate.
# Logits originali e logits con map sono valutati ciascuno alla propria threshold oracle, cioè la migliore con
# risk <= EPS sul fold di evaluation. Restituisce la media del guadagno sui due fold.
def map_gain(half_a, half_b):
    gains = []
    for calibration, evaluation in [(half_a, half_b), (half_b, half_a)]:
        # Weight uniformi: restart_lambda diventa una ricerca empirica della threshold migliore sul fold.
        uniform = np.ones(len(evaluation))
        plain = savings_and_risk(evaluation, restart_lambda(evaluation, uniform, FRACTIONS, None, None))[0]
        scale, bias, _ = fit_vector_scaling(calibration)
        oracle_threshold = restart_lambda(evaluation, uniform, FRACTIONS, scale, bias)
        gains.append(savings_and_risk(evaluation, oracle_threshold, scale, bias)[0] - plain)
    return np.mean(gains)


# Per ogni network CIFAR-10: risk di clean_threshold su CIFAR-10.1, savings di recalibrated_threshold a due fold su
# clean e CIFAR-10.1 e guadagno delle map offline su CIFAR-10.1.
def main():
    if not os.path.exists(os.path.join(OUT_DIR, "labels.npy")):
        export_logits()
    # Le 2.000 immagini di CIFAR-10.1 divise in due metà fisse da 1.000.
    order = np.random.default_rng(0).permutation(len(np.load(os.path.join(OUT_DIR, "labels.npy"))))
    half_a, half_b = order[:len(order) // 2], order[len(order) // 2:]
    # Il test clean CIFAR-10 diviso in due metà casuali da 5.000 con seed 0: una per calibrare clean_threshold e
    # l'altra per i fold clean. Le righe restano nell'ordine della permutazione, così i primi 1.000 indici di ogni
    # metà sono un campione casuale.
    clean_order = np.random.default_rng(0).permutation(10000)
    calibration_rows, other_rows = clean_order[:5000], clean_order[5000:]
    results = []
    for regime in REGIMES:
        for seed in SEEDS:
            clean = load_logits("cifar10", regime, seed)
            shifted = np.load(os.path.join(OUT_DIR, f"{regime}_seed{seed}_logits.npy"))
            # clean_threshold: threshold calibrated su 5.000 immagini clean e valutata su tutto CIFAR-10.1.
            clean_threshold_risk = savings_and_risk(shifted, ucb_lambda(clean[calibration_rows]))[1]
            # recalibrated_threshold a due fold con 1.000 righe per fold sia sul clean sia su CIFAR-10.1.
            recalibrated_clean = recalibrated_savings(clean[calibration_rows[:1000]], clean[other_rows[:1000]])
            recalibrated_shifted = recalibrated_savings(shifted[half_a], shifted[half_b])
            maps_gain = map_gain(shifted[half_a], shifted[half_b])
            results.append({"regime": regime, "seed": seed, "clean_threshold_risk": clean_threshold_risk,
                            "recalibrated_clean": recalibrated_clean, "recalibrated_shifted": recalibrated_shifted,
                            "maps_gain": maps_gain})
    pd.DataFrame(results).to_csv("results/cifar101.csv", index=False)


if __name__ == "__main__":
    main()
