"""Valuta le 12 reti CIFAR-10 sulle 2.000 nuove immagini di CIFAR-10.1 v6."""

import os

import numpy as np
import pandas as pd

from eesavings.analysis import REGIMES, SEEDS, fractions_of, load_logits, run_dir
from eesavings.fys import first_exit
from eesavings.models import MultiExitResNet20, predict
from eesavings.online import fit_vector_scaling, restart_lambda, tables, ucb_lambda
from eesavings.train import load_model

DATA_DIR = "data/cifar10.1"
OUT_DIR = "outputs/cifar101"
FRACTIONS = fractions_of("cifar10")


def export_logits():
    """Calcola sulla CPU solo i logits mancanti (2000, 9, 10). Il confronto non usa le label di CIFAR-10.1."""
    os.makedirs(OUT_DIR, exist_ok=True)
    images = None
    for regime in REGIMES:
        for seed in SEEDS:
            path = os.path.join(OUT_DIR, f"{regime}_seed{seed}_logits.npy")
            if os.path.exists(path):
                continue
            if images is None:
                images = np.load(os.path.join(DATA_DIR, "cifar10.1_v6_data.npy"), allow_pickle=False)
            model = load_model(MultiExitResNet20(10), os.path.join(run_dir("cifar10", regime, seed), "model.pt"))
            logits, _ = predict(model, images, "cifar10", "cpu")
            # La rinomina finale evita che un'interruzione lasci un file incompleto.
            with open(path + ".tmp", "wb") as file:
                np.save(file, logits)
            os.replace(path + ".tmp", path)


def savings_and_risk(logits, threshold, scale=None, bias=None):
    """Misura i savings e il consistency risk a una threshold fissata."""
    scores, predictions = tables(logits, scale, bias)
    # Gli indici sono 0-based. Il valore 8 indica che l'input è arrivato all'exit 9.
    exits = first_exit(scores, threshold)
    disagree = predictions[np.arange(len(exits)), exits] != predictions[:, 8]
    return 1.0 - FRACTIONS[exits].mean(), float(disagree.mean())


def recalibrated_savings(half_a, half_b):
    """Usa un fold per la calibration e l'altro per l'evaluation, poi scambia i fold e fa la media."""
    return np.mean([savings_and_risk(evaluation, ucb_lambda(calibration))[0]
                    for calibration, evaluation in [(half_a, half_b), (half_b, half_a)]])


def map_gain(half_a, half_b):
    """Misura il gain del vector scaling scegliendo la threshold separatamente prima e dopo il fit."""
    gains = []
    for calibration, evaluation in [(half_a, half_b), (half_b, half_a)]:
        # In entrambi i casi massimizziamo i savings con risk ≤ EPS sul fold di evaluation.
        # È un confronto oracle perché usiamo gli stessi dati per scegliere e valutare la threshold.
        uniform = np.ones(len(evaluation))
        plain = savings_and_risk(evaluation, restart_lambda(evaluation, uniform, FRACTIONS, None, None))[0]
        # Il fit di scale e bias usa solo il fold di calibration.
        scale, bias, _ = fit_vector_scaling(calibration)
        oracle_threshold = restart_lambda(evaluation, uniform, FRACTIONS, scale, bias)
        gains.append(savings_and_risk(evaluation, oracle_threshold, scale, bias)[0] - plain)
    return np.mean(gains)


def main():
    """Confronta i savings su fold da 1.000 immagini. Per il risk sotto shift calibra su 5.000 immagini clean."""
    export_logits()
    # La permutazione è identica per tutte le reti.
    order = np.random.default_rng(0).permutation(2000)
    half_a, half_b = order[:1000], order[1000:]
    # La threshold clean si calibra su 5.000 immagini. Per il confronto a parità di dati
    # si usano le prime 1.000 immagini di ciascuna metà, come su CIFAR-10.1.
    clean_order = np.random.default_rng(0).permutation(10000)
    calibration_rows, other_rows = clean_order[:5000], clean_order[5000:]
    results = []
    for regime in REGIMES:
        for seed in SEEDS:
            clean = load_logits("cifar10", regime, seed)
            shifted = np.load(os.path.join(OUT_DIR, f"{regime}_seed{seed}_logits.npy"))
            clean_threshold_risk = savings_and_risk(shifted, ucb_lambda(clean[calibration_rows]))[1]
            recalibrated_clean = recalibrated_savings(clean[calibration_rows[:1000]], clean[other_rows[:1000]])
            recalibrated_shifted = recalibrated_savings(shifted[half_a], shifted[half_b])
            maps_gain = map_gain(shifted[half_a], shifted[half_b])
            results.append({"regime": regime, "seed": seed, "clean_threshold_risk": clean_threshold_risk,
                            "recalibrated_clean": recalibrated_clean, "recalibrated_shifted": recalibrated_shifted,
                            "maps_gain": maps_gain})
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(results).to_csv("results/cifar101.csv", index=False)


if __name__ == "__main__":
    main()
