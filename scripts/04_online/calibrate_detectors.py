"""Calibra su stream clean le threshold di total variation del detector di partenza e del guard.

Per entrambe sceglie il valore più piccolo della grid superato al massimo nell'1% dei 40 stream clean
(4 regimi x 10 repetition per dataset). Scrive `results/detectors.json`, letto da `run_online.py`.
"""

import json

import numpy as np

from eesavings.analysis import DATASETS, REGIMES, load_logits
from eesavings.online import EMA_WINDOW, Stream, disjoint_pools, exit1_probabilities, tv_distance

# Threshold candidate di total variation.
GRID = [0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
# Lunghezza degli stream clean, step in cui si fissa il riferimento del guard e numero di repetition.
N_INPUTS, T_REFERENCE, REPS = 40000, 10000, 10
# Seed degli stream di calibrazione, diverso dal seed 0 degli stream di run_online.py: i false alarm si contano su
# sequenze clean che la calibrazione non ha visto.
STREAM_SEED = 2
OUT = "results/detectors.json"


# Simula stream solo clean per la network con seed 0 e restituisce, per ogni repetition, la distanza massima
# di total variation raggiunta dal guard e dal detector di partenza. Sono le distanze che le threshold devono tollerare
# senza scattare in assenza di shift.
def worst_clean_distances(dataset, regime):
    calibration_rows, stream_rows = disjoint_pools()
    logits = load_logits(dataset, regime, 0)
    # Probabilità di exit 1 delle righe del pool (6000, C) e loro media sulle righe di calibration (C,).
    exit1 = exit1_probabilities(logits[stream_rows])
    clean_mean = exit1_probabilities(logits[calibration_rows]).mean(axis=0).astype(np.float64)
    stream = Stream([("clean", N_INPUTS)], REPS, seed=STREAM_SEED)
    moving_mean = np.tile(clean_mean, (REPS, 1))
    guard_reference = None
    worst_guard = np.zeros(REPS)
    worst_start = np.zeros(REPS)
    for t in range(N_INPUTS):
        # Stessa moving average di online.simulate, con weight 1 / EMA_WINDOW.
        moving_mean += (exit1[stream.rows[:, t]] - moving_mean) / EMA_WINDOW
        # Detector di partenza: distanza dalla media clean di calibration.
        worst_start = np.maximum(worst_start, tv_distance(moving_mean, clean_mean))
        # Guard: la moving average si fotografa a T_REFERENCE, come quando il guard salva il riferimento dopo il fit,
        # e da lì si misura la distanza da quel riferimento.
        if t == T_REFERENCE - 1:
            guard_reference = moving_mean.copy()
        elif t >= T_REFERENCE:
            worst_guard = np.maximum(worst_guard, tv_distance(moving_mean, guard_reference))
    return worst_guard, worst_start


# Restituisce il valore più piccolo di GRID superato al massimo nell'1% degli stream, oppure None se non ce n'è.
def pick_kappa(worst):
    candidates = [kappa for kappa in GRID if np.mean(worst > kappa) <= 0.01]
    return min(candidates, default=None)


# Per ogni dataset unisce le distanze dei 4 regimi, sceglie le due threshold e le salva in detectors.json.
def main():
    result = {}
    for dataset in DATASETS:
        distances = [worst_clean_distances(dataset, regime) for regime in REGIMES]
        worst_guard = np.concatenate([guard for guard, _ in distances])
        worst_start = np.concatenate([start for _, start in distances])
        guard_kappa = pick_kappa(worst_guard)
        start_kappa = pick_kappa(worst_start)
        result[dataset] = {"guard_kappa": guard_kappa, "start_kappa": start_kappa}
        print(f"{dataset:8s}: guard_kappa = {guard_kappa} (max clean TV {worst_guard.max():.4f}); "
              f"start_kappa = {start_kappa} (max clean TV {worst_start.max():.4f})")

    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
