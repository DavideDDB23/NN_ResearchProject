# Calibrates the two total-variation thresholds on clean streams (seed 0, the 4 networks of each dataset,
# 10 repetitions of 40,000 inputs, moving average over EMA_WINDOW inputs): the smallest kappa in GRID with at most
# 1% false alarms.
#   guard_kappa  reference taken at input 10,000; max TV over inputs 10,001..40,000 (used by M7wg, M7wgd)
#   start_kappa  reference fixed to the mean exit-1 probabilities of the clean calibration pool; max TV over all
#                inputs (used by M7wgd)
# Writes outputs/online/detectors.json. Usage: python scripts/04_online/calibrate_detectors.py

import argparse
import json
import os

import numpy as np

from eesavings.analysis import DATASETS, REGIMES, load_logits
from eesavings.online import EMA_WINDOW, Stream, disjoint_pools, exit1_probabilities

GRID = [0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
N_INPUTS, T_REFERENCE, REPS = 40000, 10000, 10


def worst_clean_distances(dataset, regime):
    # Track the max Total Variation distance TV(p, q) = 0.5 * sum(|p - q|) of the EMA exit-1 probabilities
    # against the clean calibration mean (start detector) and against the state at t = 10,000 (guard).
    calibration_rows, stream_rows = disjoint_pools()
    logits = load_logits(dataset, regime, 0)
    exit1 = exit1_probabilities(logits[stream_rows])
    clean_mean = exit1_probabilities(logits[calibration_rows]).mean(axis=0).astype(np.float64)
    stream = Stream([("clean", N_INPUTS)], REPS, seed=0)
    moving_mean = np.tile(clean_mean, (REPS, 1))
    guard_reference = None
    worst_guard = np.zeros(REPS)
    worst_start = np.zeros(REPS)
    for t in range(N_INPUTS):
        moving_mean += (exit1[stream.rows[:, t]] - moving_mean) / EMA_WINDOW
        worst_start = np.maximum(worst_start, 0.5 * np.abs(moving_mean - clean_mean).sum(axis=1))
        if t == T_REFERENCE - 1:
            guard_reference = moving_mean.copy()
        elif t >= T_REFERENCE:
            worst_guard = np.maximum(worst_guard, 0.5 * np.abs(moving_mean - guard_reference).sum(axis=1))
    return worst_guard, worst_start


def pick_kappa(worst):
    # Smallest threshold of GRID exceeded on at most 1% of the clean streams (None if there is none)
    candidates = [kappa for kappa in GRID if np.mean(worst > kappa) <= 0.01]
    return min(candidates, default=None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/online/detectors.json")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    result = {}
    for dataset in DATASETS:
        distances = [worst_clean_distances(dataset, regime) for regime in REGIMES]
        worst_guard = np.concatenate([guard for guard, _ in distances])
        worst_start = np.concatenate([start for _, start in distances])
        guard_kappa = pick_kappa(worst_guard)
        start_kappa = pick_kappa(worst_start)
        result[dataset] = {"guard_kappa": guard_kappa, "start_kappa": start_kappa, "window": EMA_WINDOW}
        print(f"{dataset:8s}: guard_kappa = {guard_kappa} (max clean TV {worst_guard.max():.4f}); "
              f"start_kappa = {start_kappa} (max clean TV {worst_start.max():.4f})")

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
