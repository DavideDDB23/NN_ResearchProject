# Calibrate both total-variation thresholds on clean streams (seed 0, 4 networks/dataset, 10 repetitions,
# 40,000 inputs, EMA window 1,000): smallest kappa in GRID with <= 1% false alarms.
#   guard_kappa  reference set at input 10,000; max TV over inputs 10,001..40,000 (used by M7wg, M7wgd)
#   start_kappa  reference fixed to mean exit-1 probs on clean cal pool; max TV over inputs 1..40,000 (M7wgd)
# Writes outputs/online/detectors.json. Usage: python scripts/04_online/calibrate_detectors.py

import argparse
import json
import os

import numpy as np

from eesavings.analysis import DATASETS, REGIMES, load_logits
from eesavings.online import Stream, disjoint_pools, exit1_probs

GRID = [0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
T, T_REF, REPS, WINDOW = 40000, 10000, 10, 1000


def max_tv_both(dataset, regime):
    cal_rows, stream_rows = disjoint_pools()
    logits = load_logits(dataset, regime, 0)
    p1 = exit1_probs(logits[stream_rows])
    clean_ref = exit1_probs(logits[cal_rows]).mean(axis=0).astype(np.float64)
    stream = Stream([("clean", T)], REPS, seed=0)
    ema = np.tile(clean_ref, (REPS, 1))
    ref_guard = None
    worst_guard = np.zeros(REPS)
    worst_start = np.zeros(REPS)
    for t in range(T):
        ema += (p1[stream.idx[:, t]] - ema) / WINDOW
        worst_start = np.maximum(worst_start, 0.5 * np.abs(ema - clean_ref).sum(axis=1))
        if t == T_REF - 1:
            ref_guard = ema.copy()
        elif t >= T_REF:
            worst_guard = np.maximum(worst_guard, 0.5 * np.abs(ema - ref_guard).sum(axis=1))
    return worst_guard, worst_start


def pick_kappa(worst):
    rates = {k: float(np.mean(worst > k)) for k in GRID}
    return min([k for k in GRID if rates[k] <= 0.01], default=None), rates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/online/detectors.json")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    result = {}
    for ds in DATASETS:
        pairs = [max_tv_both(ds, r) for r in REGIMES]
        wg = np.concatenate([p[0] for p in pairs])
        ws = np.concatenate([p[1] for p in pairs])
        kg, _ = pick_kappa(wg)
        ks, _ = pick_kappa(ws)
        result[ds] = {"guard_kappa": kg, "start_kappa": ks, "window": WINDOW}
        print(f"{ds:8s}: guard_kappa = {kg} (max clean TV {wg.max():.4f}); "
              f"start_kappa = {ks} (max clean TV {ws.max():.4f})")

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
