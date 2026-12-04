# Phase C v3 (outputs/fable_review/fase_c_v3/SPEC.md, "Due controlli in più"): the threshold kappa_start of the
# detector that starts the phase of M7wgd, chosen on clean streams only, by the rule of the guard (guard_calibrate.py).
# Clean streams of 40,000 inputs, the 4 networks of seed 0 of each dataset, 10 repetitions (the same stream draws as
# the runner with seed 0); the moving average of the exit-1 probabilities is the one of sim.py (weight 1/window per
# input, start from the mean over the clean calibration rows); the reference is that same mean, fixed; a run raises a
# false alarm if the total variation from the reference goes above kappa at any input. For each dataset the rule takes
# the smallest kappa of the grid with false alarms in at most 1% of the runs.
# Written by Opus 5.5, 4 December 2026. Usage (from the repository root):
#   python outputs/fable_review/fase_c_v3/trigger_calibrate.py > outputs/fable_review/fase_c_v3/trigger_calibrate.log

import os
import sys

import numpy as np

FC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fase_c")
sys.path.insert(0, FC)
sys.path.insert(0, "scripts/6_block3_review")
from run import load_domains  # noqa: E402
from sim import Stream, exit1_probs  # noqa: E402

GRID = [0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
T, REPS, WINDOW = 40000, 10, 1000


def max_tv(dataset, regime):
    base = load_domains(dataset, regime, 0, ["clean"])
    p1 = exit1_probs(base["logits"]["clean"])
    stream = Stream([("clean", T)], REPS, seed=0)
    ref = exit1_probs(base["cal"]["clean"]).mean(axis=0).astype(np.float64)
    ema = np.tile(ref, (REPS, 1))
    worst = np.zeros(REPS)
    for t in range(T):
        ema += (p1[stream.idx[:, t]] - ema) / WINDOW
        worst = np.maximum(worst, 0.5 * np.abs(ema - ref).sum(axis=1))
    return worst


def main():
    for dataset in ["cifar10", "cifar100"]:
        worst = np.concatenate([max_tv(dataset, r) for r in ["joint", "disjoint", "mixed", "joint_sd"]])
        rates = {k: float(np.mean(worst > k)) for k in GRID}
        chosen = min([k for k in GRID if rates[k] <= 0.01], default=None)
        print(f"{dataset}: {len(worst)} runs; largest TV per run: median {np.median(worst):.4f}, max {worst.max():.4f}")
        print(f"   false alarm rate by kappa: {rates}")
        print(f"   chosen kappa: {chosen}")


if __name__ == "__main__":
    main()
