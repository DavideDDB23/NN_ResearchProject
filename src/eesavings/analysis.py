# Shared evaluation helpers: splits, fast WSR-UCB threshold selection, run/logit loaders, and measurement.

import os

import numpy as np

from eesavings.data import N_TEST
from eesavings.fys import losses_and_exits
from eesavings.savings import (
    RESNET20_EXIT_MACS,
    RESNET20_FULL_MACS,
    cost_fractions,
    exit_distribution,
    savings_from_exits,
)

CIFAR_DIR = "outputs/cifar"
DATASETS = ["cifar10", "cifar100"]
REGIMES = ["joint", "disjoint", "mixed", "joint_sd"]
SEEDS = [0, 1, 2]

# Descending threshold grid; row 0 is lambda = 1 (no early exit).
LAMBDAS = np.concatenate([[1.0], 1 - np.logspace(-4, 0, 200)])
# Offline splits of the 10,000 test images: 4,000 adapt / 3,000 cal / 3,000 eval.
# Note: the online simulator (online.py) uses 4,000 cal / 3,000 adapt / 3,000 eval instead.
N_ADAPT = 4000
N_CAL = 3000


def run_dir(dataset, regime, seed, cifar_dir=CIFAR_DIR):
    return os.path.join(cifar_dir, dataset, regime, f"seed{seed}")


def all_runs():
    return [(dataset, regime, seed) for dataset in DATASETS for regime in REGIMES for seed in SEEDS]


def load_logits(dataset, regime, seed, corruption=None, severity=None, cifar_dir=CIFAR_DIR):
    # (10000, 9, C) float32 logits of the clean test set or of one (corruption, severity)
    preds_dir = os.path.join(run_dir(dataset, regime, seed, cifar_dir), "preds")
    if corruption is None:
        return np.load(os.path.join(preds_dir, "test_logits.npy"))
    all_severities = np.load(os.path.join(preds_dir, "cifar_c", f"{corruption}_logits.npy"), mmap_mode="r")
    return np.asarray(all_severities[severity - 1])


def load_labels(dataset, regime, seed, cifar_dir=CIFAR_DIR):
    return np.load(os.path.join(run_dir(dataset, regime, seed, cifar_dir), "preds", "test_labels.npy"))


def fractions_of(dataset):
    return cost_fractions(RESNET20_EXIT_MACS[dataset], RESNET20_FULL_MACS[dataset])


def make_splits(n_trials, n=N_TEST, n_adapt=N_ADAPT, n_cal=N_CAL, seed=0):
    # Deterministic list of (adapt, cal, eval) index arrays shared across all networks
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(n_trials):
        order = rng.permutation(n)
        splits.append((order[:n_adapt], order[n_adapt:n_adapt + n_cal], order[n_adapt + n_cal:]))
    return splits


def exits_all_lambdas(confidences):
    # 1-based exit (1..L) chosen for every threshold in LAMBDAS: (N, L) -> (K, N).
    # Counting exits whose running max stays <= lambda gives the index of the first exit strictly above lambda.
    running_max = np.maximum.accumulate(confidences[:, :-1], axis=1)
    return (running_max[None, :, :] <= LAMBDAS[:, None, None]).sum(axis=2) + 1


def consistency_losses(logits, confidences):
    # Consistency loss (exit used != exit 9) and 1-based exits for every lambda: (K, N) each
    return losses_and_exits(logits, np.zeros(len(logits), dtype=int), LAMBDAS, "prediction-consistency",
                            conf=confidences)


def wsr_log_capital(losses, mu, delta):
    # Vectorized _Kn(mu) of fys.ucb_wsr over all rows of losses (K, n), using the same running mean (muhat),
    # variance (sigma2), and betting fraction (nu). Positive log-capital at mu = eps means UCB < eps.
    x = np.asarray(losses, dtype=np.float64)
    n = x.shape[1]
    t = np.arange(1, n + 1)
    muhat = (np.cumsum(x, axis=1) + 0.5) / (1 + t)
    sigma2 = (np.cumsum((x - muhat) ** 2, axis=1) + 0.25) / (1 + t)
    sigma2 = np.concatenate([np.full((len(x), 1), 0.25), sigma2[:, :-1]], axis=1)
    nu = np.minimum(np.sqrt(2 * np.log(1 / delta) / n / sigma2), 1.0)
    return np.max(np.cumsum(np.log(1 - nu * (x - mu)), axis=1), axis=1) + np.log(delta)


def ucb_index_fast(cal_losses, eps, delta):
    # Last index before the first lambda whose WSR upper confidence bound is >= eps (identical to ucb_wsr root check)
    fail = np.flatnonzero(~(wsr_log_capital(cal_losses, eps, delta) > 0))
    if len(fail) == 0:
        return len(cal_losses) - 1
    return max(0, int(fail[0]) - 1)


def measure(losses, exits, threshold_index, rows, fractions):
    # Risk, savings and exit shares (pi_1..pi_9) at LAMBDAS[threshold_index] on the selected evaluation rows
    risk = float(losses[threshold_index, rows].mean())
    savings = float(savings_from_exits(exits[threshold_index, rows], fractions))
    shares = exit_distribution(exits[threshold_index, rows], len(fractions))
    return {"lambda": float(LAMBDAS[threshold_index]), "risk": risk, "savings": savings,
            **{f"pi_{exit_index + 1}": float(share) for exit_index, share in enumerate(shares)}}
