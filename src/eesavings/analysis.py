"""Provide offline split generation, logit loading, and vectorized WSR-UCB selection.

Offline experiments split the 10,000 test images into 4,000 adaptation, 3,000
calibration, and 3,000 evaluation rows; online streams use `online.disjoint_pools`.
"""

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

# Descending threshold grid starting at 1.0 (no early exits) with finer resolution near 1.0.
LAMBDAS = np.concatenate([[1.0], 1 - np.logspace(-4, 0, 200)])
# Offline split sizes for the 10,000 test images; online.py uses 4,000 cal / 3,000 adapt / 3,000 eval.
N_ADAPT = 4000
N_CAL = 3000


def run_dir(dataset, regime, seed, cifar_dir=CIFAR_DIR):
    return os.path.join(cifar_dir, dataset, regime, f"seed{seed}")


def all_runs():
    return [(dataset, regime, seed) for dataset in DATASETS for regime in REGIMES for seed in SEEDS]


def load_logits(dataset, regime, seed, corruption=None, severity=None, cifar_dir=CIFAR_DIR):
    """Load `(10000, 9, C)` float32 logits for clean test data or one `(corruption, severity)`."""
    preds_dir = os.path.join(run_dir(dataset, regime, seed, cifar_dir), "preds")
    if corruption is None:
        return np.load(os.path.join(preds_dir, "test_logits.npy"))
    all_severities = np.load(os.path.join(preds_dir, "cifar_c", f"{corruption}_logits.npy"), mmap_mode="r")
    return np.asarray(all_severities[severity - 1])


def load_labels(dataset, regime, seed, cifar_dir=CIFAR_DIR):
    return np.load(os.path.join(run_dir(dataset, regime, seed, cifar_dir), "preds", "test_labels.npy"))


def fractions_of(dataset):
    """Return cumulative MAC cost fractions for exits 1..9 relative to plain ResNet-20."""
    return cost_fractions(RESNET20_EXIT_MACS[dataset], RESNET20_FULL_MACS[dataset])


def make_splits(n_trials, n=N_TEST, n_adapt=N_ADAPT, n_cal=N_CAL, seed=0):
    """Return `n_trials` deterministic `(adapt, cal, eval)` index splits shared across networks."""
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(n_trials):
        order = rng.permutation(n)
        splits.append((order[:n_adapt], order[n_adapt:n_adapt + n_cal], order[n_adapt + n_cal:]))
    return splits


def exits_all_lambdas(confidences):
    """Return 1-indexed exits `(K, N)` chosen across all descending thresholds in `LAMBDAS`."""
    # Counting prefix exits whose running maximum stays <= threshold yields the first exit strictly above it.
    running_max = np.maximum.accumulate(confidences[:, :-1], axis=1)
    return (running_max[None, :, :] <= LAMBDAS[:, None, None]).sum(axis=2) + 1


def consistency_losses(logits, confidences):
    """Return binary consistency loss and 1-indexed exit matrices `(K, N)` across `LAMBDAS`."""
    # Consistency loss compares exits against exit 9 only, so dummy ground-truth labels suffice.
    return losses_and_exits(logits, np.zeros(len(logits), dtype=int), LAMBDAS, "prediction-consistency",
                            conf=confidences)


def wsr_log_capital(losses, mu, delta):
    """Return vectorized WSR betting log-capital at level `mu` for every row of `losses`.

    Matches `_Kn(mu)` in `fys.ucb_wsr` for `[0, 1]`-bounded losses (`B = 1`).
    A strictly positive value at `mu = eps` rejects the null hypothesis `risk >= eps`.
    """
    x = np.asarray(losses, dtype=np.float64)
    n = x.shape[1]
    t = np.arange(1, n + 1)
    muhat = (np.cumsum(x, axis=1) + 0.5) / (1 + t)
    sigma2 = (np.cumsum((x - muhat) ** 2, axis=1) + 0.25) / (1 + t)
    # Shift variance estimates by one step so each betting fraction nu_t depends only on past samples.
    sigma2 = np.concatenate([np.full((len(x), 1), 0.25), sigma2[:, :-1]], axis=1)
    nu = np.minimum(np.sqrt(2 * np.log(1 / delta) / n / sigma2), 1.0)
    return np.max(np.cumsum(np.log(1 - nu * (x - mu)), axis=1), axis=1) + np.log(delta)


def ucb_index_fast(cal_losses, eps, delta):
    """Return the lowest-threshold index in `LAMBDAS` certified by fixed-sequence WSR-UCB.

    Stops before the first grid index whose WSR upper confidence bound reaches or exceeds `eps`.
    """
    # Check log-capital directly instead of solving for each root, which is equivalent for monotone _Kn.
    fail = np.flatnonzero(~(wsr_log_capital(cal_losses, eps, delta) > 0))
    if len(fail) == 0:
        return len(cal_losses) - 1
    return max(0, int(fail[0]) - 1)


def measure(losses, exits, threshold_index, rows, fractions):
    """Return threshold, consistency risk, MAC savings, and exit shares `pi_1..pi_9` on `rows`."""
    risk = float(losses[threshold_index, rows].mean())
    savings = float(savings_from_exits(exits[threshold_index, rows], fractions))
    shares = exit_distribution(exits[threshold_index, rows], len(fractions))
    return {"lambda": float(LAMBDAS[threshold_index]), "risk": risk, "savings": savings,
            **{f"pi_{exit_index + 1}": float(share) for exit_index, share in enumerate(shares)}}
