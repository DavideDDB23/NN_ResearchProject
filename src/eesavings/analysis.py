"""Fornisce split offline, caricamento dei logits salvati e selezione vettorizzata WSR-UCB.

Gli esperimenti offline dividono le 10.000 immagini di test in 4.000 adaptation, 3.000
calibration e 3.000 evaluation; gli stream online usano invece `online.disjoint_pools`.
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

# Cartella con checkpoint e logits esportati delle network CIFAR.
CIFAR_DIR = "outputs/cifar"
# 2 dataset x 4 training regime x 3 seed = 24 network.
DATASETS = ["cifar10", "cifar100"]
REGIMES = ["joint", "disjoint", "mixed", "joint_sd"]
SEEDS = [0, 1, 2]

# Griglia decrescente di 201 threshold da 1.0 (nessun early exit) a 0.0, più fitta vicino a 1.0.
LAMBDAS = np.concatenate([[1.0], 1 - np.logspace(-4, 0, 200)])
# Dimensioni degli split offline sulle 10.000 immagini di test (online.py usa invece 4.000 cal / 3.000 adapt / 3.000 eval).
N_ADAPT = 4000
N_CAL = 3000


# Restituisce il path della cartella di una specifica network (dataset, regime, seed).
def run_dir(dataset, regime, seed, cifar_dir=CIFAR_DIR):
    return os.path.join(cifar_dir, dataset, regime, f"seed{seed}")


# Restituisce la lista di tutte le 24 combinazioni (dataset, regime, seed) addestrate.
def all_runs():
    return [(dataset, regime, seed) for dataset in DATASETS for regime in REGIMES for seed in SEEDS]


# Carica i logits float32 con shape (10000, 9, C) del test pulito oppure di una coppia (corruzione, severity).
def load_logits(dataset, regime, seed, corruption=None, severity=None, cifar_dir=CIFAR_DIR):
    preds_dir = os.path.join(run_dir(dataset, regime, seed, cifar_dir), "preds")
    if corruption is None:
        return np.load(os.path.join(preds_dir, "test_logits.npy"))
    # mmap_mode="r" legge dal disco solo la slice della severity richiesta senza caricare tutte e 5 le severity.
    all_severities = np.load(os.path.join(preds_dir, "cifar_c", f"{corruption}_logits.npy"), mmap_mode="r")
    return np.asarray(all_severities[severity - 1])


# Carica le 10.000 label di test salvate insieme ai logits di una network.
def load_labels(dataset, regime, seed, cifar_dir=CIFAR_DIR):
    return np.load(os.path.join(run_dir(dataset, regime, seed, cifar_dir), "preds", "test_labels.npy"))


# Restituisce i costi cumulativi in MAC degli exit 1..9 normalizzati rispetto alla ResNet-20 plain.
def fractions_of(dataset):
    return cost_fractions(RESNET20_EXIT_MACS[dataset], RESNET20_FULL_MACS[dataset])


# Genera n_trials split deterministici (adapt, cal, eval) condivisi da tutte le network (seed fisso).
def make_splits(n_trials, n=N_TEST, n_adapt=N_ADAPT, n_cal=N_CAL, seed=0):
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(n_trials):
        # Nuova permutazione per ogni trial: le prime n_adapt posizioni sono adaptation, le n_cal successive
        # calibration e il resto (3.000) evaluation.
        order = rng.permutation(n)
        splits.append((order[:n_adapt], order[n_adapt:n_adapt + n_cal], order[n_adapt + n_cal:]))
    return splits


# Calcola in modo vettorizzato gli exit 1-based con shape (K, N) scelti su tutte le K=201 threshold di LAMBDAS.
def exits_all_lambdas(confidences):
    # Il massimo cumulativo sugli exit 1..8 resta <= soglia finché l'input non esce; contarli + 1 dà il primo exit > soglia.
    running_max = np.maximum.accumulate(confidences[:, :-1], axis=1)
    return (running_max[None, :, :] <= LAMBDAS[:, None, None]).sum(axis=2) + 1


# Restituisce le matrici (K, N) di consistency loss binaria e exit 1-based su tutta la griglia LAMBDAS.
def consistency_losses(logits, confidences):
    # La consistency loss confronta ogni exit solo con exit 9, quindi bastano label fittizie tutte a zero.
    return losses_and_exits(logits, np.zeros(len(logits), dtype=int), LAMBDAS, "prediction-consistency",
                            conf=confidences)


# Calcola in modo vettorizzato il log-capital di scommessa WSR a livello mu per ogni riga (threshold) di losses.
# Equivale a _Kn(mu) in fys.ucb_wsr per loss in [0, 1]: un valore > 0 a mu = eps certifica risk < eps.
def wsr_log_capital(losses, mu, delta):
    x = np.asarray(losses, dtype=np.float64)
    n = x.shape[1]
    t = np.arange(1, n + 1)
    # Stesse formule di fys.ucb_wsr, ma con cumsum lungo axis=1: ogni riga di x, con shape (K, n), è una threshold.
    # muhat e sigma2 sono media e varianza progressive, con i termini iniziali 0.5 e 0.25 dell'originale.
    muhat = (np.cumsum(x, axis=1) + 0.5) / (1 + t)
    sigma2 = (np.cumsum((x - muhat) ** 2, axis=1) + 0.25) / (1 + t)
    # Sposta sigma2 di un passo avanti così la puntata nu_t usa solo gli esempi passati (proprietà di supermartingala).
    sigma2 = np.concatenate([np.full((len(x), 1), 0.25), sigma2[:, :-1]], axis=1)
    # nu è la puntata a ogni passo, limitata a 1 perché le loss sono in [0, 1] (B = 1 in fys.ucb_wsr).
    nu = np.minimum(np.sqrt(2 * np.log(1 / delta) / n / sigma2), 1.0)
    # Massimo del log-capital lungo gli n esempi, da (K, n) a (K,); sommare log(delta) rende il valore > 0
    # esattamente quando il capitale supera 1/delta.
    return np.max(np.cumsum(np.log(1 - nu * (x - mu)), axis=1), axis=1) + np.log(delta)



# Restituisce l'indice della threshold più bassa in LAMBDAS certificata da WSR-UCB con fixed-sequence testing.
# Si ferma subito prima della prima threshold della griglia che non supera il test a livello (eps, delta).
def ucb_index_fast(cal_losses, eps, delta):
    # Controllare direttamente log_capital > 0 equivale a trovare la radice UCB < eps perché _Kn è monotona.
    fail = np.flatnonzero(~(wsr_log_capital(cal_losses, eps, delta) > 0))
    # Se nessuna threshold fallisce, è certificata tutta la griglia e si prende l'ultima (la più bassa).
    if len(fail) == 0:
        return len(cal_losses) - 1
    # Altrimenti la threshold subito prima del primo fallimento; se fallisce già la prima resta l'indice 0 (lambda = 1.0).
    return max(0, int(fail[0]) - 1)


# Misura threshold lambda, consistency risk, MAC savings e exit shares pi_1..pi_9 sulle righe indicate.
def measure(losses, exits, threshold_index, rows, fractions):
    risk = float(losses[threshold_index, rows].mean())
    savings = float(savings_from_exits(exits[threshold_index, rows], fractions))
    shares = exit_distribution(exits[threshold_index, rows], len(fractions))
    return {"lambda": float(LAMBDAS[threshold_index]), "risk": risk, "savings": savings,
            **{f"pi_{exit_index + 1}": float(share) for exit_index, share in enumerate(shares)}}
