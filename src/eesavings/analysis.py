"""Fornisce split offline, caricamento dei logits salvati, costi in MAC e scelta della threshold con UCB-WSR.

Gli esperimenti offline dividono le 10.000 immagini di test in 4.000 adaptation, 3.000
calibration e 3.000 evaluation; gli stream online usano invece `online.disjoint_pools`.
"""

import functools
import os

import numpy as np

from eesavings.data import N_TEST, NUM_CLASSES
from eesavings.fys import compute_exits, conf_measures, ucb_lam
from eesavings.models import MultiExitResNet20, exit_costs

# Cartella con checkpoint e logits esportati delle network CIFAR.
CIFAR_DIR = "outputs/cifar"
# 2 dataset x 4 training regime x 3 seed = 24 network.
DATASETS = ["cifar10", "cifar100"]
REGIMES = ["joint", "disjoint", "mixed", "joint_sd"]
SEEDS = [0, 1, 2]

# Risk target della consistency (EPS) e level del bound WSR (DELTA), uguali in tutto il progetto.
EPS, DELTA = 0.05, 0.1
# Grid decrescente di 201 threshold da 1.0 (nessun early exit) a 0.0, più fitta vicino a 1.0.
LAMBDAS = np.concatenate([[1.0], 1 - np.logspace(-4, 0, 200)])
# Dimensioni degli split offline sulle 10.000 immagini di test (le restanti 3.000 sono di evaluation).
N_ADAPT = 4000
N_CAL = 3000


# Restituisce il path della cartella di una specifica network (dataset, regime, seed).
def run_dir(dataset, regime, seed):
    return os.path.join(CIFAR_DIR, dataset, regime, f"seed{seed}")


# Restituisce la lista dei 24 trained run, uno per combinazione (dataset, regime, seed).
def all_runs():
    return [(dataset, regime, seed) for dataset in DATASETS for regime in REGIMES for seed in SEEDS]


# Carica i logits float32 con shape (10000, 9, C) del test clean oppure di una coppia (corruption, severity).
def load_logits(dataset, regime, seed, corruption=None, severity=None):
    preds_dir = os.path.join(run_dir(dataset, regime, seed), "preds")
    if corruption is None:
        return np.load(os.path.join(preds_dir, "test_logits.npy"))
    # mmap_mode="r" legge dal disco solo la slice della severity richiesta senza caricare tutte e 5 le severity.
    all_severities = np.load(os.path.join(preds_dir, "cifar_c", f"{corruption}_logits.npy"), mmap_mode="r")
    return np.asarray(all_severities[severity - 1])


# Carica le 10.000 label di test salvate insieme ai logits di una network.
def load_labels(dataset, regime, seed):
    return np.load(os.path.join(run_dir(dataset, regime, seed), "preds", "test_labels.npy"))


# MAC cumulativi per uscire a ogni exit 1..9 e MAC della ResNet-20 plain senza head intermedie, contati con
# models.exit_costs su una network nuova (i MAC non dipendono dai weight). Il conto si fa una volta per dataset.
@functools.lru_cache(maxsize=None)
def macs_of(dataset):
    costs, full_cost = exit_costs(MultiExitResNet20(NUM_CLASSES[dataset]))
    return np.asarray(costs, dtype=float), full_cost


# Costo di ogni exit 1..9 come frazione della ResNet-20 plain: savings = 1 - costo medio.
def fractions_of(dataset):
    costs, full_cost = macs_of(dataset)
    return costs / full_cost


# Genera n_trials split deterministici (adapt, cal, eval) condivisi da tutte le network (seed fisso).
def make_splits(n_trials, seed=0):
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(n_trials):
        # Nuova permutazione per ogni trial: le prime N_ADAPT posizioni sono adaptation, le N_CAL successive
        # calibration e il resto (3.000) evaluation.
        order = rng.permutation(N_TEST)
        splits.append((order[:N_ADAPT], order[N_ADAPT:N_ADAPT + N_CAL], order[N_ADAPT + N_CAL:]))
    return splits


# Restituisce le matrici (K, N) di consistency loss binaria e exit 1-based su tutta la grid LAMBDAS.
# Senza confidences usa la max softmax di ogni exit (fys.conf_measures); controller_cost_aware passa i propri score.
# È il calcolo di img_cls_main di Fast yet Safe con risk_type "prediction-consistency", che però legge i logits
# da file e non accetta altri score.
def consistency_losses(logits, confidences=None):
    if confidences is None:
        confidences = conf_measures(logits)
    # Exit scelto da fys.compute_exits per ogni threshold: (K, N), 1-based.
    exits = np.stack([compute_exits(confidences, threshold) for threshold in LAMBDAS])
    # Classe predetta all'exit scelto, (K, N): la loss vale 1 dove differisce da quella di exit 9.
    predictions = logits.argmax(axis=2)
    chosen = predictions[np.arange(len(logits)), exits - 1]
    return (chosen != predictions[:, -1]).astype(np.float32), exits


# Restituisce l'indice in LAMBDAS della threshold più bassa certificata con fys.ucb_lam, la procedura di Fast yet Safe:
# UCB-WSR su ogni threshold, poi fixed-sequence testing. Le threshold si testano da 1.0 (la più sicura) verso il basso
# e ci si ferma al primo fallimento, così si possono testare tutte le 201 threshold senza dividere delta.
def ucb_index(cal_losses):
    # Con loss float32 ucb_wsr arriva a log(0) = -inf in un estremo dell'intervallo: il bound resta corretto,
    # quindi l'avviso di numpy si ignora.
    with np.errstate(divide="ignore"):
        return ucb_lam(cal_losses, EPS, DELTA)


# Threshold scelta, consistency risk e MAC savings alla threshold LAMBDAS[threshold_index], sulle righe indicate.
# Il risk si media in float64: in float32 un risk pari a EPS (es. 150 / 3000) risulterebbe appena sopra EPS.
def measure(losses, exits, threshold_index, rows, fractions):
    return {"lambda": float(LAMBDAS[threshold_index]),
            "risk": float(losses[threshold_index, rows].mean(dtype=np.float64)),
            "savings": float(1.0 - fractions[exits[threshold_index, rows] - 1].mean())}
