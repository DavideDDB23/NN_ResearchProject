"""Parametri comuni, MAC per exit e calibration della threshold."""

import os
from functools import cache

import numpy as np

from eesavings.data import NUM_CLASSES
from eesavings.fys import conf_measures, first_exit, ucb_lam
from eesavings.models import MultiExitResNet20, exit_costs

# Due dataset, quattro regimi di training e tre seed danno 24 reti.
CIFAR_DIR = "outputs/cifar"
DATASETS = ["cifar10", "cifar100"]
REGIMES = ["joint", "disjoint", "mixed", "joint_sd"]
SEEDS = [0, 1, 2]

# EPS è il massimo consistency risk tollerato. Con dati di calibration indipendenti
# e della stessa distribuzione, DELTA limita la probabilità di certificare una threshold con risk > EPS.
EPS, DELTA = 0.05, 0.1
# Le 201 threshold scendono da 1 a 0 e sono più fitte vicino a 1.
LAMBDAS = np.concatenate([[1.0], 1 - np.logspace(-4, 0, 200)])


def run_dir(dataset, regime, seed):
    """Cartella che contiene i pesi e le predizioni di una rete."""
    return os.path.join(CIFAR_DIR, dataset, regime, f"seed{seed}")


def all_runs():
    """Elenca le combinazioni usate in tutti gli esperimenti."""
    return [(dataset, regime, seed) for dataset in DATASETS for regime in REGIMES for seed in SEEDS]


def load_logits(dataset, regime, seed, corruption=None, severity=None):
    """Carica i logits float32 del test clean o di una coppia (corruption, severity), di shape (10000, 9, C)."""
    preds_dir = os.path.join(run_dir(dataset, regime, seed), "preds")
    if corruption is None:
        return np.load(os.path.join(preds_dir, "test_logits.npy"))
    # Le severity 1–5 corrispondono agli indici 0–4. mmap legge solo le pagine richieste.
    path = os.path.join(preds_dir, "cifar_c", f"{corruption}_logits.npy")
    return np.load(path, mmap_mode="r")[severity - 1]


@cache
def macs_of(dataset):
    """Conta i MAC una volta per dataset. A parità di architettura e shape, i pesi non cambiano il conteggio."""
    costs, full_cost = exit_costs(MultiExitResNet20(NUM_CLASSES[dataset]))
    return np.asarray(costs, dtype=float), full_cost


def fractions_of(dataset):
    """Esprime il costo di ogni exit come frazione del costo della ResNet-20 plain."""
    costs, full_cost = macs_of(dataset)
    return costs / full_cost


def consistency_losses(logits, confidences=None):
    """Dai logits (N, 9, C) e dagli eventuali score (N, 8) ricava loss ed exit 1-based di shape (K, N)."""
    # Se il metodo non fornisce score cost-aware, usiamo la max softmax degli exit 1–8.
    if confidences is None:
        confidences = conf_measures(logits[:, :8])
    exits = np.stack([first_exit(confidences, threshold) for threshold in LAMBDAS])
    predictions = logits.argmax(axis=2)
    # Dalle predizioni (N, 9) si seleziona la classe di ciascun exit scelto (K, N).
    # La loss è 1 quando la classe è diversa da quella dell'exit 9.
    chosen = predictions[np.arange(len(logits)), exits]
    # first_exit usa gli indici 0–8. Per measure numeriamo gli exit da 1 a 9.
    return (chosen != predictions[:, -1]).astype(np.float32), exits + 1


def ucb_index(cal_losses):
    """Cerca la threshold più bassa certificata con UCB-WSR sui soli dati di calibration."""
    # In float32 un argomento del logaritmo può arrotondarsi a 0. Nel bound il valore limite è −inf.
    with np.errstate(divide="ignore"):
        return ucb_lam(cal_losses, EPS, DELTA)
