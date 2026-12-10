"""Stima il costo di calcolo offline di `head_adaptation` a severity 3 e dopo quanti input si ripaga.

Misura i MAC delle chiamate della closure di L-BFGS su tre domain delle quattro network con seed 0 (una per regime)
e li confronta con il guadagno medio di savings `head_adaptation - recalibrated_threshold` sulle stesse network,
negli split 0..2. Legge `results/offline.csv.gz` e scrive `results/payback.csv`.
"""

import os

import numpy as np
import pandas as pd
import torch

from eesavings.adaptation import N_FIT, adapt_heads, head_weights
from eesavings.analysis import N_ADAPT, REGIMES, load_logits, macs_of, make_splits, run_dir
from eesavings.models import FEATURE_DIMS

# Tre domain a severity 3 su cui misurare il costo del fit.
DOMAINS = [("frost", 3), ("gaussian_noise", 3), ("jpeg_compression", 3)]


# Conta le chiamate della closure di L-BFGS dell'adaptation delle head (8 head x tutti i valori di L2_GRID, come in
# run_offline.py nello split 0) e le converte in forward equivalenti della ResNet-20 plain.
def fit_forwards(dataset, regime, corruption, severity):
    network_dir = run_dir(dataset, regime, 0)
    # Le 4.000 righe di adaptation dello split 0 di run_offline.py: make_splits(1)[0] è (adapt, cal, eval).
    adapt_rows = make_splits(1)[0][0]
    logits = load_logits(dataset, regime, 0, corruption, severity)
    features_path = os.path.join(network_dir, "preds", "cifar_c", f"{corruption}_features.npy")
    # Feature della sola severity richiesta, (10000, 4352).
    features = np.asarray(np.load(features_path, mmap_mode="r")[severity - 1])
    weights, biases = head_weights(network_dir)
    _, evaluations = adapt_heads(features, logits, adapt_rows[:N_FIT], adapt_rows[N_FIT:], weights, biases)
    # Conta i MAC del layer lineare in forward e del gradient dei weight in backward (factor 2) sulle righe di fit;
    # esclude i controlli di l2 sul holdout e le operazioni di softmax e KL.
    macs = sum(count * 2 * N_FIT * dim * logits.shape[2] for count, dim in zip(evaluations, FEATURE_DIMS))
    return macs / macs_of(dataset)[1]


# Per ogni dataset calcola il costo medio del fit sui tre domain delle quattro network con seed 0 e dopo quanti input
# il guadagno di savings di head_adaptation su recalibrated_threshold ripaga il costo totale dell'adaptation.
# Salva payback.csv.
def main():
    torch.set_num_threads(1)
    results = pd.read_csv("results/offline.csv.gz")
    # recalibrated_threshold e head_adaptation si confrontano sugli split comuni del seed 0 (0..2) a severity 3.
    seed0_sev3 = results[(results.seed == 0) & results.split.isin([0, 1, 2]) & (results.severity == 3)]
    rows = []
    for dataset in ["cifar10", "cifar100"]:
        fit_cost = float(np.mean([fit_forwards(dataset, regime, corruption, severity)
                                  for regime in REGIMES for corruption, severity in DOMAINS]))
        # Guadagno di savings per input di head_adaptation rispetto a recalibrated_threshold, in frazioni di una
        # forward completa.
        subset = seed0_sev3[seed0_sev3.dataset == dataset]
        savings_recalibrated = float(subset[subset.method == "recalibrated_threshold"].savings.mean())
        savings_adapted = float(subset[subset.method == "head_adaptation"].savings.mean())
        gain = savings_adapted - savings_recalibrated
        # Le 4.000 righe di adaptation servono fino a exit 9; si contano solo i MAC in più rispetto a quelli che
        # recalibrated_threshold spenderebbe comunque su quelle righe.
        costs, full_cost = macs_of(dataset)
        adapt_forwards = N_ADAPT * (costs[-1] / full_cost - (1.0 - savings_recalibrated))
        # Payback: numero di input dopo cui il guadagno per input copre il costo totale (fit + adaptation).
        row = {"dataset": dataset, "severity": 3, "recalibrated_threshold": savings_recalibrated,
               "head_adaptation": savings_adapted, "gain": gain, "fit_forwards": fit_cost,
               "adapt_forwards": adapt_forwards, "payback_inputs": (adapt_forwards + fit_cost) / gain}
        rows.append(row)
    pd.DataFrame(rows).to_csv("results/payback.csv", index=False)


if __name__ == "__main__":
    main()
