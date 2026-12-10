"""Spiega perché i savings calano sotto shift (Figura 2) e come il certificate distorce i confronti (Figura 3).

Usa le label solo a posteriori. Per ogni network, domain e split di `run_offline.py` scompone il consistency risk alla
threshold clean (`clean_threshold`) e a quella ricalibrata sul domain (`recalibrated_threshold`) in disagreement
dannosi `E1` (exit usato sbagliato, exit 9 giusto), `E2` (il contrario) ed `E3` (entrambi sbagliati, classi diverse).
Su CIFAR-100 a severity 3 calcola anche la frontiera accuracy-savings di ogni network. Scrive
`results/decomposition.csv.gz` e `results/frontier.csv`.
"""

import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eesavings.analysis import (all_runs, consistency_losses, fractions_of, load_labels, load_logits, make_splits,
                                measure, ucb_index)
from eesavings.data import CORRUPTIONS, SEVERITIES

# Caso della Figura 3 e level di MAC savings a cui si legge l'accuracy della frontiera.
FRONTIER_DATASET, FRONTIER_SEVERITY = "cifar100", 3
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5]


# Threshold, risk e savings (analysis.measure) più la decomposizione sulle righe di evaluation alla threshold
# LAMBDAS[threshold_index]: E1, E2, E3, accuracy di exit 9 (acc9) e del sistema (acc). Vale acc = acc9 - E1 + E2.
def decompose(losses, exits, right_used, right_exit9, threshold_index, rows, fractions):
    disagree = losses[threshold_index, rows].astype(bool)
    used, exit9 = right_used[threshold_index, rows], right_exit9[rows]
    return {**measure(losses, exits, threshold_index, rows, fractions),
            "E1": float((disagree & exit9).mean()), "E2": float((disagree & used).mean()),
            "E3": float((disagree & ~exit9 & ~used).mean()), "acc9": float(exit9.mean()), "acc": float(used.mean())}


# Accuracy del sistema ai savings di LEVELS su tutte le 10.000 immagini, interpolando lungo le threshold di LAMBDAS.
def frontier(exits, right_used, fractions):
    accuracy = right_used.mean(axis=1)
    savings = 1.0 - fractions[exits - 1].mean(axis=1)
    # np.interp vuole le ascisse crescenti: le threshold vengono ordinate per savings; NaN fuori dal range raggiunto.
    order = np.argsort(savings)
    return {f"acc@{level}": float(np.interp(level, savings[order], accuracy[order], left=np.nan, right=np.nan))
            for level in LEVELS}


# Decomposizione di una network: sul clean alla threshold clean, su ogni corruption e severity alla threshold clean
# (clean_threshold) e a quella ricalibrata (recalibrated_threshold) di ogni split; più la frontiera nel caso della
# Figura 3.
def run_network(run):
    dataset, regime, seed = run
    labels = load_labels(*run)
    fractions = fractions_of(dataset)
    splits = make_splits(5)
    decomposition, frontiers = [], []
    # Il clean viene per primo: le sue threshold servono a clean_threshold su tutti i domain shifted.
    domains = [("none", 0)] + [(corruption, severity) for corruption in CORRUPTIONS for severity in SEVERITIES]
    for corruption, severity in domains:
        logits = load_logits(*run) if severity == 0 else load_logits(*run, corruption, severity)
        predictions = logits.argmax(axis=2)
        # losses (K, N) vale 1 dove l'exit scelto non concorda con exit 9; exits (K, N) sono 1-based.
        losses, exits = consistency_losses(logits)
        # right_used (K, N): l'exit usato a ogni threshold dà la classe giusta; right_exit9 (N,): exit 9 è giusto.
        right_used = predictions[np.arange(len(labels)), exits - 1] == labels
        right_exit9 = predictions[:, -1] == labels
        if severity == 0:
            clean_index = [ucb_index(losses[:, cal_rows]) for _, cal_rows, _ in splits]
        domain = {"dataset": dataset, "regime": regime, "seed": seed, "corruption": corruption, "severity": severity}
        for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
            if severity == 0:
                policies = {"clean": clean_index[split_index]}
            else:
                policies = {"clean_threshold": clean_index[split_index],
                            "recalibrated_threshold": ucb_index(losses[:, cal_rows])}
            for method, threshold_index in policies.items():
                row = decompose(losses, exits, right_used, right_exit9, threshold_index, eval_rows, fractions)
                decomposition.append({**domain, "split": split_index, "method": method, **row})
        if dataset == FRONTIER_DATASET and severity == FRONTIER_SEVERITY:
            frontiers.append({**domain, **frontier(exits, right_used, fractions)})
    print(f"done {dataset}/{regime}/seed{seed}", flush=True)
    return decomposition, frontiers


# Calcola decomposizione e frontiere delle 24 network in parallelo su --workers processi e salva le due tabelle.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with Pool(args.workers) as pool:
        results = pool.map(run_network, all_runs(), chunksize=1)
    pd.DataFrame([row for rows, _ in results for row in rows]).to_csv("results/decomposition.csv.gz", index=False)
    pd.DataFrame([row for _, rows in results for row in rows]).to_csv("results/frontier.csv", index=False)


if __name__ == "__main__":
    main()
