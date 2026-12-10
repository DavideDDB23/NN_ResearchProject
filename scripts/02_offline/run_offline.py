"""Valuta offline su CIFAR-C il trasferimento della threshold clean, la recalibration e l'adaptation delle head.

Salva un CSV per network in `outputs/offline/runs` e li unisce in `results/offline.csv.gz`: 5 split per i metodi
basati solo sulla threshold (`clean`, `clean_threshold`, `recalibrated_threshold`) e 3 split per l'adaptation offline
delle head (`head_adaptation`).
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from eesavings.adaptation import N_FIT, adapt_heads, head_weights
from eesavings.analysis import all_runs, consistency_losses, fractions_of, make_splits, measure, run_dir, ucb_index
from eesavings.data import CORRUPTIONS, N_TEST, NUM_CLASSES, SEVERITIES, load_cifar_c
from eesavings.models import FEATURE_DIMS, MultiExitResNet20, default_device, predict
from eesavings.train import load_model

OUT_DIR = "outputs/offline"
# Split (adapt, cal, eval) per i metodi di threshold e, tra questi, i primi su cui si esegue anche head_adaptation.
N_SPLITS, N_ADAPT_SPLITS = 5, 3
# Colonne della tabella unita: network, metodo, domain, split, threshold scelta, consistency risk e savings.
COLUMNS = ["dataset", "regime", "seed", "method", "corruption", "severity", "split", "lambda", "risk", "savings"]


# Percorso del CSV di una network, per esempio "outputs/offline/runs/cifar10_joint_seed0.csv".
def run_file(dataset, regime, seed):
    return os.path.join(OUT_DIR, "runs", f"{dataset}_{regime}_seed{seed}.csv")


# Calcola le feature pooled delle head per le 5 severity di una corruption, quando non sono salvate su disco
# (seed 1 e 2). Restituisce un array float16 (5, 10000, 4352).
def corruption_features(model, dataset, corruption, device):
    images, _ = load_cifar_c(dataset, corruption)
    features = np.zeros((len(images), N_TEST, sum(FEATURE_DIMS)), dtype=np.float16)
    for severity_index in range(len(images)):
        # predict restituisce (logits, confidence, feature): qui serve solo il terzo elemento.
        features[severity_index] = predict(
            model, images[severity_index], dataset, device, return_features=True
        )[2].astype(np.float16)
    return features


# Esegue tutte le evaluation offline di una network e scrive il suo CSV in modo atomico.
# Metodi: clean (threshold calibrated sul clean), clean_threshold (stessa threshold sotto shift),
# recalibrated_threshold (threshold ricalibrata sul domain shiftato) e head_adaptation (head adattate e threshold
# ricalibrata).
def analyse_run(run):
    dataset, regime, seed = run
    # Un solo thread per processo, perché più network girano in parallelo su processi diversi.
    torch.set_num_threads(1)
    network_dir = run_dir(dataset, regime, seed)
    preds_dir = os.path.join(network_dir, "preds")
    fractions = fractions_of(dataset)
    # Split (adapt, cal, eval) da 4.000, 3.000 e 3.000 righe, uguali per tutte le network.
    splits = make_splits(N_SPLITS)
    # Weight e bias originali delle head 1..8: punto di partenza e anchor L2 dell'adaptation.
    weights, biases = head_weights(network_dir)
    # Il model viene caricato solo se servono feature non salvate su disco.
    model = None
    device = None
    rows = []

    # Aggiunge una riga di risultati: network, metodo, domain, split, consistency risk e savings.
    def record(method, corruption, severity, split_index, result):
        rows.append({"dataset": dataset, "regime": regime, "seed": seed, "method": method,
                     "corruption": corruption, "severity": severity, "split": split_index, **result})

    # La threshold clean si calibra una volta per split e si riusa su tutti i domain shiftati (clean_threshold).
    # losses ed exits hanno shape (K, N): una riga per threshold di LAMBDAS.
    losses, exits = consistency_losses(np.load(f"{preds_dir}/test_logits.npy"))
    clean_threshold_index = {}
    for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
        clean_threshold_index[split_index] = ucb_index(losses[:, cal_rows])
        record("clean", "none", 0, split_index,
               measure(losses, exits, clean_threshold_index[split_index], eval_rows, fractions))

    for corruption in CORRUPTIONS:
        # mmap_mode="r" legge dal disco solo la severity che serve, senza caricare tutto l'array.
        corruption_logits = np.load(f"{preds_dir}/cifar_c/{corruption}_logits.npy", mmap_mode="r")
        features_path = f"{preds_dir}/cifar_c/{corruption}_features.npy"
        if os.path.exists(features_path):
            all_features = np.load(features_path, mmap_mode="r")
        else:
            if model is None:
                device = default_device()
                model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), f"{network_dir}/model.pt").to(device).eval()
            all_features = corruption_features(model, dataset, corruption, device)

        for severity in SEVERITIES:
            # Severity 1..5 -> indice 0..4: logits (10000, 9, C) e feature (10000, 4352).
            logits = np.asarray(corruption_logits[severity - 1])
            features = np.asarray(all_features[severity - 1])
            losses, exits = consistency_losses(logits)
            # Confronto tra la threshold clean fissa (clean_threshold) e la threshold ricalibrata sulle cal_rows
            # shiftate (recalibrated_threshold).
            for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
                record("clean_threshold", corruption, severity, split_index,
                       measure(losses, exits, clean_threshold_index[split_index], eval_rows, fractions))
                record("recalibrated_threshold", corruption, severity, split_index,
                       measure(losses, exits, ucb_index(losses[:, cal_rows]), eval_rows, fractions))
            # head_adaptation: fit degli exit 1..8 sulle adapt_rows e recalibration della threshold sulle cal_rows
            # disgiunte.
            for split_index, (adapt_rows, cal_rows, eval_rows) in enumerate(splits[:N_ADAPT_SPLITS]):
                adapted_logits, _ = adapt_heads(features, logits, adapt_rows[:N_FIT], adapt_rows[N_FIT:],
                                                weights, biases)
                adapted_losses, adapted_exits = consistency_losses(adapted_logits)
                record("head_adaptation", corruption, severity, split_index,
                       measure(adapted_losses, adapted_exits, ucb_index(adapted_losses[:, cal_rows]), eval_rows,
                               fractions))

    # Scrive prima un file .tmp e poi lo rinomina: un run interrotto non lascia un CSV a metà.
    path = run_file(dataset, regime, seed)
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    print(f"done {dataset}/{regime}/seed{seed}", flush=True)


# Analizza le network che non hanno ancora un CSV (o tutte con --force), in parallelo su --workers processi,
# poi unisce i CSV di tutte le network in results/offline.csv.gz.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.join(OUT_DIR, "runs"), exist_ok=True)
    todo = [run for run in all_runs() if args.force or not os.path.exists(run_file(*run))]
    if todo:
        with Pool(args.workers) as pool:
            pool.map(analyse_run, todo, chunksize=1)

    results = pd.concat([pd.read_csv(run_file(*run)) for run in all_runs()], ignore_index=True)
    results[COLUMNS].to_csv("results/offline.csv.gz", index=False)


if __name__ == "__main__":
    main()
