"""Valuta offline su CIFAR-C il trasferimento della threshold clean, la recalibration e l'adaptation delle head.

Divide le 10.000 immagini di test in split casuali da 4.000 righe di adaptation, 3.000 di calibration e 3.000 di
evaluation: 5 split per i metodi basati solo sulla threshold (`clean`, `clean_threshold`, `recalibrated_threshold`),
i primi 3 anche per l'adaptation offline delle head (`head_adaptation`). Ogni riga scompone anche il consistency risk
con le label, usate solo a posteriori (Figura 2); le righe di `head_adaptation` registrano il costo dell'adaptation,
che serve al payback. Salva un CSV per network in `outputs/offline/runs` e li unisce in `results/offline.csv.gz`.
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from eesavings.adaptation import N_FIT, adapt_heads, head_weights
from eesavings.analysis import (LAMBDAS, all_runs, consistency_losses, fractions_of, load_logits, macs_of, run_dir,
                                ucb_index)
from eesavings.data import CORRUPTIONS, N_TEST, NUM_CLASSES, SEVERITIES, load_cifar_c
from eesavings.models import FEATURE_DIMS, MultiExitResNet20, default_device, predict
from eesavings.train import load_model

OUT_DIR = "outputs/offline"
# Righe di adaptation e di calibration di ogni split; le restanti 3.000 sono di evaluation.
N_ADAPT, N_CAL = 4000, 3000
# Split per i metodi di threshold e, tra questi, i primi su cui si esegue anche head_adaptation.
N_SPLITS, N_ADAPT_SPLITS = 5, 3
# Colonne della tabella unita: network, metodo, domain, split, threshold scelta, consistency risk, savings,
# scomposizione del risk e, solo per head_adaptation, costo dell'adaptation in forward della ResNet-20 plain.
COLUMNS = ["dataset", "regime", "seed", "method", "corruption", "severity", "split", "lambda", "risk", "savings",
           "E1", "E2", "E3", "acc9", "acc", "adaptation_forwards"]


# Percorso del CSV di una network, per esempio "outputs/offline/runs/cifar10_joint_seed0.csv".
def run_file(dataset, regime, seed):
    return os.path.join(OUT_DIR, "runs", f"{dataset}_{regime}_seed{seed}.csv")


# Genera n_trials split deterministici (adapt, cal, eval) condivisi da tutte le network (seed fisso).
def make_splits(n_trials, seed=0):
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(n_trials):
        # Nuova permutazione per ogni trial: le prime N_ADAPT posizioni sono adaptation, le N_CAL successive
        # calibration e il resto evaluation.
        order = rng.permutation(N_TEST)
        splits.append((order[:N_ADAPT], order[N_ADAPT:N_ADAPT + N_CAL], order[N_ADAPT + N_CAL:]))
    return splits


# Risultati alla threshold LAMBDAS[index] sulle righe di evaluation: threshold, consistency risk e MAC savings, più la
# scomposizione del risk con le label. correct (N, 9) dice se ogni exit predice la classe giusta. E1: exit usato
# sbagliato ed exit 9 giusto (disagreement dannoso); E2: il contrario; E3: entrambi sbagliati, su classi diverse.
# acc9 e acc sono le accuracy di exit 9 e del sistema, con acc = acc9 - E1 + E2.
def measure(losses, exits, correct, index, rows, fractions):
    used = exits[index, rows]
    disagree = losses[index, rows].astype(bool)
    right_used, right_exit9 = correct[rows, used - 1], correct[rows, -1]
    # Il risk si media in float64: in float32 un risk pari a EPS (es. 150 / 3000) risulterebbe appena sopra EPS.
    return {"lambda": float(LAMBDAS[index]), "risk": float(losses[index, rows].mean(dtype=np.float64)),
            "savings": float(1.0 - fractions[used - 1].mean()),
            "E1": float((disagree & right_exit9).mean()), "E2": float((disagree & right_used).mean()),
            "E3": float((disagree & ~right_exit9 & ~right_used).mean()),
            "acc9": float(right_exit9.mean()), "acc": float(right_used.mean())}


# Calcola le feature pooled delle head per le 5 severity di una corruption, quando non sono salvate su disco
# (seed 1 e 2). Restituisce un array float16 (5, 10000, 4352).
def corruption_features(model, dataset, corruption, device):
    images, _ = load_cifar_c(dataset, corruption)
    features = np.zeros((len(images), N_TEST, sum(FEATURE_DIMS)), dtype=np.float16)
    for severity_index in range(len(images)):
        # predict restituisce (logits, feature): qui servono solo le feature.
        features[severity_index] = predict(
            model, images[severity_index], dataset, device, return_features=True
        )[1].astype(np.float16)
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
    # Le label servono solo alla scomposizione del risk: la scelta della threshold non le usa.
    labels = np.load(os.path.join(preds_dir, "test_labels.npy"))
    # Weight e bias originali delle head 1..8: punto di partenza e anchor L2 dell'adaptation.
    weights, biases = head_weights(network_dir)
    # Il model viene caricato solo se servono feature non salvate su disco (seed 1 e 2).
    model, device = None, default_device()
    rows = []

    # Aggiunge una riga di risultati: network, metodo, domain, split e valori di measure.
    def record(method, corruption, severity, split_index, result):
        rows.append({"dataset": dataset, "regime": regime, "seed": seed, "method": method,
                     "corruption": corruption, "severity": severity, "split": split_index, **result})

    # Per ogni input e exit dice se la classe predetta è quella giusta: logits (N, 9, C) -> (N, 9).
    def correct_of(logits):
        return logits.argmax(axis=2) == labels[:, None]

    # La threshold clean si calibra una volta per split e si riusa su tutti i domain shiftati (clean_threshold).
    # losses ed exits hanno shape (K, N): una riga per threshold di LAMBDAS.
    logits = load_logits(dataset, regime, seed)
    losses, exits = consistency_losses(logits)
    correct = correct_of(logits)
    clean_threshold_index = {}
    for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
        clean_threshold_index[split_index] = ucb_index(losses[:, cal_rows])
        record("clean", "none", 0, split_index,
               measure(losses, exits, correct, clean_threshold_index[split_index], eval_rows, fractions))

    for corruption in CORRUPTIONS:
        # Feature salvate su disco, lette con mmap_mode="r" solo nella severity che serve, oppure ricalcolate.
        features_path = os.path.join(preds_dir, "cifar_c", f"{corruption}_features.npy")
        if os.path.exists(features_path):
            all_features = np.load(features_path, mmap_mode="r")
        else:
            if model is None:
                model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), os.path.join(network_dir, "model.pt"))
                model = model.to(device).eval()
            all_features = corruption_features(model, dataset, corruption, device)

        for severity in SEVERITIES:
            # Severity 1..5 -> indice 0..4 nell'array delle feature: logits (10000, 9, C) e feature (10000, 4352).
            logits = load_logits(dataset, regime, seed, corruption, severity)
            features = np.asarray(all_features[severity - 1])
            losses, exits = consistency_losses(logits)
            correct = correct_of(logits)
            # Confronto tra la threshold clean fissa (clean_threshold) e la threshold ricalibrata sulle cal_rows
            # shiftate (recalibrated_threshold).
            recalibrated_index = {}
            for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
                recalibrated_index[split_index] = ucb_index(losses[:, cal_rows])
                record("clean_threshold", corruption, severity, split_index,
                       measure(losses, exits, correct, clean_threshold_index[split_index], eval_rows, fractions))
                record("recalibrated_threshold", corruption, severity, split_index,
                       measure(losses, exits, correct, recalibrated_index[split_index], eval_rows, fractions))
            # head_adaptation: fit degli exit 1..8 sulle adapt_rows e recalibration della threshold sulle cal_rows
            # disgiunte.
            for split_index, (adapt_rows, cal_rows, eval_rows) in enumerate(splits[:N_ADAPT_SPLITS]):
                adapted_logits, fit_macs = adapt_heads(features, logits, adapt_rows[:N_FIT], adapt_rows[N_FIT:],
                                                       weights, biases)
                adapted_losses, adapted_exits = consistency_losses(adapted_logits)
                result = measure(adapted_losses, adapted_exits, correct_of(adapted_logits),
                                 ucb_index(adapted_losses[:, cal_rows]), eval_rows, fractions)
                # Costo dell'adaptation in forward della ResNet-20 plain: il fit più i MAC in più per portare le
                # adapt_rows fino a exit 9 (il teacher), invece di farle uscire alla threshold di
                # recalibrated_threshold.
                to_exit9 = fractions[-1] - fractions[exits[recalibrated_index[split_index], adapt_rows] - 1]
                result["adaptation_forwards"] = fit_macs / macs_of(dataset)[1] + float(to_exit9.sum())
                record("head_adaptation", corruption, severity, split_index, result)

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
    with Pool(args.workers) as pool:
        pool.map(analyse_run, todo, chunksize=1)

    results = pd.concat([pd.read_csv(run_file(*run)) for run in all_runs()], ignore_index=True)
    results[COLUMNS].to_csv("results/offline.csv.gz", index=False)


if __name__ == "__main__":
    main()
