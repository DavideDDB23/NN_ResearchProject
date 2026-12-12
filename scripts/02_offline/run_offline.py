"""Confronta la threshold clean, la ricalibrazione e la head adaptation su CIFAR-C."""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from eesavings.adaptation import N_FIT, adapt_heads, cast_features, head_weights
from eesavings.analysis import LAMBDAS, all_runs, consistency_losses, load_logits, macs_of, run_dir, ucb_index
from eesavings.data import CORRUPTIONS, N_TEST, NUM_CLASSES, SEVERITIES, load_cifar_c
from eesavings.models import MultiExitResNet20, default_device, predict
from eesavings.train import load_model

OUT_DIR = "outputs/offline"
# Ogni split riserva 4.000 immagini all'adaptation, 3.000 alla calibration della threshold
# e 3.000 all'evaluation. Le tre parti sono disgiunte.
N_ADAPT, N_CAL = 4000, 3000
# I metodi basati sulla threshold usano cinque split. La head adaptation usa i primi tre.
N_SPLITS, N_ADAPT_SPLITS = 5, 3
COLUMNS = ["dataset", "regime", "seed", "method", "corruption", "severity", "split", "lambda", "risk", "savings",
           "E1", "E2", "E3", "acc9", "acc", "adaptation_forwards"]


def run_file(dataset, regime, seed):
    """Ogni rete scrive un CSV separato, così i processi possono lavorare in parallelo."""
    return os.path.join(OUT_DIR, "runs", f"{dataset}_{regime}_seed{seed}.csv")


def make_splits(n_trials, seed=0):
    """Genera gli stessi split casuali per tutte le reti e tutte le corruption."""
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(n_trials):
        order = rng.permutation(N_TEST)
        splits.append((order[:N_ADAPT], order[N_ADAPT:N_ADAPT + N_CAL], order[N_ADAPT + N_CAL:]))
    return splits


def measure(losses, exits, correct, index, rows, fractions):
    """Misura risk, savings e accuracy sulle sole immagini di evaluation."""
    # Gli exit sono numerati da 1 a 9. Gli indici delle colonne di correct (N, 9) partono da 0.
    used = exits[index, rows]
    disagree = losses[index, rows].astype(bool)
    right_used, right_exit9 = correct[rows, used - 1], correct[rows, -1]
    # Ogni disagreement rientra in un solo gruppo. In E1 sbaglia solo l'early exit, in E2 solo l'exit 9.
    # In E3 entrambi sbagliano e predicono classi diverse. Quindi risk = E1 + E2 + E3.
    # La media dei bool è accumulata in float64: evita di contare 150 disagreement su 3.000 come un risk superiore al 5%.
    return {"lambda": float(LAMBDAS[index]), "risk": float(disagree.mean()),
            "savings": float(1.0 - fractions[used - 1].mean()),
            "E1": float((disagree & right_exit9).mean()), "E2": float((disagree & right_used).mean()),
            "E3": float((disagree & ~right_exit9 & ~right_used).mean()),
            "acc9": float(right_exit9.mean()), "acc": float(right_used.mean())}


def corruption_features(model, dataset, corruption, device):
    """Ricalcola le feature degli otto exit intermedi per ogni severity, con shape finale (5, 10000, 4352)."""
    levels = []
    for images in load_cifar_c(dataset, corruption):
        _, features = predict(model, images, dataset, device, return_features=True)
        levels.append(cast_features(features))
    return np.stack(levels)


def analyse_run(run):
    """Calibra e valuta tutti i metodi offline per una rete."""
    dataset, regime, seed = run
    # Ogni processo si occupa di una rete e usa un solo thread per i calcoli PyTorch.
    torch.set_num_threads(1)
    network_dir = run_dir(dataset, regime, seed)
    preds_dir = os.path.join(network_dir, "preds")
    costs, full_cost = macs_of(dataset)
    fractions = costs / full_cost
    splits = make_splits(N_SPLITS)
    # CIFAR-C conserva l'ordine del test clean. Le label servono per l'analisi degli errori.
    labels = np.load(os.path.join(preds_dir, "test_labels.npy"))
    weights, biases = head_weights(network_dir)
    model, device = None, default_device()
    rows = []

    def record(method, corruption, severity, split_index, result):
        """Associa le misure alla rete, al metodo e allo split da cui provengono."""
        rows.append({"dataset": dataset, "regime": regime, "seed": seed, "method": method,
                     "corruption": corruption, "severity": severity, "split": split_index, **result})

    def correct_of(logits):
        """Confronta le predizioni con le label. Dai logits (N, 9, C) si ottiene una matrice booleana (N, 9)."""
        return logits.argmax(axis=2) == labels[:, None]

    # La threshold clean si calcola una volta per split e si riusa per tutte le corruption.
    logits = load_logits(dataset, regime, seed)
    # losses ed exits hanno shape (K, N), una riga per threshold e una colonna per input.
    losses, exits = consistency_losses(logits)
    correct = correct_of(logits)
    clean_threshold_index = []
    for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
        index = ucb_index(losses[:, cal_rows])
        clean_threshold_index.append(index)
        record("clean", "none", 0, split_index,
               measure(losses, exits, correct, index, eval_rows, fractions))

    for corruption in CORRUPTIONS:
        # Se mancano le feature dell'export, carichiamo il checkpoint una sola volta per tutte le corruption.
        features_path = os.path.join(preds_dir, "cifar_c", f"{corruption}_features.npy")
        if os.path.exists(features_path):
            all_features = np.load(features_path, mmap_mode="r")
        else:
            if model is None:
                model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), os.path.join(network_dir, "model.pt"))
                model = model.to(device)
            all_features = corruption_features(model, dataset, corruption, device)

        for severity in SEVERITIES:
            logits = load_logits(dataset, regime, seed, corruption, severity)
            # Le severity 1–5 hanno indici 0–4. A ogni livello si usano logits (10000, 9, C) e feature (10000, 4352).
            features = np.asarray(all_features[severity - 1])
            losses, exits = consistency_losses(logits)
            correct = correct_of(logits)
            # Le due threshold si confrontano sulle stesse immagini di evaluation.
            recalibrated_index = []
            for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
                index = ucb_index(losses[:, cal_rows])
                recalibrated_index.append(index)
                record("clean_threshold", corruption, severity, split_index,
                       measure(losses, exits, correct, clean_threshold_index[split_index], eval_rows, fractions))
                record("recalibrated_threshold", corruption, severity, split_index,
                       measure(losses, exits, correct, index, eval_rows, fractions))
            # Dopo il fit delle head si ricalibra la threshold su immagini escluse dal fit.
            for split_index, (adapt_rows, cal_rows, eval_rows) in enumerate(splits[:N_ADAPT_SPLITS]):
                adapted_logits, fit_macs = adapt_heads(features, logits, adapt_rows[:N_FIT], adapt_rows[N_FIT:],
                                                       weights, biases)
                adapted_losses, adapted_exits = consistency_losses(adapted_logits)
                result = measure(adapted_losses, adapted_exits, correct_of(adapted_logits),
                                 ucb_index(adapted_losses[:, cal_rows]), eval_rows, fractions)
                # Per ottenere i logits del teacher si arriva all'exit 9 su tutte le 4.000 immagini.
                # Si paga solo il costo aggiuntivo rispetto alla threshold ricalibrata.
                to_exit9 = fractions[-1] - fractions[exits[recalibrated_index[split_index], adapt_rows] - 1]
                result["adaptation_forwards"] = fit_macs / full_cost + float(to_exit9.sum())
                record("head_adaptation", corruption, severity, split_index, result)

    # Il CSV compare con il nome definitivo solo a scrittura completata.
    path = run_file(dataset, regime, seed)
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    print(f"done {dataset}/{regime}/seed{seed}", flush=True)


def main():
    """Elabora le reti mancanti e riunisce i 24 CSV nella tabella dei risultati offline."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.join(OUT_DIR, "runs"), exist_ok=True)
    pending = [run for run in all_runs() if args.force or not os.path.exists(run_file(*run))]
    if pending:
        with Pool(args.workers) as pool:
            # chunksize=1: una rete per chiamata, così un processo libero prende subito la rete successiva.
            pool.map(analyse_run, pending, chunksize=1)

    results = pd.concat([pd.read_csv(run_file(*run)) for run in all_runs()], ignore_index=True)
    os.makedirs("results", exist_ok=True)
    results[COLUMNS].to_csv("results/offline.csv.gz", index=False)


if __name__ == "__main__":
    main()
