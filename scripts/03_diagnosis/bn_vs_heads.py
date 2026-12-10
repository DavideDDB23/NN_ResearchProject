"""Confronta offline l'adaptation delle BatchNorm e quella delle head per la Figura 4.

Valuta tre configurazioni sulle network `joint` e `joint_sd` con seed 0, nello split 0, alle severity 3 e 5:
`recalibrated_threshold` (logits originali, solo la threshold ricalibrata), `bn_adaptation` (statistics delle
BatchNorm ricalcolate sulle 4.000 immagini di adaptation) e `head_adaptation` (head adattate come in
`run_offline.py`). Tiene in `outputs/diagnosis/bn_cache` i logits di `bn_adaptation`, scrive le metriche al punto
certificato in `results/bn_heads.csv.gz` e le curve accuracy-costo medie in `results/bn_curves.csv.gz`.
"""

import argparse
import copy
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from eesavings.adaptation import N_FIT, adapt_heads, head_weights
from eesavings.analysis import N_CAL, consistency_losses, fractions_of, make_splits, measure, run_dir, ucb_index
from eesavings.data import CORRUPTIONS, NUM_CLASSES, load_cifar_c, to_tensor_batch
from eesavings.models import MultiExitResNet20, default_device, predict
from eesavings.train import load_model

CACHE_DIR = "outputs/diagnosis/bn_cache"
# Le quattro network valutate: joint e joint_sd con seed 0, per entrambi i dataset.
RUNS = [(dataset, regime, 0) for dataset in ["cifar10", "cifar100"] for regime in ["joint", "joint_sd"]]
SEVERITIES = [3, 5]
# Split 0 di make_splits: 4.000 righe di adaptation, 3.000 di calibration e 3.000 di evaluation.
ADAPT, CAL, EVAL = make_splits(5)[0]
# Righe su cui si misura ogni configurazione: prima le 3.000 di calibration, poi le 3.000 di evaluation
# (measure_config usa le prime N_CAL righe per la threshold e le altre per l'evaluation).
MEAS_ROWS = np.concatenate([CAL, EVAL])


# Percorso in cache dei logits (10000, 9, C) calcolati con le adapted BatchNorm.
def cache_path(dataset, regime, seed, corruption, severity):
    return os.path.join(CACHE_DIR, f"{dataset}_{regime}_seed{seed}_{corruption}_sev{severity}.npy")


# Restituisce una copia del model con le running statistics di tutte le BatchNorm ricalcolate sulle immagini
# (senza label), con una sola forward in training mode su un unico batch. I weight restano invariati.
def bn_statistics(model, images):
    adapted = copy.deepcopy(model).train()
    for layer in adapted.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            # Con momentum=None la running statistic è la media cumulativa dei batch visti: qui l'unico batch, quindi
            # mean e variance (con Bessel correction) esatte delle attivazioni sulle immagini di adaptation.
            layer.reset_running_stats()
            layer.momentum = None
    with torch.no_grad():
        adapted(images)
    return adapted.eval()


# Calibra UCB-WSR sulle prime N_CAL righe e valuta sulle restanti. Restituisce threshold, risk, savings e accuracy del
# sistema al punto certificato e la curva (costo, accuracy) su tutte le threshold, sulle righe di evaluation.
def measure_config(config_logits, labels, fractions):
    eval_rows = np.arange(N_CAL, len(config_logits))
    # losses ed exits (K, 6000); la threshold si sceglie sulle prime N_CAL righe (le righe CAL).
    losses, exits = consistency_losses(config_logits)
    threshold_index = ucb_index(losses[:, :N_CAL])
    # right_used (K, 6000): l'exit usato a ogni threshold dà la classe giusta.
    right_used = config_logits.argmax(axis=2)[np.arange(len(labels)), exits - 1] == labels
    scalars = {**measure(losses, exits, threshold_index, eval_rows, fractions),
               "acc": float(right_used[threshold_index, eval_rows].mean())}
    cost = fractions[exits[:, eval_rows] - 1].mean(axis=1)
    return scalars, (cost, right_used[:, eval_rows].mean(axis=1))


# Prima fase: per ogni network, corruption e severity adatta le BatchNorm sulle 4.000 righe ADAPT e salva in cache
# i logits (float32) su tutte le 10.000 immagini. Gira in un solo processo sul device disponibile.
def run_bn_cache():
    os.makedirs(CACHE_DIR, exist_ok=True)
    device = torch.device(default_device())
    for dataset, regime, seed in RUNS:
        model = None
        for corruption in CORRUPTIONS:
            needed = [severity for severity in SEVERITIES
                      if not os.path.exists(cache_path(dataset, regime, seed, corruption, severity))]
            if not needed:
                continue
            # Il model si carica solo se manca almeno un file in cache.
            if model is None:
                model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]),
                                   os.path.join(run_dir(dataset, regime, seed), "model.pt")).to(device).eval()
            images, _ = load_cifar_c(dataset, corruption)
            for severity in needed:
                # Immagini della severity, (10000, 32, 32, 3); le statistics si stimano solo sulle righe ADAPT.
                all_images = np.array(images[severity - 1])
                adapted = bn_statistics(model, to_tensor_batch(all_images[ADAPT], dataset).to(device))
                bn_logits = predict(adapted, all_images, dataset, device)[0].astype(np.float32)
                # Scrittura atomica: prima un file .tmp, poi la rinomina.
                path = cache_path(dataset, regime, seed, corruption, severity)
                with open(path + ".tmp", "wb") as f:
                    np.save(f, bn_logits)
                os.replace(path + ".tmp", path)
        if model is not None:
            print(f"bn_adaptation logits cached {dataset}/{regime}/seed{seed}", flush=True)


# Seconda fase: valuta le tre configurazioni della Figura 4 per una coppia (network, corruption) alle due severity.
# Restituisce le righe delle metriche e le curve con la loro chiave (dataset, severity, configurazione).
def run_case(job):
    (dataset, regime, seed), corruption = job
    torch.set_num_threads(1)
    fractions = fractions_of(dataset)
    network_dir = run_dir(dataset, regime, seed)
    # Weight e bias originali delle head 1..8, punto di partenza dell'adaptation.
    weights, biases = head_weights(network_dir)
    _, labels = load_cifar_c(dataset, corruption)
    preds_dir = os.path.join(network_dir, "preds", "cifar_c")
    all_logits = np.load(os.path.join(preds_dir, f"{corruption}_logits.npy"), mmap_mode="r")
    all_features = np.load(os.path.join(preds_dir, f"{corruption}_features.npy"), mmap_mode="r")
    # Come in run_offline.py: le prime N_FIT righe di adaptation per il fit delle head, le altre per scegliere L2.
    fit_rows, held_rows = ADAPT[:N_FIT], ADAPT[N_FIT:]

    rows, curves = [], []
    for severity in SEVERITIES:
        # Logits (10000, 9, C) e feature (10000, 4352) originali della severity.
        logits = np.asarray(all_logits[severity - 1])
        features = np.asarray(all_features[severity - 1])
        bn_logits = np.load(cache_path(dataset, regime, seed, corruption, severity))
        # head_adaptation: head adattate come in run_offline.py, con exit 9 originale.
        adapted_logits, _ = adapt_heads(features, logits, fit_rows, held_rows, weights, biases)
        configs = {"recalibrated_threshold": logits[MEAS_ROWS], "bn_adaptation": bn_logits[MEAS_ROWS],
                   "head_adaptation": adapted_logits[MEAS_ROWS]}
        for config, config_logits in configs.items():
            scalars, curve = measure_config(config_logits, labels[MEAS_ROWS], fractions)
            rows.append({"dataset": dataset, "regime": regime, "seed": seed, "corruption": corruption,
                         "severity": severity, "config": config, **scalars})
            curves.append(((dataset, severity, config), curve))
    print(f"done {dataset}/{regime}/seed{seed} {corruption}", flush=True)
    return rows, curves


# Esegue le due fasi: la cache BatchNorm in un solo processo (usa il device disponibile) e poi l'evaluation
# delle configurazioni in parallelo su --workers processi; infine salva metriche e curve medie.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run_bn_cache()
    jobs = [(run, corruption) for run in RUNS for corruption in CORRUPTIONS]
    with Pool(args.workers) as pool:
        results = pool.map(run_case, jobs, chunksize=1)
    pd.DataFrame([row for rows, _ in results for row in rows]).to_csv("results/bn_heads.csv.gz", index=False)

    # Curva media di ogni (dataset, severity, configurazione), punto per punto sui 30 casi (2 regimi x 15 corruption).
    grouped = {}
    for _, curves in results:
        for key, curve in curves:
            grouped.setdefault(key, []).append(curve)
    mean_curves = []
    for (dataset, severity, config), entries in grouped.items():
        # entries: coppie (costo, accuracy) con shape (K,); la media sui casi dà due array (K,).
        cost, accuracy = np.mean(entries, axis=0)
        mean_curves += [{"dataset": dataset, "severity": severity, "config": config, "cost": c, "acc": a}
                        for c, a in zip(cost, accuracy)]
    pd.DataFrame(mean_curves).to_csv("results/bn_curves.csv.gz", index=False)


if __name__ == "__main__":
    main()
