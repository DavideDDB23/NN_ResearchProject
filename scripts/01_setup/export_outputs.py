"""Esporta i logits di validation clean, test clean e delle 15 corruption CIFAR-C per ogni trained network.

Le network con seed 0 salvano anche le feature pooled delle head, in float16, che servono all'adaptation delle head;
per i seed 1 e 2 vengono ricalcolate quando servono.
"""

import argparse
import json
import os

import numpy as np

from eesavings.analysis import all_runs, run_dir
from eesavings.data import CORRUPTIONS, N_TEST, NUM_CLASSES, SEVERITIES, cifar_arrays, load_cifar_c
from eesavings.fys import get_acc_per_exit, get_preds_per_exit
from eesavings.models import N_EXITS, MultiExitResNet20, default_device, predict
from eesavings.train import load_model


# Accuracy top-1 dei 9 exit con le funzioni di Fast yet Safe, arrotondata a 4 cifre.
def accuracy_per_exit(logits, labels):
    return np.round(get_acc_per_exit(get_preds_per_exit(logits), labels), 4).tolist()


# Esegue un checkpoint su validation, test e CIFAR-C e salva logits, label, accuracy e, se richiesto,
# le feature delle head.
def export_network(network_dir, dataset, device, save_features):
    model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), os.path.join(network_dir, "model.pt"))
    model = model.to(device).eval()
    out = os.path.join(network_dir, "preds")
    os.makedirs(os.path.join(out, "cifar_c"), exist_ok=True)
    metrics = {}

    # Validation e test clean: logits (N, 9, C) e label (N,).
    for split in ["val", "test"]:
        images, labels = cifar_arrays(dataset, split)
        logits, _ = predict(model, images, dataset, device)
        np.save(os.path.join(out, f"{split}_logits.npy"), logits)
        np.save(os.path.join(out, f"{split}_labels.npy"), labels)
        metrics[split] = accuracy_per_exit(logits, labels)

    metrics["cifar_c"] = {}
    for corruption in CORRUPTIONS:
        # images (5, 10000, 32, 32, 3) -> (50000, 32, 32, 3) per predict; i logits tornano a (5, 10000, 9, C).
        images, labels = load_cifar_c(dataset, corruption)
        result = predict(model, images.reshape(-1, 32, 32, 3), dataset, device, return_features=save_features)
        shape = (len(SEVERITIES), N_TEST)
        logits = result[0].reshape(*shape, N_EXITS, -1)
        np.save(os.path.join(out, "cifar_c", f"{corruption}_logits.npy"), logits)
        if save_features:
            # Feature in float16, (5, 10000, 4352): circa 6.5 GB su disco per ogni network con seed 0.
            np.save(os.path.join(out, "cifar_c", f"{corruption}_features.npy"),
                    result[2].astype(np.float16).reshape(*shape, -1))
        # Una lista di 9 accuracy per ogni severity; le label (10000,) sono le stesse per tutte le severity.
        metrics["cifar_c"][corruption] = [accuracy_per_exit(severity_logits, labels) for severity_logits in logits]
    # Le label CIFAR-C sono le stesse per tutte le corruption: basta salvarle una volta.
    np.save(os.path.join(out, "cifar_c", "labels.npy"), labels)

    # metrics.json si scrive per ultimo: se esiste, l'export della network è completo.
    with open(os.path.join(network_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print("saved in", out, flush=True)


# Esporta tutte le network con un checkpoint e senza metrics.json; le feature solo per il seed 0.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()

    for dataset, regime, seed in all_runs():
        network_dir = run_dir(dataset, regime, seed)
        if not os.path.exists(os.path.join(network_dir, "model.pt")):
            continue
        if os.path.exists(os.path.join(network_dir, "metrics.json")):
            continue
        export_network(network_dir, dataset, args.device, save_features=seed == 0)


if __name__ == "__main__":
    main()
