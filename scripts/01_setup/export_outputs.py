"""Esporta i logits di validation clean, test clean e delle 15 corruption CIFAR-C per ogni trained network.

I logits di validation servono alla regola cost-aware, le label di test alla scomposizione del risk. Le network con
seed 0 salvano anche le feature pooled delle head, in float16, che servono all'adaptation delle head; per i seed 1 e 2
vengono ricalcolate quando servono.
"""

import argparse
import os

import numpy as np

from eesavings.analysis import all_runs, run_dir
from eesavings.data import CORRUPTIONS, N_TEST, NUM_CLASSES, SEVERITIES, cifar_arrays, load_cifar_c
from eesavings.models import N_EXITS, MultiExitResNet20, default_device, predict
from eesavings.train import load_model


# Esegue un checkpoint su validation, test e CIFAR-C e salva i logits, le label di test e, se richiesto, le feature
# delle head.
def export_network(network_dir, dataset, device, save_features):
    model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), os.path.join(network_dir, "model.pt"))
    model = model.to(device).eval()
    out = os.path.join(network_dir, "preds")
    os.makedirs(os.path.join(out, "cifar_c"), exist_ok=True)

    # Validation e test clean: logits (N, 9, C).
    for split in ["val", "test"]:
        images, _ = cifar_arrays(dataset, split)
        np.save(os.path.join(out, f"{split}_logits.npy"), predict(model, images, dataset, device)[0])

    for corruption in CORRUPTIONS:
        # images (5, 10000, 32, 32, 3) -> (50000, 32, 32, 3) per predict; i logits tornano a (5, 10000, 9, C).
        images, _ = load_cifar_c(dataset, corruption)
        logits, features = predict(model, images.reshape(-1, 32, 32, 3), dataset, device, return_features=save_features)
        shape = (len(SEVERITIES), N_TEST)
        np.save(os.path.join(out, "cifar_c", f"{corruption}_logits.npy"), logits.reshape(*shape, N_EXITS, -1))
        if save_features:
            # Feature in float16, (5, 10000, 4352): circa 6.5 GB su disco per ogni network con seed 0.
            np.save(os.path.join(out, "cifar_c", f"{corruption}_features.npy"),
                    features.astype(np.float16).reshape(*shape, -1))

    # Le label di test si salvano per ultime: se il file esiste, l'export della network è completo.
    np.save(os.path.join(out, "test_labels.npy"), cifar_arrays(dataset, "test")[1])
    print("saved in", out, flush=True)


# Esporta tutte le network con un checkpoint e senza label di test esportate; le feature solo per il seed 0.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()

    for dataset, regime, seed in all_runs():
        network_dir = run_dir(dataset, regime, seed)
        if not os.path.exists(os.path.join(network_dir, "model.pt")):
            continue
        if os.path.exists(os.path.join(network_dir, "preds", "test_labels.npy")):
            continue
        export_network(network_dir, dataset, args.device, save_features=seed == 0)


if __name__ == "__main__":
    main()
