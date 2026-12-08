# Exports the val, test and 19 CIFAR-C logits of every trained network into <network>/preds/. The seed-0 networks
# also save the head features of the 15 standard CIFAR-C corruptions (~6.5 GB per network). Networks without a
# model.pt or with a metrics.json (already exported) are skipped.
# Usage: python scripts/01_setup/export_outputs.py

import argparse
import json
import os

import numpy as np

from eesavings.analysis import CIFAR_DIR, DATASETS, REGIMES, SEEDS, run_dir
from eesavings.data import ALL_CORRUPTIONS, CORRUPTIONS, N_TEST, NUM_CLASSES, SEVERITIES, cifar_arrays, load_cifar_c
from eesavings.models import N_EXITS, MultiExitResNet20, default_device, exit_costs, predict
from eesavings.train import load_model


def accuracy_from_logits(logits, labels):
    # Top-1 accuracy of each exit 1..9 from logits (..., N, 9, C)
    return (logits.argmax(axis=-1) == labels[..., None]).mean(axis=-2).round(4).tolist()


def export_network(network_dir, dataset, data_dir, device, save_features):
    # Save val/test/CIFAR-C logits once so all offline, diagnosis, and online analyses run without re-running the CNN.
    # For seed 0 we also cache float16 pooled-head features on the 15 standard corruptions (needed by M8b/BN analyses).
    model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), os.path.join(network_dir, "model.pt"))
    model = model.to(device).eval()
    out = os.path.join(network_dir, "preds")
    os.makedirs(os.path.join(out, "cifar_c"), exist_ok=True)
    metrics = {}

    for split in ["val", "test"]:
        images, labels = cifar_arrays(dataset, split, data_dir)
        logits, _ = predict(model, images, dataset, device)
        np.save(os.path.join(out, f"{split}_logits.npy"), logits)
        np.save(os.path.join(out, f"{split}_labels.npy"), labels)
        metrics[split] = accuracy_from_logits(logits, labels)
        print(split, "accuracy per exit", metrics[split], flush=True)

    metrics["cifar_c"] = {}
    standard = set(CORRUPTIONS)
    for corruption in ALL_CORRUPTIONS:
        with_features = save_features and corruption in standard
        images, labels = load_cifar_c(dataset, corruption, data_dir)
        result = predict(model, images.reshape(-1, 32, 32, 3), dataset, device, return_features=with_features)
        shape = (len(SEVERITIES), N_TEST)
        logits = result[0].reshape(*shape, N_EXITS, -1)
        np.save(os.path.join(out, "cifar_c", f"{corruption}_logits.npy"), logits)
        if with_features:
            np.save(os.path.join(out, "cifar_c", f"{corruption}_features.npy"),
                    result[2].astype(np.float16).reshape(*shape, -1))
        metrics["cifar_c"][corruption] = accuracy_from_logits(logits, np.tile(labels, (len(SEVERITIES), 1)))
        print(corruption, "exit 9 accuracy by severity",
              [accuracies[-1] for accuracies in metrics["cifar_c"][corruption]], flush=True)
    np.save(os.path.join(out, "cifar_c", "labels.npy"), labels)

    costs, full_cost = exit_costs(MultiExitResNet20(NUM_CLASSES[dataset]))
    metrics["exit_macs"], metrics["full_macs"] = costs, full_cost
    with open(os.path.join(network_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print("saved in", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar-dir", default=CIFAR_DIR)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()

    for dataset in DATASETS:
        for regime in REGIMES:
            for seed in SEEDS:
                network_dir = run_dir(dataset, regime, seed, args.cifar_dir)
                if not os.path.exists(os.path.join(network_dir, "model.pt")):
                    continue
                if os.path.exists(os.path.join(network_dir, "metrics.json")):
                    continue
                print("export", network_dir, flush=True)
                export_network(network_dir, dataset, args.data_dir, args.device, save_features=seed == 0)


if __name__ == "__main__":
    main()
