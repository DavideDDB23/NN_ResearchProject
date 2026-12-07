# Export val, test and 19 CIFAR-C logits (and 15 standard CIFAR-C head features with --features) into <run-dir>/preds/.
# Usage: python scripts/01_setup/export_outputs.py --run-dir outputs/cifar/cifar100/joint/seed0 [--features]

import argparse
import json
import os

import numpy as np

from eesavings.data import ALL_CORRUPTIONS, CORRUPTIONS, N_TEST, NUM_CLASSES, SEVERITIES, cifar_arrays, load_cifar_c
from eesavings.models import N_EXITS, MultiExitResNet20, default_device, exit_costs, predict
from eesavings.train import load_model


def accuracy_from_logits(logits, labels):
    return (logits.argmax(axis=-1) == labels[..., None]).mean(axis=-2).round(4).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--features", action="store_true", help="also save 15 standard CIFAR-C head features (~6.5 GB/net)")
    args = parser.parse_args()

    with open(os.path.join(args.run_dir, "args.json")) as f:
        dataset = json.load(f)["dataset"]
    model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), os.path.join(args.run_dir, "model.pt"))
    model = model.to(args.device).eval()
    out = os.path.join(args.run_dir, "preds")
    os.makedirs(os.path.join(out, "cifar_c"), exist_ok=True)
    metrics = {}

    for split in ["val", "test"]:
        images, labels = cifar_arrays(dataset, split, args.data_dir)
        logits, _ = predict(model, images, dataset, args.device)
        np.save(os.path.join(out, f"{split}_logits.npy"), logits)
        np.save(os.path.join(out, f"{split}_labels.npy"), labels)
        metrics[split] = accuracy_from_logits(logits, labels)
        print(split, "accuracy per exit", metrics[split], flush=True)

    metrics["cifar_c"] = {}
    standard = set(CORRUPTIONS)
    for corruption in ALL_CORRUPTIONS:
        want_feats = args.features and corruption in standard
        images, labels = load_cifar_c(dataset, corruption, args.data_dir)
        result = predict(model, images.reshape(-1, 32, 32, 3), dataset, args.device, return_features=want_feats)
        shape = (len(SEVERITIES), N_TEST)
        logits = result[0].reshape(*shape, N_EXITS, -1)
        np.save(os.path.join(out, "cifar_c", f"{corruption}_logits.npy"), logits)
        if want_feats:
            np.save(os.path.join(out, "cifar_c", f"{corruption}_features.npy"),
                    result[2].astype(np.float16).reshape(*shape, -1))
        metrics["cifar_c"][corruption] = accuracy_from_logits(logits, np.tile(labels, (len(SEVERITIES), 1)))
        print(corruption, "exit 9 accuracy by severity", [a[-1] for a in metrics["cifar_c"][corruption]], flush=True)
    np.save(os.path.join(out, "cifar_c", "labels.npy"), labels)

    costs, full_cost = exit_costs(MultiExitResNet20(NUM_CLASSES[dataset]))
    metrics["exit_macs"], metrics["full_macs"] = costs, full_cost
    with open(os.path.join(args.run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print("saved in", out)


if __name__ == "__main__":
    main()
