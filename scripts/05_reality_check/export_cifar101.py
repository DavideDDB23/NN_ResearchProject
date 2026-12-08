"""Export CIFAR-10.1 v6 logits for all 12 trained CIFAR-10 models."""

import argparse
import os

import numpy as np
import torch

from eesavings.analysis import CIFAR_DIR, REGIMES, SEEDS, run_dir
from eesavings.data import cifar_arrays
from eesavings.models import MultiExitResNet20, predict
from eesavings.train import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/cifar10.1")
    parser.add_argument("--cifar-data", default="data")
    parser.add_argument("--cifar-dir", default=CIFAR_DIR)
    parser.add_argument("--out-dir", default="outputs/reality_check/cifar101")
    args = parser.parse_args()

    torch.set_num_threads(1)
    os.makedirs(args.out_dir, exist_ok=True)
    images = np.load(os.path.join(args.data_dir, "cifar10.1_v6_data.npy"), allow_pickle=False)
    labels = np.load(os.path.join(args.data_dir, "cifar10.1_v6_labels.npy"), allow_pickle=False).astype(int)
    np.save(os.path.join(args.out_dir, "labels.npy"), labels)

    # Verify preprocessing matches previously exported CIFAR-10 test logits before running on CIFAR-10.1.
    check_dir = run_dir("cifar10", "joint", 0, args.cifar_dir)
    check_model = load_model(MultiExitResNet20(10), os.path.join(check_dir, "model.pt")).eval()
    test_images, _ = cifar_arrays("cifar10", "test", args.cifar_data)
    check_logits, _ = predict(check_model, test_images[:2000], "cifar10", "cpu")
    saved_logits = np.load(os.path.join(check_dir, "preds", "test_logits.npy"), mmap_mode="r")[:2000]
    print(f"pipeline check (cifar10/joint/seed0): max |diff| {float(np.abs(check_logits - saved_logits).max()):.2e}, "
          f"argmax match {float((check_logits.argmax(-1) == saved_logits.argmax(-1)).mean()):.4f}")

    for regime in REGIMES:
        for seed in SEEDS:
            network_dir = run_dir("cifar10", regime, seed, args.cifar_dir)
            model = load_model(MultiExitResNet20(10), os.path.join(network_dir, "model.pt")).eval()
            logits, _ = predict(model, images, "cifar10", "cpu")
            np.save(os.path.join(args.out_dir, f"{regime}_seed{seed}_logits.npy"), logits.astype(np.float32))
            accuracy = float((logits[:, 8].argmax(-1) == labels).mean())
            print(f"{regime} seed{seed}: exit 9 CIFAR-10.1 acc {accuracy:.4f}", flush=True)


if __name__ == "__main__":
    main()
