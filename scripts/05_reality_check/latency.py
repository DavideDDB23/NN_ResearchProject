"""Measure batch-1 PyTorch eager latency per exit path and compare it with MAC savings.

Estimates policy latency by weighting per-exit median timings on one image
against clean and severity-3 recalibrated exit histograms.
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from eesavings.analysis import CIFAR_DIR, fractions_of, load_logits
from eesavings.data import CORRUPTIONS, cifar_arrays, to_tensor_batch
from eesavings.models import MultiExitResNet20
from eesavings.online import half_pools, tables, ucb_lambda
from eesavings.train import load_model


def plain_forward(model, image):
    """Run the plain ResNet-20 backbone without evaluating any intermediate exit head."""
    out = F.relu(model.bn1(model.conv1(image)))
    for block in model.blocks():
        out = block(out)
    return model.fc(F.avg_pool2d(out, out.size(3)).flatten(1)).argmax(1).item()


def forward_until_exit(model, image, exit_index):
    """Run one image up to 0-indexed `exit_index` (`8` = exit 9), timing intermediate head checks."""
    out = F.relu(model.bn1(model.conv1(image)))
    for index, block in enumerate(model.blocks()):
        out = block(out)
        if index < 8:
            head = model.heads[index]
            score = F.softmax(head.classifier(head.features(out)), dim=1).max().item()
            # `score > 2.0` is never true; it keeps the host-side threshold comparison in the timed path.
            if index == exit_index or score > 2.0:
                return index
    return model.fc(F.avg_pool2d(out, out.size(3)).flatten(1)).argmax(1).item()


def median_time_ms(device, warmup, reps, function, *arguments):
    """Return median wall-clock duration in milliseconds over `reps` calls after `warmup` runs."""
    for _ in range(warmup):
        function(*arguments)
    times = []
    for _ in range(reps):
        # Synchronize MPS before and after timing so asynchronous GPU kernels are fully accounted for.
        if device == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        function(*arguments)
        if device == "mps":
            torch.mps.synchronize()
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1000


def exit_histogram(logits, threshold):
    """Return the fraction of inputs leaving at each 0-indexed exit `0..8` at `threshold`."""
    scores, _ = tables(logits)
    above = scores > threshold
    exits = np.where(above.any(axis=1), above.argmax(axis=1), 8)
    return np.bincount(exits, minlength=9) / len(exits)


def exit_histograms(dataset, cifar_dir):
    """Return clean and mean severity-3 recalibrated exit histograms on the 5,000/5,000 split."""
    calibration_rows, stream_rows = half_pools()
    clean = load_logits(dataset, "joint", 0, cifar_dir=cifar_dir)
    clean_histogram = exit_histogram(clean[stream_rows], ucb_lambda(clean[calibration_rows]))
    shifted_histograms = []
    for corruption in CORRUPTIONS:
        shifted = load_logits(dataset, "joint", 0, corruption, 3, cifar_dir=cifar_dir)
        shifted_histograms.append(exit_histogram(shifted[stream_rows], ucb_lambda(shifted[calibration_rows])))
    return clean_histogram, np.mean(shifted_histograms, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--cifar-dir", default=CIFAR_DIR)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    # Pin CPU execution to one thread for repeatable single-input timing.
    torch.set_num_threads(1)
    devices = ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]
    for dataset, n_classes in [("cifar10", 10), ("cifar100", 100)]:
        fractions = fractions_of(dataset)
        clean_histogram, shifted_histogram = exit_histograms(dataset, args.cifar_dir)
        images, _ = cifar_arrays(dataset, "test", args.data_dir)
        for device in devices:
            model = load_model(MultiExitResNet20(n_classes), f"{args.cifar_dir}/{dataset}/joint/seed0/model.pt")
            model = model.to(device).eval()
            image = to_tensor_batch(images[:1], dataset).to(device)
            with torch.no_grad():
                plain_time = median_time_ms(device, args.warmup, args.reps, plain_forward, model, image)
                exit_times = np.array([median_time_ms(device, args.warmup, args.reps, forward_until_exit,
                                                      model, image, exit_index)
                                       for exit_index in range(9)])
            relative_times = exit_times / plain_time
            print(f"{dataset} {device}: plain ResNet-20 {plain_time:.3f} ms/input")
            print("   time / plain " + " ".join(f"{value:6.3f}" for value in relative_times))
            print("   MACs / plain " + " ".join(f"{value:6.3f}" for value in fractions))
            for name, histogram in [("clean", clean_histogram), ("M2 sev 3", shifted_histogram)]:
                mac_savings = 1.0 - float(histogram @ fractions)
                latency_savings = 1.0 - float(histogram @ relative_times)
                print(f"   {name:8s}: MAC savings {mac_savings:.3f}, latency savings {latency_savings:.3f} "
                      f"({latency_savings / mac_savings:.2f} of MAC)")
            print(flush=True)


if __name__ == "__main__":
    main()
