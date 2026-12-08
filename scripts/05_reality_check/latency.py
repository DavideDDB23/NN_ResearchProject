# Real batch-1 eager latency of ResNet-20 (joint, seed 0) on CPU (1 thread) and MPS, compared with the MAC savings
# on clean test data and of M2 at severity 3 (mean over the 15 standard corruptions).
# Usage (run with the machine idle): python scripts/05_reality_check/latency.py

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
    # ResNet-20 without the exit heads
    out = F.relu(model.bn1(model.conv1(image)))
    for block in model.blocks():
        out = block(out)
    return model.fc(F.avg_pool2d(out, out.size(3)).flatten(1)).argmax(1).item()


def forward_until_exit(model, image, exit_index):
    # Runs the network up to exit `exit_index` (8 = the whole network), computing the softmax score of every head
    # on the way as a real early exit does
    out = F.relu(model.bn1(model.conv1(image)))
    for index, block in enumerate(model.blocks()):
        out = block(out)
        if index < 8:
            head = model.heads[index]
            score = F.softmax(head.classifier(head.features(out)), dim=1).max().item()
            if index == exit_index or score > 2.0:  # score > 2 is never true: it only times the threshold test
                return index
    return model.fc(F.avg_pool2d(out, out.size(3)).flatten(1)).argmax(1).item()


def median_time_ms(device, warmup, reps, function, *arguments):
    # Median time of function(*arguments) in milliseconds, after `warmup` calls that are not timed
    for _ in range(warmup):
        function(*arguments)
    times = []
    for _ in range(reps):
        if device == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        function(*arguments)
        if device == "mps":
            torch.mps.synchronize()
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1000


def exit_histogram(logits, threshold):
    # Share of the inputs that leave at each of the 9 exits
    scores, _ = tables(logits)
    above = scores > threshold
    exits = np.where(above.any(axis=1), above.argmax(axis=1), 8)
    return np.bincount(exits, minlength=9) / len(exits)


def exit_histograms(dataset, cifar_dir):
    # Exits of the UCB threshold on clean data, and mean exits of M2 (UCB recalibrated on each corruption) at
    # severity 3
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
