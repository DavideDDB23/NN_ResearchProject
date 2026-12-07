# Real batch-1 eager latency of ResNet-20 (joint, seed 0) on CPU (1 thread) and MPS,
# compared with MAC savings on clean test data and M2 at severity 3 (mean over 15 standard corruptions).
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


def plain(model, x):
    out = F.relu(model.bn1(model.conv1(x)))
    for block in model.blocks():
        out = block(out)
    return model.fc(F.avg_pool2d(out, out.size(3)).flatten(1)).argmax(1).item()


def early_exit(model, x, stop):
    out = F.relu(model.bn1(model.conv1(x)))
    for l, block in enumerate(model.blocks()):
        out = block(out)
        if l < 8:
            head = model.heads[l]
            score = F.softmax(head.classifier(head.features(out)), dim=1).max().item()
            if l == stop or score > 2.0:
                return l
    return model.fc(F.avg_pool2d(out, out.size(3)).flatten(1)).argmax(1).item()


def timed(fn, device, warmup, reps):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        if device == "mps":
            torch.mps.synchronize()
        t = time.perf_counter()
        fn()
        if device == "mps":
            torch.mps.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1000


def exit_histograms(dataset, cifar_dir):
    cal_rows, stream_rows = half_pools()
    clean = load_logits(dataset, "joint", 0, cifar_dir=cifar_dir)

    def hist(logits, lam):
        s, _ = tables(logits)
        above = s > lam
        e = np.where(above.any(axis=1), above.argmax(axis=1), 8)
        return np.bincount(e, minlength=9) / len(e)

    h_clean = hist(clean[stream_rows], ucb_lambda(clean[cal_rows]))
    h_shift = np.mean([hist(x[stream_rows], ucb_lambda(x[cal_rows]))
                       for x in (load_logits(dataset, "joint", 0, c, 3, cifar_dir=cifar_dir) for c in CORRUPTIONS)],
                      axis=0)
    return h_clean, h_shift


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--cifar-dir", default=CIFAR_DIR)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    torch.set_num_threads(1)
    devices = ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]
    for dataset, classes in [("cifar10", 10), ("cifar100", 100)]:
        fr = fractions_of(dataset)
        h_clean, h_shift = exit_histograms(dataset, args.cifar_dir)
        images, _ = cifar_arrays(dataset, "test", args.data_dir)
        for device in devices:
            model = load_model(MultiExitResNet20(classes), f"{args.cifar_dir}/{dataset}/joint/seed0/model.pt")
            model = model.to(device).eval()
            x = to_tensor_batch(images[:1], dataset).to(device)
            with torch.no_grad():
                t0 = timed(lambda: plain(model, x), device, args.warmup, args.reps)
                t = np.array([timed(lambda l=l: early_exit(model, x, l), device, args.warmup, args.reps)
                              for l in range(9)])
            rel = t / t0
            print(f"{dataset} {device}: plain ResNet-20 {t0:.3f} ms/input")
            print("   time / M0  " + " ".join(f"{v:6.3f}" for v in rel))
            print("   MACs / M0  " + " ".join(f"{v:6.3f}" for v in fr))
            for name, h in [("clean", h_clean), ("M2 sev 3", h_shift)]:
                mac, lat = 1.0 - float(h @ fr), 1.0 - float(h @ rel)
                print(f"   {name:8s}: MAC savings {mac:.3f}, latency savings {lat:.3f} ({lat / mac:.2f} of MAC)")
            print(flush=True)


if __name__ == "__main__":
    main()
