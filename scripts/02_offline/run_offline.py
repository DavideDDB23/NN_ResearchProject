# Offline evaluation under shift (M1, M2, M8b) at eps = 0.05, delta = 0.1, max softmax score, 15 standard corruptions.
# Runs all 24 networks in a single pass (recomputing CIFAR-C head features on the fly when not cached on disk, i.e.,
# seeds 1 and 2). Skips networks whose per-network CSV already exists unless --force.
#
# Usage: python scripts/02_offline/run_offline.py [--workers 4] [--runs outputs/cifar/cifar10/joint/seed0 ...] [--force]

import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from eesavings.adaptation import adapt_heads, head_logits, head_weights
from eesavings.analysis import CIFAR_DIR, consistency_losses, fractions_of, make_splits, measure, ucb_index_fast
from eesavings.data import CORRUPTIONS, N_TEST, NUM_CLASSES, SEVERITIES, load_cifar_c
from eesavings.models import FEATURE_DIMS, MultiExitResNet20, default_device, predict
from eesavings.scores import max_softmax
from eesavings.train import load_model

EPS, DELTA = 0.05, 0.1
N_ADAPT_HEADS = 3000  # 3,000 rows fit the heads; the remaining 1,000 choose L2


def run_file(runs_dir, run_dir):
    return os.path.join(runs_dir, "_".join(run_dir.rstrip(os.sep).split(os.sep)[-3:]) + ".csv")


def corruption_features(model, dataset, corruption, data_dir, device):
    images, _ = load_cifar_c(dataset, corruption, data_dir)
    features = np.zeros((len(images), N_TEST, sum(FEATURE_DIMS)), dtype=np.float16)
    for s in range(len(images)):
        features[s] = predict(model, images[s], dataset, device, return_features=True)[2].astype(np.float16)
    return features


def analyse_run(job):
    run_dir, n_trials, n_adapt_trials, runs_dir, data_dir = job
    torch.set_num_threads(1)
    dataset, regime, seed = run_dir.rstrip(os.sep).split(os.sep)[-3:]
    info = {"dataset": dataset, "regime": regime, "seed": int(seed[4:])}
    preds = os.path.join(run_dir, "preds")
    fractions = fractions_of(dataset)
    splits = make_splits(n_trials)
    weights, biases = head_weights(torch.load(f"{run_dir}/model.pt", map_location="cpu", weights_only=True))
    model, device = None, None
    rows = []

    def add(method, corruption, severity, t, result):
        rows.append({**info, "score": "max_softmax", "eps": EPS, "method": method,
                     "corruption": corruption, "severity": severity, "split": t, **result})

    # Clean calibration (reused by M1 on every shifted domain)
    test_logits = np.load(f"{preds}/test_logits.npy")
    losses, exits = consistency_losses(test_logits, max_softmax(test_logits))
    clean_k = {}
    for t, (_, cal, ev) in enumerate(splits):
        clean_k[t] = ucb_index_fast(losses[:, cal], EPS, DELTA)
        add("clean", "none", 0, t, measure(losses, exits, clean_k[t], ev, fractions))

    for corruption in CORRUPTIONS:
        logits_c = np.load(f"{preds}/cifar_c/{corruption}_logits.npy", mmap_mode="r")
        feat_path = f"{preds}/cifar_c/{corruption}_features.npy"
        if os.path.exists(feat_path):
            features_c = np.load(feat_path, mmap_mode="r")
        else:
            if model is None:
                device = default_device()
                model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), f"{run_dir}/model.pt").to(device).eval()
            features_c = corruption_features(model, dataset, corruption, data_dir, device)

        for severity in SEVERITIES:
            logits = np.asarray(logits_c[severity - 1])
            features = np.asarray(features_c[severity - 1])
            losses, exits = consistency_losses(logits, max_softmax(logits))
            for t, (_, cal, ev) in enumerate(splits):
                add("M1", corruption, severity, t, measure(losses, exits, clean_k[t], ev, fractions))
                k = ucb_index_fast(losses[:, cal], EPS, DELTA)
                add("M2", corruption, severity, t, measure(losses, exits, k, ev, fractions))
            for t, (adapt, cal, ev) in enumerate(splits[:n_adapt_trials]):
                heads_rows, held_out = adapt[:N_ADAPT_HEADS], adapt[N_ADAPT_HEADS:]
                new_w, new_b, chosen = adapt_heads(features[heads_rows], logits[heads_rows, -1],
                                                   features[held_out], logits[held_out, -1], weights, biases)
                adapted = np.concatenate([head_logits(features, new_w, new_b), logits[:, -1:]], axis=1)
                a_losses, a_exits = consistency_losses(adapted, max_softmax(adapted))
                k = ucb_index_fast(a_losses[:, cal], EPS, DELTA)
                res = measure(a_losses, a_exits, k, ev, fractions)
                add("M8b", corruption, severity, t, {**res, "l2": " ".join(f"{x:g}" for x in chosen)})
        print(f"{dataset}/{regime}/{seed} {corruption} done", flush=True)

    path = run_file(runs_dir, run_dir)
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar-dir", default=CIFAR_DIR)
    parser.add_argument("--out-dir", default="outputs/offline")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--adapt-trials", type=int, default=3)
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run_dirs = args.runs or sorted(os.path.dirname(p) for p in glob.glob(f"{args.cifar_dir}/*/*/seed*/metrics.json"))
    runs_dir = os.path.join(args.out_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    todo = [r for r in run_dirs if args.force or not os.path.exists(run_file(runs_dir, r))]
    if todo:
        jobs = [(r, args.trials, args.adapt_trials, runs_dir, args.data_dir) for r in todo]
        if args.workers > 1:
            with Pool(args.workers) as pool:
                pool.map(analyse_run, jobs, chunksize=1)
        else:
            for job in jobs:
                analyse_run(job)

    files = sorted(glob.glob(f"{runs_dir}/*.csv"))
    df = pd.concat([pd.read_csv(f, dtype={"l2": str}) for f in files], ignore_index=True)
    out_csv = os.path.join(args.out_dir, "results.csv")
    df.to_csv(out_csv, index=False)
    print(f"saved {out_csv} ({len(df)} rows across {len(files)} networks)")


if __name__ == "__main__":
    main()
