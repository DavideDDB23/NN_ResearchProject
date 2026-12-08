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


def run_file(runs_dir, network_dir):
    return os.path.join(runs_dir, "_".join(network_dir.rstrip(os.sep).split(os.sep)[-3:]) + ".csv")


def corruption_features(model, dataset, corruption, data_dir, device):
    # Recompute float16 pooled-head features across all 5 severities for networks without cached features (seeds 1-2)
    images, _ = load_cifar_c(dataset, corruption, data_dir)
    features = np.zeros((len(images), N_TEST, sum(FEATURE_DIMS)), dtype=np.float16)
    for severity_index in range(len(images)):
        features[severity_index] = predict(
            model, images[severity_index], dataset, device, return_features=True
        )[2].astype(np.float16)
    return features


def analyse_run(job):
    # Evaluate clean, M1, M2, and M8b over all 15 standard corruptions and 5 severities for one trained network
    network_dir, n_trials, n_adapt_trials, runs_dir, data_dir = job
    torch.set_num_threads(1)
    dataset, regime, seed = network_dir.rstrip(os.sep).split(os.sep)[-3:]
    info = {"dataset": dataset, "regime": regime, "seed": int(seed[4:])}
    preds_dir = os.path.join(network_dir, "preds")
    fractions = fractions_of(dataset)
    splits = make_splits(n_trials)
    weights, biases = head_weights(torch.load(f"{network_dir}/model.pt", map_location="cpu", weights_only=True))
    model = None
    device = None
    rows = []

    def record(method, corruption, severity, split_index, result):
        rows.append({
            **info,
            "score": "max_softmax",
            "eps": EPS,
            "method": method,
            "corruption": corruption,
            "severity": severity,
            "split": split_index,
            **result,
        })

    # Clean calibration (reused by M1 on every shifted domain)
    test_logits = np.load(f"{preds_dir}/test_logits.npy")
    losses, exits = consistency_losses(test_logits, max_softmax(test_logits))
    clean_threshold_index = {}
    for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
        clean_threshold_index[split_index] = ucb_index_fast(losses[:, cal_rows], EPS, DELTA)
        metrics = measure(losses, exits, clean_threshold_index[split_index], eval_rows, fractions)
        record("clean", "none", 0, split_index, metrics)

    for corruption in CORRUPTIONS:
        corruption_logits = np.load(f"{preds_dir}/cifar_c/{corruption}_logits.npy", mmap_mode="r")
        features_path = f"{preds_dir}/cifar_c/{corruption}_features.npy"
        if os.path.exists(features_path):
            all_features = np.load(features_path, mmap_mode="r")
        else:
            if model is None:
                device = default_device()
                model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), f"{network_dir}/model.pt").to(device).eval()
            all_features = corruption_features(model, dataset, corruption, data_dir, device)

        for severity in SEVERITIES:
            logits = np.asarray(corruption_logits[severity - 1])
            features = np.asarray(all_features[severity - 1])
            losses, exits = consistency_losses(logits, max_softmax(logits))
            # M1 keeps the clean threshold; M2 recalibrates lambda on the shifted cal split
            for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
                record("M1", corruption, severity, split_index,
                       measure(losses, exits, clean_threshold_index[split_index], eval_rows, fractions))
                threshold_index = ucb_index_fast(losses[:, cal_rows], EPS, DELTA)
                record("M2", corruption, severity, split_index,
                       measure(losses, exits, threshold_index, eval_rows, fractions))
            # M8b re-fits heads 1..8 on adapt_rows (3,000 fit + 1,000 L2 val), then recalibrates lambda on cal_rows
            for split_index, (adapt_rows, cal_rows, eval_rows) in enumerate(splits[:n_adapt_trials]):
                heads_rows = adapt_rows[:N_ADAPT_HEADS]
                held_out_rows = adapt_rows[N_ADAPT_HEADS:]
                new_weights, new_biases, chosen = adapt_heads(
                    features[heads_rows], logits[heads_rows, -1],
                    features[held_out_rows], logits[held_out_rows, -1],
                    weights, biases,
                )
                adapted_logits = np.concatenate(
                    [head_logits(features, new_weights, new_biases), logits[:, -1:]], axis=1
                )
                adapted_losses, adapted_exits = consistency_losses(adapted_logits, max_softmax(adapted_logits))
                threshold_index = ucb_index_fast(adapted_losses[:, cal_rows], EPS, DELTA)
                metrics = measure(adapted_losses, adapted_exits, threshold_index, eval_rows, fractions)
                l2_text = " ".join(f"{value:g}" for value in chosen)
                record("M8b", corruption, severity, split_index, {**metrics, "l2": l2_text})
        print(f"{dataset}/{regime}/{seed} {corruption} done", flush=True)

    path = run_file(runs_dir, network_dir)
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return network_dir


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

    run_dirs = args.runs or sorted(
        os.path.dirname(path) for path in glob.glob(f"{args.cifar_dir}/*/*/seed*/metrics.json")
    )
    runs_dir = os.path.join(args.out_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    todo = [
        network_dir for network_dir in run_dirs
        if args.force or not os.path.exists(run_file(runs_dir, network_dir))
    ]
    if todo:
        jobs = [(network_dir, args.trials, args.adapt_trials, runs_dir, args.data_dir) for network_dir in todo]
        if args.workers > 1:
            with Pool(args.workers) as pool:
                pool.map(analyse_run, jobs, chunksize=1)
        else:
            for job in jobs:
                analyse_run(job)

    files = sorted(glob.glob(f"{runs_dir}/*.csv"))
    results = pd.concat([pd.read_csv(path, dtype={"l2": str}) for path in files], ignore_index=True)
    out_csv = os.path.join(args.out_dir, "results.csv")
    results.to_csv(out_csv, index=False)
    print(f"saved {out_csv} ({len(results)} rows across {len(files)} networks)")


if __name__ == "__main__":
    main()
