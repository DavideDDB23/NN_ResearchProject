"""Decompose offline consistency risk into `E1`, `E2`, `E3`, and net accuracy gap `G`.

Uses ground-truth labels only post hoc to measure how much of the realized
consistency risk corresponds to harmful disagreements (`E1`).
"""

import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eesavings.analysis import CIFAR_DIR, LAMBDAS, exits_all_lambdas, fractions_of, make_splits, ucb_index_fast
from eesavings.data import CORRUPTIONS, SEVERITIES
from eesavings.fys import softmax

EPS, DELTA = 0.05, 0.1


def decompose_domain(logits, labels):
    """Split consistency disagreement across `LAMBDAS` into `E1`, `E2`, `E3`, and `G = E1 - E2`.

    `E1` is early wrong and exit 9 right; `E2` is the reverse; `E3` is both wrong on different classes.
    """
    predictions = logits.argmax(axis=2)
    confidences = softmax(logits, axis=-1).max(axis=2)
    exits = exits_all_lambdas(confidences)
    n_inputs = len(labels)
    exit_predictions = predictions[np.arange(n_inputs)[None, :], exits - 1]
    exit9_predictions = predictions[:, -1][None, :]
    true_labels = labels[None, :]
    disagree = exit_predictions != exit9_predictions
    right_exit9 = exit9_predictions == true_labels
    right_early = exit_predictions == true_labels
    return {
        "exits": exits,
        "cons": disagree.astype(np.float64),
        "e1": (disagree & right_exit9).astype(np.float64),
        "e2": (disagree & right_early).astype(np.float64),
        "e3": (disagree & ~right_exit9 & ~right_early).astype(np.float64),
        "g": (~right_early).astype(np.float64) - (~right_exit9).astype(np.float64),
        "acc9": float(right_exit9.mean()),
    }


def measure_threshold(domain_data, threshold_index, rows, fractions):
    """Return savings, consistency risk, `E1`, `E2`, `E3`, and `G` at `LAMBDAS[threshold_index]` on `rows`."""
    chosen_exits = domain_data["exits"][threshold_index, rows]
    return {
        "lam": float(LAMBDAS[threshold_index]),
        "sav": float(1.0 - fractions[chosen_exits - 1].mean()),
        "cons": float(domain_data["cons"][threshold_index, rows].mean()),
        "E1": float(domain_data["e1"][threshold_index, rows].mean()),
        "E2": float(domain_data["e2"][threshold_index, rows].mean()),
        "E3": float(domain_data["e3"][threshold_index, rows].mean()),
        "G": float(domain_data["g"][threshold_index, rows].mean()),
    }


def run_network(job):
    """Compute fixed-threshold and recalibrated risk decompositions across clean and CIFAR-C domains."""
    network_dir, out_dir, force = job
    dataset = network_dir.rstrip(os.sep).split(os.sep)[-3]
    name = "_".join(network_dir.rstrip(os.sep).split(os.sep)[-3:])
    out_file = os.path.join(out_dir, name + ".csv")
    if os.path.exists(out_file) and not force:
        return out_file
    preds_dir = os.path.join(network_dir, "preds")
    fractions = fractions_of(dataset)
    labels = np.load(f"{preds_dir}/test_labels.npy")
    splits = make_splits(5)
    rows = []

    clean = decompose_domain(np.load(f"{preds_dir}/test_logits.npy"), labels)
    clean_threshold_index = {}
    for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
        threshold_index = ucb_index_fast(clean["cons"][:, cal_rows], EPS, DELTA)
        clean_threshold_index[split_index] = threshold_index
        rows.append({
            "network": name,
            "corruption": "clean",
            "severity": 0,
            "split": split_index,
            "eps": EPS,
            "method": "M2_cons",
            "acc9": clean["acc9"],
            **measure_threshold(clean, threshold_index, eval_rows, fractions),
        })
    del clean

    for corruption in CORRUPTIONS:
        corruption_logits = np.load(f"{preds_dir}/cifar_c/{corruption}_logits.npy", mmap_mode="r")
        for severity in SEVERITIES:
            domain_data = decompose_domain(np.asarray(corruption_logits[severity - 1]), labels)
            for split_index, (_, cal_rows, eval_rows) in enumerate(splits):
                m2_index = ucb_index_fast(domain_data["cons"][:, cal_rows], EPS, DELTA)
                rows.append({
                    "network": name,
                    "corruption": corruption,
                    "severity": severity,
                    "split": split_index,
                    "eps": EPS,
                    "method": "M2_cons",
                    "acc9": domain_data["acc9"],
                    **measure_threshold(domain_data, m2_index, eval_rows, fractions),
                })
                rows.append({
                    "network": name,
                    "corruption": corruption,
                    "severity": severity,
                    "split": split_index,
                    "eps": EPS,
                    "method": "M1_cons",
                    "acc9": domain_data["acc9"],
                    **measure_threshold(domain_data, clean_threshold_index[split_index], eval_rows, fractions),
                })
            del domain_data

    # Replace atomically so an interrupted run never leaves a partial per-network CSV.
    temporary_path = out_file + ".part"
    pd.DataFrame(rows).to_csv(temporary_path, index=False)
    os.replace(temporary_path, out_file)
    return out_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar-dir", default=CIFAR_DIR)
    parser.add_argument("--out-dir", default="outputs/diagnosis/consistency")
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    runs = args.runs or sorted(
        os.path.dirname(path) for path in glob.glob(f"{args.cifar_dir}/*/*/seed*/metrics.json")
    )
    os.makedirs(args.out_dir, exist_ok=True)
    jobs = [(network_dir, args.out_dir, args.force) for network_dir in runs]
    start_time = time.time()
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for out_file in pool.imap_unordered(run_network, jobs):
                print(f"done {out_file} ({time.time() - start_time:.0f}s)", flush=True)
    else:
        for job in jobs:
            print(f"done {run_network(job)} ({time.time() - start_time:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
