# Decomposition of consistency risk (E1 harmful, E2 early exit right / exit 9 wrong, E3 both wrong, G = E1 - E2)
# for M1 and M2 at eps = 0.05, delta = 0.1, max softmax score across all 24 networks (clean + 15 corruptions x 5 sevs).
# Usage: python scripts/03_diagnosis/consistency_decomposition.py [--workers 3] [--runs outputs/cifar/cifar10/joint/seed0 ...]

import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eesavings.analysis import CIFAR_DIR, LAMBDAS, fractions_of, make_splits, ucb_index_fast
from eesavings.data import CORRUPTIONS, SEVERITIES
from eesavings.fys import softmax

EPS, DELTA = 0.05, 0.1


def exits_all_lambdas(conf):
    # conf (N, L) max softmax -> (K, N) 1-based exits for every threshold in LAMBDAS
    L = conf.shape[1]
    running_max = np.maximum.accumulate(conf[:, :L - 1], axis=1)
    return (running_max[None, :, :] <= LAMBDAS[:, None, None]).sum(axis=2) + 1


def decompose_domain(logits, labels):
    preds = logits.argmax(axis=2)
    conf = softmax(logits, axis=-1).max(axis=2)
    E = exits_all_lambdas(conf)
    n = len(labels)
    pe = preds[np.arange(n)[None, :], E - 1]
    p9 = preds[:, -1][None, :]
    y = labels[None, :]
    dis = pe != p9
    right9 = p9 == y
    righte = pe == y
    return {
        "E": E,
        "cons": dis.astype(np.float64),
        "e1": (dis & right9).astype(np.float64),
        "e2": (dis & righte).astype(np.float64),
        "e3": (dis & ~right9 & ~righte).astype(np.float64),
        "g": (~righte).astype(np.float64) - (~right9).astype(np.float64),
        "acc9": float(right9.mean()),
    }


def measure_k(d, k, rows, fr):
    E = d["E"][k, rows]
    return {
        "lam": float(LAMBDAS[k]),
        "sav": float(1.0 - fr[E - 1].mean()),
        "cons": float(d["cons"][k, rows].mean()),
        "E1": float(d["e1"][k, rows].mean()),
        "E2": float(d["e2"][k, rows].mean()),
        "E3": float(d["e3"][k, rows].mean()),
        "G": float(d["g"][k, rows].mean()),
    }


def run_network(job):
    run_dir, out_dir, force = job
    ds = run_dir.rstrip(os.sep).split(os.sep)[-3]
    name = "_".join(run_dir.rstrip(os.sep).split(os.sep)[-3:])
    out_file = os.path.join(out_dir, name + ".csv")
    if os.path.exists(out_file) and not force:
        return out_file
    preds_dir = os.path.join(run_dir, "preds")
    fr = fractions_of(ds)
    labels = np.load(f"{preds_dir}/test_labels.npy")
    splits = make_splits(5)
    rows = []

    clean = decompose_domain(np.load(f"{preds_dir}/test_logits.npy"), labels)
    clean_k = {}
    for t, (_, cal, ev) in enumerate(splits):
        k = ucb_index_fast(clean["cons"][:, cal], EPS, DELTA)
        clean_k[t] = k
        rows.append({"network": name, "corruption": "clean", "severity": 0, "split": t, "eps": EPS,
                     "method": "M2_cons", "acc9": clean["acc9"], **measure_k(clean, k, ev, fr)})
    del clean

    for corr in CORRUPTIONS:
        cl = np.load(f"{preds_dir}/cifar_c/{corr}_logits.npy", mmap_mode="r")
        for s in SEVERITIES:
            d = decompose_domain(np.asarray(cl[s - 1]), labels)
            for t, (_, cal, ev) in enumerate(splits):
                k2 = ucb_index_fast(d["cons"][:, cal], EPS, DELTA)
                rows.append({"network": name, "corruption": corr, "severity": s, "split": t, "eps": EPS,
                             "method": "M2_cons", "acc9": d["acc9"], **measure_k(d, k2, ev, fr)})
                rows.append({"network": name, "corruption": corr, "severity": s, "split": t, "eps": EPS,
                             "method": "M1_cons", "acc9": d["acc9"], **measure_k(d, clean_k[t], ev, fr)})
            del d

    tmp = out_file + ".part"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, out_file)
    return out_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar-dir", default=CIFAR_DIR)
    parser.add_argument("--out-dir", default="outputs/diagnosis/consistency")
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    runs = args.runs or sorted(os.path.dirname(p) for p in glob.glob(f"{args.cifar_dir}/*/*/seed*/metrics.json"))
    os.makedirs(args.out_dir, exist_ok=True)
    jobs = [(r, args.out_dir, args.force) for r in runs]
    t0 = time.time()
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for f in pool.imap_unordered(run_network, jobs):
                print(f"done {f} ({time.time() - t0:.0f}s)", flush=True)
    else:
        for job in jobs:
            print(f"done {run_network(job)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
