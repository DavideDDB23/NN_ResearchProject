# Spike (throwaway): how much of the savings lost under shift is a "consistency tax", and does a
# reference-confidence-weighted consistency risk recover it without labels?
#
# For one network and every domain (clean + 15 standard corruptions x 5 severities), on the same 5 splits as
# results.csv (analysis.make_splits: adapt 4000 / cal 3000 / eval 3000), lambda is chosen with the UCB (WSR,
# delta 0.1, fixed sequence from lambda = 1) for several per-input losses:
#   cons   1[exit used != exit 9]                                  (Fast yet Safe, label free)
#   w      p9(yhat9) * 1[exit used != exit 9]                       (label free, p9 = top softmax of exit 9)
#   wT     same with exit 9 temperature-scaled on clean val          (label free, T from labelled clean val)
#   e1     1[exit used wrong and exit 9 right]                       (needs labels: clipped performance gap of FyS)
# M1-type: lambda from clean cal rows, measured on the shifted eval rows. M2-type: lambda from shifted cal rows.
# On the eval rows we record savings, consistency risk, E1 = P(exit wrong, 9 right), E2 = P(exit right, 9 wrong),
# E3 = P(both wrong, different), G = acc9 - acc_system, and the weighted risks.
# Nothing is written outside the output folder given on the command line.

import argparse
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, "/Users/ddb/Desktop/NN_ResearchProject/src")
from eesavings.analysis import LAMBDAS, make_splits, ucb_index_fast  # noqa: E402
from eesavings.data.cifar import CORRUPTIONS, EXTRA_CORRUPTIONS, SEVERITIES  # noqa: E402
CORR_LIST = list(CORRUPTIONS)
from eesavings.savings import RESNET20_EXIT_MACS, RESNET20_FULL_MACS  # noqa: E402

DELTA = 0.1
EPS_LIST = [0.02, 0.05, 0.1]
ROOT = "/Users/ddb/Desktop/NN_ResearchProject/outputs/cifar"


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fit_temperature(logits9, labels):
    z = logits9.astype(np.float64)

    def nll(log_t):
        p = softmax(z / np.exp(log_t))
        return -np.mean(np.log(p[np.arange(len(labels)), labels] + 1e-12))

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def exits_all_lambdas(conf):
    # conf (N, L) top softmax; exit at the first l with conf_l > lambda (strict); returns (K, N) exits 1..L
    n, L = conf.shape
    m = np.maximum.accumulate(conf[:, :L - 1], axis=1)  # running max over exits 1..L-1
    # number of exits among 1..L-1 whose running max is <= lambda -> exit index = count + 1 (count L-1 -> exit L)
    cnt = (m[None, :, :] <= LAMBDAS[:, None, None]).sum(axis=2)
    return cnt + 1


def domain_arrays(logits, labels, T9):
    # logits (N, L, C) -> dict of per-lambda losses (K, N) and helpers
    preds = logits.argmax(axis=2)
    conf = softmax(logits).max(axis=2)
    p9 = conf[:, -1]
    p9T = softmax(logits[:, -1] / T9).max(axis=1)
    E = exits_all_lambdas(conf)                       # (K, N)
    n = len(labels)
    pe = preds[np.arange(n)[None, :], E - 1]          # (K, N) prediction of the exit used
    p_9 = preds[:, -1][None, :]
    y = labels[None, :]
    dis = (pe != p_9)
    right9 = (p_9 == y)
    righte = (pe == y)
    out = {
        "E": E,
        "cons": dis.astype(np.float64),
        "w": dis * p9[None, :],
        "wT": dis * p9T[None, :],
        "e1": (dis & right9).astype(np.float64),
        "e2": (dis & righte).astype(np.float64),
        "e3": (dis & ~right9 & ~righte).astype(np.float64),
        "g": (~righte).astype(np.float64) - (~right9).astype(np.float64),
        "acc9": float(right9.mean()),
        "p9_mean": float(p9.mean()),
    }
    return out


def measure(d, k, rows, fr):
    E = d["E"][k, rows]
    return {
        "lam": float(LAMBDAS[k]),
        "sav": float(1.0 - fr[E - 1].mean()),
        "cons": float(d["cons"][k, rows].mean()),
        "w": float(d["w"][k, rows].mean()),
        "wT": float(d["wT"][k, rows].mean()),
        "E1": float(d["e1"][k, rows].mean()),
        "E2": float(d["e2"][k, rows].mean()),
        "E3": float(d["e3"][k, rows].mean()),
        "G": float(d["g"][k, rows].mean()),
    }


LOSSES = ["cons", "w", "wT", "e1"]


def run_network(run_dir, out_dir, n_splits=5):
    ds = run_dir.split(os.sep)[-3]
    name = "_".join(run_dir.split(os.sep)[-3:])
    out_file = os.path.join(out_dir, name + ".csv")
    if os.path.exists(out_file):
        return out_file
    preds_dir = os.path.join(run_dir, "preds")
    fr = RESNET20_EXIT_MACS[ds] / RESNET20_FULL_MACS[ds]
    val_logits = np.load(f"{preds_dir}/val_logits.npy")
    val_labels = np.load(f"{preds_dir}/val_labels.npy")
    T9 = fit_temperature(val_logits[:, -1], val_labels)
    test_logits = np.load(f"{preds_dir}/test_logits.npy")
    labels = np.load(f"{preds_dir}/test_labels.npy")
    splits = make_splits(n_splits)

    rows = []
    clean = domain_arrays(test_logits, labels, T9)
    clean_k = {}
    for t, (_, cal, ev) in enumerate(splits):
        for eps in EPS_LIST:
            for loss in LOSSES:
                k = ucb_index_fast(clean[loss][:, cal], eps, DELTA)
                clean_k[(t, eps, loss)] = k
                rows.append({"corruption": "clean", "severity": 0, "split": t, "eps": eps,
                             "method": f"M2_{loss}", "acc9": clean["acc9"], "p9": clean["p9_mean"],
                             **measure(clean, k, ev, fr)})
    del clean
    for corr in CORR_LIST:
        cl = np.load(f"{preds_dir}/cifar_c/{corr}_logits.npy", mmap_mode="r")
        for s in SEVERITIES:
            d = domain_arrays(np.asarray(cl[s - 1]), labels, T9)
            for t, (_, cal, ev) in enumerate(splits):
                for eps in EPS_LIST:
                    for loss in LOSSES:
                        k2 = ucb_index_fast(d[loss][:, cal], eps, DELTA)
                        rows.append({"corruption": corr, "severity": s, "split": t, "eps": eps,
                                     "method": f"M2_{loss}", "acc9": d["acc9"], "p9": d["p9_mean"],
                                     **measure(d, k2, ev, fr)})
                        k1 = clean_k[(t, eps, loss)]
                        rows.append({"corruption": corr, "severity": s, "split": t, "eps": eps,
                                     "method": f"M1_{loss}", "acc9": d["acc9"], "p9": d["p9_mean"],
                                     **measure(d, k1, ev, fr)})
            del d
    import pandas as pd
    df = pd.DataFrame(rows)
    df.insert(0, "network", name)
    df.insert(1, "T9", T9)
    tmp = out_file + ".part"
    df.to_csv(tmp, index=False)
    os.replace(tmp, out_file)
    return out_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    if a.extra:
        CORR_LIST[:] = EXTRA_CORRUPTIONS
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for f in pool.imap_unordered(_worker, [(r, a.out, a.extra) for r in a.runs]):
                print(f"done {f} {time.time() - t0:.0f}s", flush=True)
    else:
        for r in a.runs:
            print(f"done {run_network(r, a.out)} {time.time() - t0:.0f}s", flush=True)
    print("END", flush=True)


def _worker(args):
    if args[2]:
        CORR_LIST[:] = EXTRA_CORRUPTIONS
    return run_network(args[0], args[1])


if __name__ == "__main__":
    main()
