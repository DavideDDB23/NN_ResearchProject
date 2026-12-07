# Offline analysis and base-rate disagreement check on the ImageNet Colab tables (outputs/reality_check/imagenet/).
# Reproduces clean savings, M1/M2 risk & savings, exit-8 held-out train vs val accuracy, and the disagreement-rate
# ratio P(disagreement | exit 9 wrong) / P(disagreement | exit 9 right) at M2 (defocus_blur 0.83, gaussian_noise 0.77).
# Usage: python scripts/05_reality_check/imagenet_analysis.py

import argparse
import json
import os

import numpy as np

from eesavings.analysis import LAMBDAS, ucb_index_fast

EPS, DELTA = 0.05, 0.1


def exits_of(scores, lam):
    above = scores > lam
    return np.where(above.any(axis=1), above.argmax(axis=1), 8)


def consistency_grid(scores, preds):
    out = np.empty((len(LAMBDAS), len(scores)), dtype=np.float64)
    for k, lam in enumerate(LAMBDAS):
        e = exits_of(scores, lam)
        out[k] = preds[np.arange(len(e)), e] != preds[:, 8]
    return out


def eval_at(scores, preds, labels, lam, macs):
    e = exits_of(scores, lam)
    used = preds[np.arange(len(e)), e]
    right9 = preds[:, 8] == labels
    z = used != preds[:, 8]
    e1 = z & (used != labels) & right9
    hist = np.bincount(e, minlength=9) / len(e)
    return {
        "savings": 1.0 - float(hist @ macs),
        "risk": float(z.mean()),
        "share_e1": float(e1.sum() / max(z.sum(), 1)),
        "acc9": float(right9.mean()),
        "dis_ratio": float(z[~right9].mean() / max(z[right9].mean(), 1e-12)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="outputs/reality_check/imagenet")
    args = parser.parse_args()

    with open(os.path.join(args.dir, "mac_fractions.json")) as f:
        macs = np.array(json.load(f))
    with open(os.path.join(args.dir, "heads_log.json")) as f:
        heads_log = json.load(f)
    with open(os.path.join(args.dir, "summary_clean.json")) as f:
        clean_sum = json.load(f)
    print(f"Exit 8 accuracy: held-out head-train {heads_log[-1]['held_out_accuracy']:.3f} -> "
          f"ImageNet val {clean_sum['accuracy_per_exit'][7]:.3f}\n")

    names = [n[:-4] for n in sorted(os.listdir(os.path.join(args.dir, "tables"))) if n.endswith(".npz")]
    data = {}
    for n in names:
        d = np.load(os.path.join(args.dir, "tables", f"{n}.npz"))
        perm = np.random.default_rng(0).permutation(len(d["labels"]))
        half = len(perm) // 2
        data[n] = {k: (d["scores"].astype(np.float32)[idx], d["preds"].astype(np.int64)[idx], d["labels"][idx])
                   for k, idx in [("cal", perm[:half]), ("eval", perm[half:])]}

    lam1 = float(LAMBDAS[ucb_index_fast(consistency_grid(*data["clean"]["cal"][:2]), EPS, DELTA)])
    print(f"{'domain':18s} {'M1 sav':>8s} {'M1 risk':>8s} {'M2 sav':>8s} {'M2 risk':>8s} "
          f"{'E1 share':>9s} {'acc 9':>7s} {'P(dis|9w)/P(dis|9r)':>20s}")
    for n in ["clean"] + [x for x in names if x != "clean"]:
        lam2 = float(LAMBDAS[ucb_index_fast(consistency_grid(*data[n]["cal"][:2]), EPS, DELTA)])
        r1 = eval_at(*data[n]["eval"], lam1, macs)
        r2 = eval_at(*data[n]["eval"], lam2, macs)
        print(f"{n:18s} {r1['savings']:8.4f} {r1['risk']:8.4f} {r2['savings']:8.4f} {r2['risk']:8.4f} "
              f"{r2['share_e1']:9.3f} {r2['acc9']:7.3f} {r2['dis_ratio']:20.2f}")


if __name__ == "__main__":
    main()
