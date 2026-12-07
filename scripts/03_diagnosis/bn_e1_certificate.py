# Effect of consistency vs harmful-disagreement (E1) certificates on BatchNorm adaptation.
# Reads BN-adapted logits cached by bn_vs_heads.py (seed 0, joint and joint_sd, split 0, severities 3 and 5).
# Usage: python scripts/03_diagnosis/bn_e1_certificate.py

import argparse
import glob
import os

import numpy as np
import pandas as pd

from eesavings.analysis import CIFAR_DIR, LAMBDAS, fractions_of, make_splits, ucb_index_fast
from eesavings.fys import softmax

EPS, DELTA = 0.05, 0.1


def eval_certificate(logits, labels, cal, ev, fr):
    preds = logits.argmax(axis=2)
    conf = softmax(logits, axis=-1).max(axis=2)
    running_max = np.maximum.accumulate(conf[:, :-1], axis=1)
    E = (running_max[None, :, :] <= LAMBDAS[:, None, None]).sum(axis=2) + 1
    pe = preds[np.arange(len(labels))[None, :], E - 1]
    dis = pe != preds[:, -1][None, :]
    right9 = preds[:, -1][None, :] == labels[None, :]
    losses = {"cons": dis.astype(np.float64), "e1": (dis & right9).astype(np.float64)}
    out = {}
    for name, loss in losses.items():
        k = ucb_index_fast(loss[:, cal], EPS, DELTA)
        ex = E[k, ev]
        out[name] = {
            "sav": float(1.0 - fr[ex - 1].mean()),
            "acc_sys": float((preds[ev, ex - 1] == labels[ev]).mean()),
            "acc9": float((preds[ev, -1] == labels[ev]).mean()),
            "cons": float(losses["cons"][k, ev].mean()),
            "E1": float(losses["e1"][k, ev].mean()),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="outputs/diagnosis/bn_vs_heads/cache_bn")
    parser.add_argument("--cifar-dir", default=CIFAR_DIR)
    parser.add_argument("--out", default="outputs/diagnosis/bn_e1.csv")
    args = parser.parse_args()

    _, cal, ev = make_splits(5)[0]
    rows = []
    for f in sorted(glob.glob(f"{args.cache_dir}/*_logits.npy")):
        base = os.path.basename(f).replace("_logits.npy", "")
        ds, rest = base.split("_", 1)
        regime, corr_sev = rest.split("_seed0_", 1)
        corr, sev = corr_sev.replace("_split0", "").rsplit("_sev", 1)
        sev = int(sev)
        preds_dir = f"{args.cifar_dir}/{ds}/{regime}/seed0/preds"
        labels = np.load(f"{preds_dir}/test_labels.npy")
        src = np.asarray(np.load(f"{preds_dir}/cifar_c/{corr}_logits.npy", mmap_mode="r")[sev - 1])
        bn = np.load(f)
        fr = fractions_of(ds)
        for tag, lg in [("source", src), ("bn", bn)]:
            res = eval_certificate(lg, labels, cal, ev, fr)
            for loss_name, vals in res.items():
                rows.append({"dataset": ds, "regime": regime, "corruption": corr, "severity": sev,
                             "adapt": tag, "loss": loss_name, **vals})

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby(["dataset", "severity", "loss", "adapt"])[["sav", "acc_sys", "acc9"]].mean().round(3).unstack("adapt").to_string())


if __name__ == "__main__":
    main()
