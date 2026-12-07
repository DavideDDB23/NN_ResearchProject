# Accuracy-compute frontier of the four training regimes (interpolated at fixed savings levels 0.1..0.5).
# Used for Figure 3 (regime frontier inversion on CIFAR-100 at severity 3).
# Usage: python scripts/03_diagnosis/regime_frontier.py

import argparse
import os

import numpy as np
import pandas as pd

from eesavings.analysis import CIFAR_DIR, LAMBDAS, all_runs, fractions_of, load_labels, load_logits
from eesavings.data import CORRUPTIONS
from eesavings.fys import softmax

LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5]


def frontier(logits, labels, fr):
    preds = logits.argmax(axis=2)
    conf = softmax(logits, axis=-1).max(axis=2)
    running_max = np.maximum.accumulate(conf[:, :-1], axis=1)
    E = (running_max[None, :, :] <= LAMBDAS[:, None, None]).sum(axis=2) + 1
    pe = preds[np.arange(len(labels))[None, :], E - 1]
    acc = (pe == labels[None, :]).mean(axis=1)
    sav = 1.0 - fr[E - 1].mean(axis=1)
    order = np.argsort(sav)
    s, a = sav[order], acc[order]
    out = {f"acc@{lv}": float(np.interp(lv, s, a, left=np.nan, right=np.nan)) for lv in LEVELS}
    out["acc9"] = float((preds[:, -1] == labels).mean())
    out["max_sav"] = float(s.max())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar-dir", default=CIFAR_DIR)
    parser.add_argument("--out", default="outputs/diagnosis/frontier.csv")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    rows = []
    for ds, regime, seed in all_runs():
        labels = load_labels(ds, regime, seed, args.cifar_dir)
        fr = fractions_of(ds)
        rows.append({"dataset": ds, "regime": regime, "seed": f"seed{seed}", "corruption": "clean", "severity": 0,
                     **frontier(load_logits(ds, regime, seed, cifar_dir=args.cifar_dir), labels, fr)})
        for corr in CORRUPTIONS:
            for s in [3, 5]:
                rows.append({"dataset": ds, "regime": regime, "seed": f"seed{seed}", "corruption": corr, "severity": s,
                             **frontier(load_logits(ds, regime, seed, corr, s, args.cifar_dir), labels, fr)})
        print(f"done {ds}/{regime}/seed{seed}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"saved {args.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
