# Spike (throwaway): how many labels does the harmful-disagreement certificate (M2_e1) really need?
# e1 = 1[exit used != exit 9] * 1[exit 9 right] is 0 wherever the exit agrees with exit 9, whatever the label.
# The fixed sequence visits lambda from 1 down to the first failure, so the exact M2_e1 needs labels only for the
# calibration rows that disagree with exit 9 at some visited lambda. Count them (split 0, eps 0.05, severity 0/3/5).
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/ddb/Desktop/NN_ResearchProject/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eesavings.analysis import make_splits, ucb_index_fast  # noqa: E402
from eesavings.data.cifar import CORRUPTIONS  # noqa: E402
from spike_rw import domain_arrays  # noqa: E402

ROOT = "/Users/ddb/Desktop/NN_ResearchProject/outputs/cifar"
EPS, DELTA = 0.05, 0.1
_, cal, ev = make_splits(5)[0]
rows = []
for run in sorted(glob.glob(f"{ROOT}/cifar*/*/seed*")):
    ds, regime, seed = run.split(os.sep)[-3:]
    if regime == "backbone":
        continue
    p = f"{run}/preds"
    labels = np.load(f"{p}/test_labels.npy")
    domains = [("clean", 0, np.load(f"{p}/test_logits.npy"))]
    for corr in CORRUPTIONS:
        cl = np.load(f"{p}/cifar_c/{corr}_logits.npy", mmap_mode="r")
        for s in [3, 5]:
            domains.append((corr, s, np.asarray(cl[s - 1])))
    for corr, s, lg in domains:
        d = domain_arrays(lg, labels, 1.0)
        k = ucb_index_fast(d["e1"][:, cal], EPS, DELTA)
        visited = min(k + 1, len(d["e1"]) - 1)        # the first failing lambda is evaluated too
        need = (d["cons"][:visited + 1, :][:, cal] > 0).any(axis=0)
        rows.append({"dataset": ds, "regime": regime, "seed": seed, "corruption": corr, "severity": s,
                     "n_labels": int(need.sum()), "frac_labels": float(need.mean()),
                     "dis_at_k": float(d["cons"][k, cal].mean())})
    print("done", run, flush=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels_needed.csv"), index=False)
pd.set_option("display.width", 200)
print(df.groupby(["dataset", "severity"])[["n_labels", "frac_labels", "dis_at_k"]].agg(["mean", "max"]).round(3)
      .to_string())
