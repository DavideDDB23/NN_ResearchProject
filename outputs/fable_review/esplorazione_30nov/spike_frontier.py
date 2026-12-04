# Spike (throwaway): accuracy-compute frontier of every network, clean and shifted, to compare training regimes at
# matched compute instead of at matched consistency risk. For each domain, sweep lambda over the grid on all 10,000
# rows: savings and system accuracy; then system accuracy interpolated at fixed savings levels.
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/ddb/Desktop/NN_ResearchProject/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eesavings.data.cifar import CORRUPTIONS  # noqa: E402
from eesavings.savings import RESNET20_EXIT_MACS, RESNET20_FULL_MACS  # noqa: E402
from spike_rw import exits_all_lambdas, softmax  # noqa: E402

ROOT = "/Users/ddb/Desktop/NN_ResearchProject/outputs/cifar"
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5]


def frontier(logits, labels, fr):
    preds = logits.argmax(axis=2)
    conf = softmax(logits).max(axis=2)
    E = exits_all_lambdas(conf)
    n = len(labels)
    pe = preds[np.arange(n)[None, :], E - 1]
    acc = (pe == labels[None, :]).mean(axis=1)
    sav = 1 - fr[E - 1].mean(axis=1)
    order = np.argsort(sav)
    s, a = sav[order], acc[order]
    # upper envelope is not needed: lambda is one-dimensional; interpolate accuracy at the savings levels
    out = {f"acc@{lv}": float(np.interp(lv, s, a, left=np.nan, right=np.nan)) for lv in LEVELS}
    out["acc9"] = float((preds[:, -1] == labels).mean())
    out["max_sav"] = float(s.max())
    return out


rows = []
for run in sorted(glob.glob(f"{ROOT}/cifar*/*/seed*")):
    ds, regime, seed = run.split(os.sep)[-3:]
    if regime == "backbone":
        continue
    p = f"{run}/preds"
    labels = np.load(f"{p}/test_labels.npy")
    fr = RESNET20_EXIT_MACS[ds] / RESNET20_FULL_MACS[ds]
    rows.append({"dataset": ds, "regime": regime, "seed": seed, "corruption": "clean", "severity": 0,
                 **frontier(np.load(f"{p}/test_logits.npy"), labels, fr)})
    for corr in CORRUPTIONS:
        cl = np.load(f"{p}/cifar_c/{corr}_logits.npy", mmap_mode="r")
        for s in [3, 5]:
            rows.append({"dataset": ds, "regime": regime, "seed": seed, "corruption": corr, "severity": s,
                         **frontier(np.asarray(cl[s - 1]), labels, fr)})
    print("done", run, flush=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontier.csv"), index=False)
pd.set_option("display.width", 200)
print(df.groupby(["dataset", "severity", "regime"])[["acc9", "max_sav"] + [f"acc@{lv}" for lv in LEVELS]]
      .mean().round(3).to_string())
