# Spike (throwaway): does the consistency certificate penalize an adaptation that improves accuracy?
# BN-adapted logits from pilot B2 (cache_bn: seed 0, joint and joint_sd, both datasets, 15 corruptions,
# severity 3 and 5, split 0; BN statistics from adapt[:4000] of split 0, logits on all 10,000 test rows).
# For source logits and BN-adapted logits, on the cal / eval rows of split 0: lambda with UCB for the consistency
# loss and for the labelled harmful-disagreement loss e1, then savings, accuracy of the system, accuracy of exit 9.
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/ddb/Desktop/NN_ResearchProject/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eesavings.analysis import make_splits, ucb_index_fast  # noqa: E402
from eesavings.savings import RESNET20_EXIT_MACS, RESNET20_FULL_MACS  # noqa: E402
from spike_rw import domain_arrays  # noqa: E402

CACHE = "/Users/ddb/Desktop/NN_ResearchProject/outputs/fable_review/pilots/B2_adattamento/cache_bn"
ROOT = "/Users/ddb/Desktop/NN_ResearchProject/outputs/cifar"
EPS, DELTA = 0.05, 0.1
_, cal, ev = make_splits(5)[0]
rows = []
for f in sorted(glob.glob(f"{CACHE}/*_logits.npy")):
    base = os.path.basename(f).replace("_logits.npy", "")
    ds, rest = base.split("_", 1)
    regime = "joint_sd" if rest.startswith("joint_sd") else "joint"
    corr_sev = rest[len(regime) + len("_seed0_"):].replace("_split0", "")
    corr, sev = corr_sev.rsplit("_sev", 1)
    sev = int(sev)
    preds_dir = f"{ROOT}/{ds}/{regime}/seed0/preds"
    labels = np.load(f"{preds_dir}/test_labels.npy")
    src = np.asarray(np.load(f"{preds_dir}/cifar_c/{corr}_logits.npy", mmap_mode="r")[sev - 1])
    bn = np.load(f)
    fr = RESNET20_EXIT_MACS[ds] / RESNET20_FULL_MACS[ds]
    for tag, lg in [("source", src), ("bn", bn)]:
        d = domain_arrays(lg, labels, 1.0)
        right_e = None
        for loss in ["cons", "e1"]:
            k = ucb_index_fast(d[loss][:, cal], EPS, DELTA)
            E = d["E"][k, ev]
            preds = lg.argmax(axis=2)
            pe = preds[ev, E - 1]
            acc_sys = float((pe == labels[ev]).mean())
            acc9 = float((preds[ev, -1] == labels[ev]).mean())
            rows.append({"dataset": ds, "regime": regime, "corruption": corr, "severity": sev, "adapt": tag,
                         "loss": loss, "sav": float(1 - fr[E - 1].mean()), "acc_sys": acc_sys, "acc9": acc9,
                         "cons": float(d["cons"][k, ev].mean()), "E1": float(d["e1"][k, ev].mean())})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bn_spike.csv"), index=False)
pd.set_option("display.width", 200)
g = df.groupby(["dataset", "severity", "loss", "adapt"])[["sav", "acc_sys", "acc9", "cons", "E1"]].mean().round(3)
print(g.unstack("adapt").to_string())
