# Spike (throwaway): does agreement-on-the-line (Baek et al. 2022) hold across the exits of ONE multi exit network,
# so that the 9 exits act as a free ensemble for label-free estimates of accuracy under shift?
# ALine-S: fit probit(agr_OOD_ij) = a * probit(agr_ID_ij) + b over the 36 pairs of exits, then
# probit(acc_OOD_i) = a * probit(acc_ID_i) + b. Baselines: average confidence (AC), DoC, ATC (Garg et al. 2022).
# ID = clean test set (labels used only for ID accuracy), OOD = each corrupted domain (labels only to score).
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, "/Users/ddb/Desktop/NN_ResearchProject/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eesavings.data.cifar import CORRUPTIONS  # noqa: E402
from spike_rw import softmax  # noqa: E402

ROOT = "/Users/ddb/Desktop/NN_ResearchProject/outputs/cifar"
PAIRS = [(i, j) for i in range(9) for j in range(i + 1, 9)]


def probit(p):
    return norm.ppf(np.clip(p, 1e-4, 1 - 1e-4))


def stats(logits, labels):
    preds = logits.argmax(axis=2)
    conf = softmax(logits).max(axis=2)
    acc = (preds == labels[:, None]).mean(axis=0)
    agr = np.array([(preds[:, i] == preds[:, j]).mean() for i, j in PAIRS])
    return preds, conf, acc, agr


rows = []
for run in sorted(glob.glob(f"{ROOT}/cifar*/*/seed*")):
    ds, regime, seed = run.split(os.sep)[-3:]
    if regime == "backbone":
        continue
    p = f"{run}/preds"
    labels = np.load(f"{p}/test_labels.npy")
    _, conf_id, acc_id, agr_id = stats(np.load(f"{p}/test_logits.npy"), labels)
    # ATC thresholds per exit on ID: fraction of ID rows with conf > t equals ID accuracy
    t_atc = np.array([np.quantile(conf_id[:, l], 1 - acc_id[l]) for l in range(9)])
    for corr in CORRUPTIONS:
        cl = np.load(f"{p}/cifar_c/{corr}_logits.npy", mmap_mode="r")
        for s in [1, 2, 3, 4, 5]:
            _, conf, acc, agr = stats(np.asarray(cl[s - 1]), labels)
            a, b = np.polyfit(probit(agr_id), probit(agr), 1)
            est_aline = norm.cdf(a * probit(acc_id) + b)
            est_ac = conf.mean(axis=0)
            est_doc = acc_id - (conf_id.mean(axis=0) - conf.mean(axis=0))
            est_atc = (conf > t_atc[None, :]).mean(axis=0)
            r_lin = np.corrcoef(probit(agr_id), probit(agr))[0, 1]
            for l in range(9):
                rows.append({"dataset": ds, "regime": regime, "seed": seed, "corruption": corr, "severity": s,
                             "exit": l + 1, "acc": acc[l], "aline": est_aline[l], "ac": est_ac[l],
                             "doc": est_doc[l], "atc": est_atc[l], "r_probit_agr": r_lin})
    print("done", run, flush=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "aotl.csv"), index=False)
for m in ["aline", "ac", "doc", "atc"]:
    df[f"err_{m}"] = (df[m] - df.acc).abs()
pd.set_option("display.width", 200)
print("MAE of the estimate of exit 9 accuracy, by dataset and severity")
print(df[df.exit == 9].groupby(["dataset", "severity"])[[f"err_{m}" for m in ["aline", "ac", "doc", "atc"]]]
      .mean().round(3).to_string())
print("\nMAE over all exits")
print(df.groupby(["dataset"])[[f"err_{m}" for m in ["aline", "ac", "doc", "atc"]]].mean().round(3).to_string())
print("\nMedian probit correlation of agreements ID vs OOD:", df.r_probit_agr.median())
