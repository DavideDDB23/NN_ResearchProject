# Spike (throwaway): the same decomposition on the ImageNet logits released with Fast yet Safe (4 multi exit
# models, clean ImageNet val, 50,000 images, labels included). Cost proportional to the exit index, as in block 1.
# 20 random splits: 1,000 rows to calibrate lambda with UCB (WSR, delta 0.1), the other 49,000 to measure.
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/ddb/Desktop/NN_ResearchProject/src")
from eesavings.analysis import LAMBDAS, ucb_index_fast  # noqa: E402
from eesavings.data.fys_logits import read_img_cls_data  # noqa: E402

DATA = "/Users/ddb/Desktop/NN_ResearchProject/data/fys"
DELTA, N_CAL, N_SPLITS = 0.1, 1000, 20


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


rows = []
for model in ["msdnet", "l2wden", "dvit", "dynperc"]:
    logits, y = read_img_cls_data(DATA, model, "imagenet")
    n, L, _ = logits.shape
    preds = logits.argmax(axis=2)
    conf = np.empty((n, L), dtype=np.float32)
    for l in range(L):
        conf[:, l] = softmax(logits[:, l].astype(np.float32)).max(axis=1)
    del logits
    p9 = conf[:, -1]
    m = np.maximum.accumulate(conf[:, :L - 1], axis=1)
    E = (m[None, :, :] <= LAMBDAS[:, None, None]).sum(axis=2) + 1          # (K, N)
    pe = preds[np.arange(n)[None, :], E - 1]
    dis = pe != preds[:, -1][None, :]
    r9 = (preds[:, -1] == y)[None, :]
    re = pe == y[None, :]
    losses = {"cons": dis.astype(np.float64), "w": dis * p9[None, :], "e1": (dis & r9).astype(np.float64)}
    e2 = dis & re
    e3 = dis & ~r9 & ~re
    g = (~re).astype(np.float64) - (~r9).astype(np.float64)
    fr = np.arange(1, L + 1) / L
    rng = np.random.default_rng(0)
    for t in range(N_SPLITS):
        perm = rng.permutation(n)
        cal, ev = perm[:N_CAL], perm[N_CAL:]
        for eps in [0.05, 0.1]:
            for name, ls in losses.items():
                k = ucb_index_fast(ls[:, cal], eps, DELTA)
                rows.append({"model": model, "split": t, "eps": eps, "loss": name, "acc9": float(r9.mean()),
                             "p9": float(p9.mean()), "sav": float(1 - fr[E[k, ev] - 1].mean()),
                             "cons": float(dis[k, ev].mean()), "E1": float(losses["e1"][k, ev].mean()),
                             "E2": float(e2[k, ev].mean()), "E3": float(e3[k, ev].mean()),
                             "G": float(g[k, ev].mean())})
    print("done", model, L, flush=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "imagenet_spike.csv"), index=False)
pd.set_option("display.width", 200)
print(df.groupby(["model", "eps", "loss"])[["sav", "cons", "E1", "E2", "E3", "G", "acc9", "p9"]].mean()
      .round(3).to_string())
