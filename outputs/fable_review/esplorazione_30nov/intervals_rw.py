# Key numbers of the spike with 95% intervals: two-way bootstrap over networks and corruptions (splits averaged
# inside each cell, as in scripts/6_block3_review/intervals.py). Also the "law": E1 share and tax against the
# error rate of exit 9 across domains.
import glob
import sys

import numpy as np
import pandas as pd

D = "/Users/ddb/Desktop/NN_ResearchProject/outputs/esplorazione_30nov_runs"
which = sys.argv[1] if len(sys.argv) > 1 else "out"
df = pd.concat([pd.read_csv(f) for f in glob.glob(f"{D}/{which}/*.csv")], ignore_index=True)
df = df[df.eps == 0.05].copy()
df["dataset"] = df.network.str.split("_").str[0]
EPS = 0.05
rng = np.random.default_rng(0)


def boot(cell, stat, B=2000):
    # cell: DataFrame with columns network, corruption and the values; stat(cell) -> float
    nets = cell.network.unique()
    corrs = cell.corruption.unique()
    by = {(n, c): g for (n, c), g in cell.groupby(["network", "corruption"])}
    vals = []
    for _ in range(B):
        ns = rng.choice(nets, len(nets))
        cs = rng.choice(corrs, len(corrs))
        parts = [by[(n, c)] for n in ns for c in cs if (n, c) in by]
        vals.append(stat(pd.concat(parts)))
    return stat(cell), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


out = []
for ds in ["cifar10", "cifar100"]:
    for sev in [3, 5]:
        m2 = df[(df.dataset == ds) & (df.severity == sev) & (df.method == "M2_cons")]
        out.append((ds, sev, "E1 share of consistency risk at M2_cons",
                    *boot(m2, lambda x: x.E1.mean() / x.cons.mean())))
        m1 = df[(df.dataset == ds) & (df.severity == sev) & (df.method == "M1_cons")]
        out.append((ds, sev, "M1_cons: share of cases with cons > eps", *boot(m1, lambda x: (x.cons > EPS).mean())))
        out.append((ds, sev, "M1_cons: share of cases with G > eps", *boot(m1, lambda x: (x.G > EPS).mean())))
        out.append((ds, sev, "M1_cons: share of cases with E1 > eps", *boot(m1, lambda x: (x.E1 > EPS).mean())))
        out.append((ds, sev, "M1_cons: mean accuracy gap G", *boot(m1, lambda x: x.G.mean())))
        both = df[(df.dataset == ds) & (df.severity == sev) & (df.method.isin(["M1_cons", "M2_cons", "M2_e1",
                                                                                "M2_w"]))]
        piv = both.pivot_table(index=["network", "corruption", "split"], columns="method", values="sav").reset_index()
        out.append((ds, sev, "savings M1_cons - M2_cons", *boot(piv, lambda x: (x.M1_cons - x.M2_cons).mean())))
        out.append((ds, sev, "tax: savings M2_e1 - M2_cons", *boot(piv, lambda x: (x.M2_e1 - x.M2_cons).mean())))
        out.append((ds, sev, "share of tax recovered by M2_w",
                    *boot(piv, lambda x: (x.M2_w - x.M2_cons).mean() / (x.M2_e1 - x.M2_cons).mean())))
res = pd.DataFrame(out, columns=["dataset", "severity", "quantity", "estimate", "lo95", "hi95"])
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)
print(res.round(3).to_string(index=False))

# law: across (network, corruption, severity) domains, E1 share at M2_cons and tax vs error rate of exit 9
m2 = df[df.method == "M2_cons"].groupby(["dataset", "network", "corruption", "severity"]).agg(
    E1=("E1", "mean"), cons=("cons", "mean"), acc9=("acc9", "first"), sav=("sav", "mean")).reset_index()
e1 = df[df.method == "M2_e1"].groupby(["dataset", "network", "corruption", "severity"]).sav.mean().rename("sav_e1")
m2 = m2.join(e1, on=["dataset", "network", "corruption", "severity"])
m2["share"] = m2.E1 / m2.cons
m2["err9"] = 1 - m2.acc9
m2["tax"] = m2.sav_e1 - m2.sav
for ds, g in m2.groupby("dataset"):
    for y in ["share", "tax", "sav"]:
        r = np.corrcoef(g.err9, g[y])[0, 1]
        b, a = np.polyfit(g.err9, g[y], 1)
        print(f"{ds}: corr(err9, {y}) = {r:.3f}; {y} ~ {a:.3f} + {b:.3f} * err9 (n = {len(g)})")
