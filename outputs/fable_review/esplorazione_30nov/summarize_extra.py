# Summary of the spike: consistency tax and weighted risks, 24 networks, eps = 0.05 unless given.
import glob
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
EPS = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
files = sorted(glob.glob("/Users/ddb/Desktop/NN_ResearchProject/outputs/esplorazione_30nov_runs/out_extra/*.csv"))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df[df.eps == EPS].copy()
df["dataset"] = df.network.str.split("_").str[0]
df["regime"] = df.network.str.replace(r"^cifar\d+_", "", regex=True).str.replace(r"_seed\d$", "", regex=True)
print(f"{df.network.nunique()} networks, eps {EPS}\n")

# 1) savings by method and severity (mean over networks, corruptions, splits)
sav = df.groupby(["dataset", "method", "severity"]).sav.mean().unstack(2).round(3)
print("SAVINGS\n", sav.to_string(), "\n")

# 2) share of clean savings left at each severity for the M2 methods (clean of the same loss)
clean = df[(df.severity == 0)].groupby(["dataset", "method"]).sav.mean()
m2 = df[df.method.str.startswith("M2")].groupby(["dataset", "method", "severity"]).sav.mean()
share = (m2 / clean.reindex(m2.index.droplevel(2)).values).unstack(2).round(3)
print("SHARE OF CLEAN SAVINGS LEFT (M2 methods, each against its own clean)\n", share.to_string(), "\n")
share_c = (m2 / clean.xs("M2_cons", level=1).reindex(m2.index.get_level_values(0)).values).unstack(2).round(3)
print("SAVINGS RELATIVE TO CLEAN M2_cons\n", share_c.to_string(), "\n")

# 3) decomposition of the consistency risk at M2_cons and M1_cons
for meth in ["M2_cons", "M1_cons"]:
    g = df[df.method == meth].groupby(["dataset", "severity"])[["cons", "E1", "E2", "E3", "G", "acc9", "p9"]].mean()
    g["E1_share"] = g.E1 / g.cons
    print(f"DECOMPOSITION at {meth}\n", g.round(3).to_string(), "\n")

# 4) violation rates: E1 > eps, G > eps, cons > eps, by method and severity
for col in ["E1", "G", "cons"]:
    v = (df[col] > EPS).groupby([df.dataset, df.method, df.severity]).mean().unstack(2).round(3)
    print(f"RATE {col} > eps\n", v.to_string(), "\n")

# 5) tax recovered by the label-free weighted risks: (M2_x - M2_cons) / (M2_e1 - M2_cons), at severity >= 3
piv = df[df.method.str.startswith("M2")].pivot_table(index=["network", "corruption", "severity", "split"],
                                                     columns="method", values="sav").reset_index()
piv["dataset"] = piv.network.str.split("_").str[0]
for s_lo in [1, 3, 5]:
    sub = piv[piv.severity >= s_lo] if s_lo < 5 else piv[piv.severity == 5]
    for ds, g in sub.groupby("dataset"):
        tax = (g.M2_e1 - g.M2_cons).mean()
        print(f"{ds} sev>={s_lo}: tax (e1 - cons) {tax:.3f}; w recovers {(g.M2_w - g.M2_cons).mean():.3f} "
              f"({(g.M2_w - g.M2_cons).mean() / tax:.0%}); wT recovers {(g.M2_wT - g.M2_cons).mean():.3f} "
              f"({(g.M2_wT - g.M2_cons).mean() / tax:.0%})")
print()

# 6) by regime at severity 3 and 5: savings M2_cons, M2_e1, M1_cons and G of M1
for s in [3, 5]:
    g = df[df.severity == s].pivot_table(index=["dataset", "regime"], columns="method", values="sav", aggfunc="mean")
    gg = df[(df.severity == s) & (df.method == "M1_cons")].groupby(["dataset", "regime"])[["G", "E1", "cons"]].mean()
    vv = df[(df.severity == s) & (df.method == "M1_cons")].assign(vG=lambda x: x.G > EPS,
                                                                    vE1=lambda x: x.E1 > EPS).groupby(
        ["dataset", "regime"])[["vG", "vE1"]].mean()
    print(f"SEVERITY {s} by regime\n",
          pd.concat([g[["M2_cons", "M2_w", "M2_wT", "M2_e1", "M1_cons"]], gg.add_prefix("M1_"),
                     vv.add_prefix("M1_")], axis=1).round(3).to_string(), "\n")

# 7) overconfidence of exit 9 by severity
oc = df[df.method == "M2_cons"].groupby(["dataset", "severity"])[["acc9", "p9"]].mean()
oc["gap"] = oc.p9 - oc.acc9
print("EXIT 9: accuracy vs mean confidence\n", oc.round(3).to_string())
