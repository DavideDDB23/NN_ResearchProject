# Print all consistency decomposition and certificate-distortion numbers in Sections 1-2 of the final report:
#   1. E1 harmful share, exit-9 accuracy, and median disagreement-rate ratio P(dis|exit 9 wrong) / P(dis|exit 9 right)
#   2. M1 consistency violations vs net accuracy gap G <= eps, and cost/benefit of recalibrating (M1 -> M2)
#   3. Regime frontier inversion on CIFAR-100 at severity 3 (certified M2 order vs matched-compute accuracy order)
#   4. BN vs head adaptation accuracy at M2 compute, head error-copying share, and E1 certificate penalty on BN
# Usage: python scripts/03_diagnosis/summarize_diagnosis.py

import argparse
import glob
import os

import numpy as np
import pandas as pd

from eesavings.data import CORRUPTIONS

EPS = 0.05
KEY = ["dataset", "regime", "seed", "corruption", "severity", "split"]


def parse_case(stem):
    corr = next(c for c in CORRUPTIONS if stem.endswith("_" + c))
    rest = stem[:-len(corr) - 1]
    ds = rest.split("_")[0]
    return ds, rest[len(ds) + 1:rest.rindex("_seed")], int(rest.rsplit("_seed", 1)[1]), corr


def load_curves(folder):
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "curves", "*.npz"))):
        case = parse_case(os.path.basename(f)[:-4])
        z = np.load(f)
        for i, (cfg, sev, split) in enumerate(zip(z["config"], z["severity"], z["split"])):
            out[case + (int(sev), int(split), str(cfg))] = {"cost": z["cost"][i], "acc": z["acc"][i]}
    return out


def acc_at_m2_compute(g, curves):
    keys = [tuple(r) for r in g[KEY].values]
    cfg = [curves[k + (g.config.iloc[0],)] for k in keys]
    m2 = [curves[k + ("m2",)] for k in keys]
    x0 = (1.0 - g.savings_m2).mean()

    def at(cs):
        cost, acc = np.mean([c["cost"] for c in cs], axis=0), np.mean([c["acc"] for c in cs], axis=0)
        return float(np.interp(x0, cost[::-1], acc[::-1]))

    return at(cfg) - at(m2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="outputs/diagnosis")
    args = parser.parse_args()

    # 1 & 2. Consistency risk decomposition
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{args.dir}/consistency/*.csv"))], ignore_index=True)
    df = df[np.isclose(df.eps, EPS)].copy()
    df["dataset"] = df.network.str.split("_").str[0]
    df["regime"] = df.network.str.replace(r"^cifar\d+_", "", regex=True).str.replace(r"_seed\d$", "", regex=True)

    m2 = df[df.method == "M2_cons"]
    dec = m2.groupby(["dataset", "severity"])[["cons", "E1", "E2", "E3", "G", "acc9"]].mean()
    dec["E1_share"] = dec.E1 / dec.cons
    dom = m2.groupby(["dataset", "network", "corruption", "severity"])[["E1", "E2", "E3", "acc9"]].mean().reset_index()
    dom["dis_ratio"] = ((dom.E2 + dom.E3) / (1.0 - dom.acc9)) / (dom.E1 / dom.acc9)
    dec["median_dis_ratio"] = dom.groupby(["dataset", "severity"]).dis_ratio.median()
    print("1. Consistency risk decomposition at M2 (eps = 0.05):")
    print(dec.round(3).to_string())

    m1 = df[df.method == "M1_cons"]
    m1_tab = m1.groupby(["dataset", "severity"]).agg(
        M1_cons_gt_eps=("cons", lambda x: (x > EPS).mean()),
        M1_G_le_eps=("G", lambda x: (x <= EPS).mean()),
        sav_M1=("sav", "mean"),
        G_M1=("G", "mean"),
    )
    m1_tab["sav_M2"] = m2.groupby(["dataset", "severity"]).sav.mean()
    m1_tab["G_M2"] = m2.groupby(["dataset", "severity"]).G.mean()
    m1_tab["recal_sav_cost"] = m1_tab.sav_M1 - m1_tab.sav_M2
    m1_tab["recal_acc_gain_pts"] = (m1_tab.G_M1 - m1_tab.G_M2) * 100
    print("\n2. M1 violations vs net accuracy gap G, and recalibration trade-off (severities 3 and 5):")
    print(m1_tab.loc[(slice(None), [3, 5]), :].round(3).to_string())

    # 3. Regime frontier inversion (CIFAR-100 severity 3)
    front = pd.read_csv(f"{args.dir}/frontier.csv")
    f100 = front[(front.dataset == "cifar100") & (front.severity == 3)]
    cols = [f"acc@{lv}" for lv in [0.1, 0.2, 0.3, 0.4, 0.5]]
    curve = f100.groupby("regime")[cols].mean()
    seeds = f100.groupby(["seed", "regime"])[cols].mean()
    cert = m2[(m2.dataset == "cifar100") & (m2.severity == 3)].groupby("regime")["sav"].mean()
    print("\n3. CIFAR-100 severity 3 regime frontier inversion:")
    print(pd.concat([cert.rename("M2_certified_sav"), curve], axis=1).round(3).to_string())
    for c in ["acc@0.1", "acc@0.2"]:
        order = list(curve[c].sort_values(ascending=False).index)
        same = all(list(seeds.loc[s][c].sort_values(ascending=False).index) == order for s in seeds.index.levels[0])
        print(f"   order at {c}: {order} (identical on all 3 seeds: {same})")

    # 4. BN vs head adaptation (2 nets/dataset, seed 0, split 0)
    bn_dir = f"{args.dir}/bn_vs_heads"
    runs = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{bn_dir}/runs/*.csv"))], ignore_index=True)
    heads = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{bn_dir}/heads/*.csv"))], ignore_index=True)
    curves = load_curves(bn_dir)
    base = runs[runs.config == "m2"][KEY + ["savings"]].rename(columns={"savings": "savings_m2"})
    runs = runs.merge(base, on=KEY)
    rows = []
    for (ds, sev, cfg), g in runs.groupby(["dataset", "severity", "config"]):
        rows.append({
            "dataset": ds, "severity": sev, "config": cfg,
            "savings": g.savings.mean(), "gain": (g.savings - g.savings_m2).mean(),
            "acc_system": g.acc_system.mean(), "acc_at_m2_compute_pts": acc_at_m2_compute(g, curves) * 100,
        })
    print("\n4. BN vs head adaptation (seed 0, joint & joint_sd, split 0):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    hg_h = heads[heads.config == "head_grid_n4000"].groupby(["dataset", "severity"])[
        ["new_agree", "new_agree_ref_wrong"]].mean()
    hg_h["share_copying_exit9_errors"] = hg_h.new_agree_ref_wrong / hg_h.new_agree
    print("\n   head_grid_n4000 share of newly gained agreements where exit 9 is wrong:")
    print(hg_h.round(3).to_string())

    bn_e1 = pd.read_csv(f"{args.dir}/bn_e1.csv")
    print("\n   Consistency vs E1 certificate on source vs BN:")
    print(bn_e1.groupby(["dataset", "severity", "loss", "adapt"])[["sav", "acc_sys"]].mean().round(3).unstack("adapt").to_string())


if __name__ == "__main__":
    main()
