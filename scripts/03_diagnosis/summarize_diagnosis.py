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


def share_above_eps(values):
    return (values > EPS).mean()


def share_at_most_eps(values):
    return (values <= EPS).mean()


def parse_case(stem):
    corruption = next(name for name in CORRUPTIONS if stem.endswith("_" + name))
    rest = stem[:-len(corruption) - 1]
    dataset = rest.split("_")[0]
    regime = rest[len(dataset) + 1:rest.rindex("_seed")]
    seed = int(rest.rsplit("_seed", 1)[1])
    return dataset, regime, seed, corruption


def load_curves(folder):
    # Load per-case accuracy-cost curves exported by bn_vs_heads.py
    curves = {}
    for path in sorted(glob.glob(os.path.join(folder, "curves", "*.npz"))):
        case = parse_case(os.path.basename(path)[:-4])
        with np.load(path) as data:
            configs, severities, splits = data["config"], data["severity"], data["split"]
            costs, accs = data["cost"], data["acc"]
        for index, (config_name, severity, split) in enumerate(zip(configs, severities, splits)):
            curves[case + (int(severity), int(split), str(config_name))] = {
                "cost": costs[index],
                "acc": accs[index],
            }
    return curves


def acc_at_m2_compute(group, curves):
    # Accuracy gain over M2 at the same mean compute cost as M2's certified point (linear interpolation along lambda)
    keys = [tuple(row) for row in group[KEY].values]
    config_curves = [curves[key + (group.config.iloc[0],)] for key in keys]
    m2_curves = [curves[key + ("m2",)] for key in keys]
    target_cost = (1.0 - group.savings_m2).mean()

    def accuracy_at_cost(curve_list):
        cost = np.mean([curve["cost"] for curve in curve_list], axis=0)
        accuracy = np.mean([curve["acc"] for curve in curve_list], axis=0)
        return float(np.interp(target_cost, cost[::-1], accuracy[::-1]))

    return accuracy_at_cost(config_curves) - accuracy_at_cost(m2_curves)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="outputs/diagnosis")
    args = parser.parse_args()

    # 1 & 2. Consistency risk decomposition (M1_cons = clean threshold kept, M2_cons = target recalibrated)
    consistency = pd.concat(
        [pd.read_csv(path) for path in sorted(glob.glob(f"{args.dir}/consistency/*.csv"))],
        ignore_index=True,
    )
    consistency = consistency[np.isclose(consistency.eps, EPS)].copy()
    consistency["dataset"] = consistency.network.str.split("_").str[0]
    consistency["regime"] = (consistency.network.str.replace(r"^cifar\d+_", "", regex=True)
                             .str.replace(r"_seed\d$", "", regex=True))

    m2 = consistency[consistency.method == "M2_cons"]
    decomposition = m2.groupby(["dataset", "severity"])[["cons", "E1", "E2", "E3", "G", "acc9"]].mean()
    decomposition["E1_share"] = decomposition.E1 / decomposition.cons
    # Disagreement-rate ratio P(dis | exit 9 wrong) / P(dis | exit 9 right): > 1 means disagreements concentrate
    # on exit-9 errors, keeping the E1 share below the exit-9 accuracy base rate.
    by_domain = (
        m2.groupby(["dataset", "network", "corruption", "severity"])[["E1", "E2", "E3", "acc9"]]
        .mean()
        .reset_index()
    )
    by_domain["dis_ratio"] = ((by_domain.E2 + by_domain.E3) / (1.0 - by_domain.acc9)) / (by_domain.E1 / by_domain.acc9)
    decomposition["median_dis_ratio"] = by_domain.groupby(["dataset", "severity"]).dis_ratio.median()
    print("1. Consistency risk decomposition at M2 (eps = 0.05):")
    print(decomposition.round(3).to_string())

    m1 = consistency[consistency.method == "M1_cons"]
    m1_table = m1.groupby(["dataset", "severity"]).agg(
        M1_cons_gt_eps=("cons", share_above_eps),
        M1_G_le_eps=("G", share_at_most_eps),
        sav_M1=("sav", "mean"),
        G_M1=("G", "mean"),
    )
    m1_table["sav_M2"] = m2.groupby(["dataset", "severity"]).sav.mean()
    m1_table["G_M2"] = m2.groupby(["dataset", "severity"]).G.mean()
    m1_table["recal_sav_cost"] = m1_table.sav_M1 - m1_table.sav_M2
    m1_table["recal_acc_gain_pts"] = (m1_table.G_M1 - m1_table.G_M2) * 100
    print("\n2. M1 violations vs net accuracy gap G, and recalibration trade-off (severities 3 and 5):")
    print(m1_table.loc[(slice(None), [3, 5]), :].round(3).to_string())

    # 3. Regime frontier inversion (CIFAR-100 severity 3)
    front = pd.read_csv(f"{args.dir}/frontier.csv")
    cifar100_sev3 = front[(front.dataset == "cifar100") & (front.severity == 3)]
    columns = [f"acc@{level}" for level in [0.1, 0.2, 0.3, 0.4, 0.5]]
    curve = cifar100_sev3.groupby("regime")[columns].mean()
    by_seed = cifar100_sev3.groupby(["seed", "regime"])[columns].mean()
    certified = m2[(m2.dataset == "cifar100") & (m2.severity == 3)].groupby("regime")["sav"].mean()
    print("\n3. CIFAR-100 severity 3 regime frontier inversion:")
    print(pd.concat([certified.rename("M2_certified_sav"), curve], axis=1).round(3).to_string())
    for column in ["acc@0.1", "acc@0.2"]:
        order = list(curve[column].sort_values(ascending=False).index)
        same_on_all_seeds = all(
            list(by_seed.loc[seed][column].sort_values(ascending=False).index) == order
            for seed in by_seed.index.levels[0]
        )
        print(f"   order at {column}: {order} (identical on all 3 seeds: {same_on_all_seeds})")

    # 4. BN vs head adaptation (2 nets/dataset, seed 0, split 0)
    bn_dir = f"{args.dir}/bn_vs_heads"
    runs = pd.concat([pd.read_csv(path) for path in sorted(glob.glob(f"{bn_dir}/runs/*.csv"))], ignore_index=True)
    heads = pd.concat([pd.read_csv(path) for path in sorted(glob.glob(f"{bn_dir}/heads/*.csv"))], ignore_index=True)
    curves = load_curves(bn_dir)
    baseline = runs[runs.config == "m2"][KEY + ["savings"]].rename(columns={"savings": "savings_m2"})
    runs = runs.merge(baseline, on=KEY)
    rows = []
    for (dataset, severity, config_name), group in runs.groupby(["dataset", "severity", "config"]):
        rows.append({
            "dataset": dataset,
            "severity": severity,
            "config": config_name,
            "savings": group.savings.mean(),
            "gain": (group.savings - group.savings_m2).mean(),
            "acc_system": group.acc_system.mean(),
            "acc_at_m2_compute_pts": acc_at_m2_compute(group, curves) * 100,
        })
    print("\n4. BN vs head adaptation (seed 0, joint & joint_sd, split 0):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    head_grid = heads[heads.config == "head_grid_n4000"].groupby(["dataset", "severity"])[
        ["new_agree", "new_agree_ref_wrong"]
    ].mean()
    head_grid["share_copying_exit9_errors"] = head_grid.new_agree_ref_wrong / head_grid.new_agree
    print("\n   head_grid_n4000 share of newly gained agreements where exit 9 is wrong:")
    print(head_grid.round(3).to_string())

    bn_e1 = pd.read_csv(f"{args.dir}/bn_e1.csv")
    print("\n   Consistency vs E1 certificate on source vs BN:")
    bn_e1_summary = bn_e1.groupby(["dataset", "severity", "loss", "adapt"])[["sav", "acc_sys"]].mean()
    print(bn_e1_summary.round(3).unstack("adapt").to_string())


if __name__ == "__main__":
    main()
