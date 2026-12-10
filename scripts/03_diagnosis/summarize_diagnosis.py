"""Riassume la diagnosi: decomposizione del consistency risk, costo della recalibration, inversione dei regimi e
`bn_adaptation` contro `head_adaptation`.

Legge `results/decomposition.csv.gz`, `results/frontier.csv`, `results/bn_heads.csv.gz` e `results/bn_curves.csv.gz`
e stampa le tabelle senza scrivere file.
"""

import numpy as np
import pandas as pd

from eesavings.analysis import EPS


# Media per dataset e severity delle colonne indicate.
def by_severity(table, columns):
    return table.groupby(["dataset", "severity"])[columns].mean()


# Stampa le quattro sezioni del summary della diagnosi.
def main():
    decomposition = pd.read_csv("results/decomposition.csv.gz")
    # Sul clean (severity 0) la threshold clean è anche quella di recalibrated_threshold, quindi entra nelle righe di
    # recalibrated_threshold.
    recalibrated = decomposition[decomposition.method != "clean_threshold"]
    clean_threshold = decomposition[decomposition.method == "clean_threshold"]
    clean_threshold = clean_threshold.assign(G=clean_threshold.E1 - clean_threshold.E2)

    # 1. Decomposizione media alla threshold di recalibrated_threshold e harmful share E1 / risk.
    table = by_severity(recalibrated, ["risk", "E1", "E2", "E3", "acc9"])
    table["E1_share"] = table.E1 / table.risk
    print(f"1. Consistency risk decomposition at recalibrated_threshold (eps = {EPS}):")
    print(table.round(3).to_string())

    # 2. clean_threshold viola spesso la consistency, ma il net accuracy gap G = E1 - E2 = acc9 - acc resta quasi
    # sempre entro EPS. I suoi savings mostrano il calo che avviene già alla threshold clean; ricalibrare
    # (recalibrated_threshold) toglie altri savings per poca accuracy. Le quote contano i casi (network, corruption,
    # split).
    recalibration_cost = clean_threshold.groupby(["dataset", "severity"]).agg(
        clean_threshold_risk_above_eps=("risk", lambda risk: (risk > EPS).mean()),
        clean_threshold_gap_within_eps=("G", lambda gap: (gap <= EPS).mean()))
    shifted = by_severity(recalibrated[recalibrated.severity > 0], ["savings", "acc"])
    kept = by_severity(clean_threshold, ["savings", "acc"])
    recalibration_cost["clean_threshold_savings"] = kept.savings
    recalibration_cost["savings_lost_by_recalibrating"] = kept.savings - shifted.savings
    recalibration_cost["accuracy_gained_by_recalibrating"] = shifted.acc - kept.acc
    print("\n2. Cost of recalibrating (recalibrated_threshold against clean_threshold):")
    print(recalibration_cost.round(3).to_string())

    # 3. CIFAR-100 a severity 3: savings certificati da recalibrated_threshold per regime accanto all'accuracy della
    # frontiera a savings fissi, e controllo che l'ordine dei regimi sia lo stesso su tutti i seed.
    front = pd.read_csv("results/frontier.csv")
    columns = [column for column in front.columns if column.startswith("acc@")]
    curve = front.groupby("regime")[columns].mean()
    by_seed = front.groupby(["seed", "regime"])[columns].mean()
    case = recalibrated[(recalibrated.dataset == "cifar100") & (recalibrated.severity == 3)]
    certified = case.groupby("regime").savings.mean()
    print("\n3. CIFAR-100 severity 3 regime frontier inversion:")
    print(pd.concat([certified.rename("recalibrated_certified_savings"), curve], axis=1).round(3).to_string())
    for column in ["acc@0.1", "acc@0.2"]:
        order = list(curve[column].sort_values(ascending=False).index)
        same_on_all_seeds = all(
            list(by_seed.loc[seed][column].sort_values(ascending=False).index) == order
            for seed in by_seed.index.levels[0]
        )
        print(f"   order at {column}: {order} (identical on all 3 seeds: {same_on_all_seeds})")

    # 4. bn_adaptation contro head_adaptation: savings certificati e accuracy di ogni configurazione al costo medio
    # certificato da recalibrated_threshold, letta sulla curva media accuracy-costo della configurazione.
    runs = pd.read_csv("results/bn_heads.csv.gz")
    curves = pd.read_csv("results/bn_curves.csv.gz")
    print("\n4. bn_adaptation vs head_adaptation (seed 0, joint & joint_sd, split 0):")
    for (dataset, severity), group in runs.groupby(["dataset", "severity"]):
        means = group.groupby("config")[["savings", "acc"]].mean()
        target_cost = 1.0 - means.loc["recalibrated_threshold", "savings"]
        for config, curve in curves[(curves.dataset == dataset) & (curves.severity == severity)].groupby("config"):
            # Le curve seguono LAMBDAS, quindi il costo cala lungo le righe: np.interp vuole ascisse crescenti.
            means.loc[config, "acc_at_recalibrated_cost"] = np.interp(target_cost, curve.cost.to_numpy()[::-1],
                                                            curve.acc.to_numpy()[::-1])
        reference = means.loc["recalibrated_threshold", "acc_at_recalibrated_cost"]
        means["gain_pts"] = 100 * (means.acc_at_recalibrated_cost - reference)
        print(f"   {dataset} severity {severity}:\n" + means.round(3).to_string())


if __name__ == "__main__":
    main()
