"""Riassume i risultati offline: risk di `clean_threshold`, quota di savings clean che `recalibrated_threshold`
mantiene, scomposizione del consistency risk e costo della recalibration, recupero e payback di `head_adaptation`,
CIFAR-10.1 e controllo del certificate sul clean.

Legge `results/offline.csv.gz` e `results/cifar101.csv` e stampa le tabelle senza scrivere file.
"""

import numpy as np
import pandas as pd

from eesavings.analysis import DATASETS, EPS

# Colonne che identificano una riga di risultati, a parte il metodo.
KEYS = ["dataset", "regime", "seed", "corruption", "severity", "split"]


# Confidence interval bootstrap al 95% per mean(cube) / mean(clean). cube contiene i savings di recalibrated_threshold
# con shape (regimi, seed, corruption, split), clean quelli clean con shape (regimi, seed, split). I regimi restano
# fissi; corruption e split si ricampionano una volta per replica, uguali per tutte le network, e i seed si
# ricampionano dentro ogni regime.
def hierarchical_bootstrap(cube, clean, rng, n_boot=50000):
    n_regimes, n_seeds, n_corruptions, n_splits = cube.shape
    # Sampling with replacement per ogni replica bootstrap.
    corruption_draws = rng.integers(0, n_corruptions, size=(n_boot, n_corruptions))
    split_draws = rng.integers(0, n_splits, size=(n_boot, n_splits))
    seed_draws = rng.integers(0, n_seeds, size=(n_boot, n_regimes, n_seeds))
    regimes = np.arange(n_regimes)[:, None]
    ratios = np.empty(n_boot)
    for replica in range(n_boot):
        # Media di ogni network sulle corruption e sugli split estratti: shape (regimi, seed).
        shifted = cube[:, :, corruption_draws[replica]][:, :, :, split_draws[replica]].mean(axis=(2, 3))
        reference = clean[:, :, split_draws[replica]].mean(axis=2)
        # Seed estratti dentro ogni regime, poi somma su regimi e seed.
        seeds = seed_draws[replica]
        ratios[replica] = shifted[regimes, seeds].sum() / reference[regimes, seeds].sum()
    return np.percentile(ratios, [2.5, 97.5])


# Media per dataset e severity delle colonne indicate.
def by_severity(table, columns):
    return table.groupby(["dataset", "severity"])[columns].mean()


# Per severity >= 3, quota del calo (clean - recalibrated_threshold) che head_adaptation recupera sugli stessi split,
# per ogni network, corruption e severity. Esclude i casi con clean - recalibrated_threshold < min_drop, perché un
# denominatore piccolo renderebbe il ratio instabile.
# Per dataset e regime restituisce la mediana, la quota di casi che recupera almeno un quarto del calo e il numero
# di seed in cui quella quota arriva almeno a metà dei casi (il criterion di successo di head_adaptation).
def recovery_table(results, min_drop=0.01):
    run_keys = ["dataset", "regime", "seed", "split"]
    # Tiene le righe clean e recalibrated_threshold solo degli split in cui head_adaptation è stato eseguito (0..2).
    matched = results.merge(results[results.method == "head_adaptation"][run_keys].drop_duplicates(), on=run_keys)
    # Savings clean medi di ogni network e savings medi di recalibrated_threshold e head_adaptation per
    # (network, corruption, severity), con una colonna per metodo.
    clean_means = matched[matched.method == "clean"].groupby(["dataset", "regime", "seed"]).savings.mean()
    paired = matched[matched.method.isin(["recalibrated_threshold", "head_adaptation"])].groupby(
        ["dataset", "regime", "seed", "corruption", "severity", "method"]
    ).savings.mean().unstack("method").reset_index()
    paired["clean"] = [
        clean_means[dataset, regime, seed]
        for dataset, regime, seed in zip(paired.dataset, paired.regime, paired.seed)
    ]
    paired["drop"] = paired.clean - paired.recalibrated_threshold
    paired["recovery"] = np.where(paired["drop"] >= min_drop,
                                  (paired.head_adaptation - paired.recalibrated_threshold) / paired["drop"], np.nan)
    severe = paired[(paired.severity >= 3) & paired.recovery.notna()].assign(quarter=lambda d: d.recovery >= 0.25)
    table = severe.groupby(["dataset", "regime"]).agg(median=("recovery", "median"), share_quarter=("quarter", "mean"))
    share_by_seed = severe.groupby(["dataset", "regime", "seed"]).quarter.mean()
    table["seeds_passing"] = (share_by_seed >= 0.5).groupby(["dataset", "regime"]).sum()
    return table


# Stampa le otto tabelle del summary offline.
def main():
    results = pd.read_csv("results/offline.csv.gz")

    print("1. clean_threshold mean consistency risk by severity:")
    clean_threshold_rows = results[results.method == "clean_threshold"]
    print(clean_threshold_rows.groupby(["dataset", "severity"]).risk.mean().unstack().round(3).to_string())

    print("\n2. recalibrated_threshold share of clean savings retained (95% hierarchical bootstrap CI):")
    for dataset in DATASETS:
        subset = results[results.dataset == dataset]
        # Savings clean con una colonna per split; dopo sort_index le righe sono ordinate per (regime, seed),
        # quindi il reshape dà l'array (regimi, seed, split).
        clean_table = (
            subset[subset.method == "clean"]
            .set_index(["regime", "seed", "split"])
            .savings.unstack("split")
            .sort_index()
        )
        n_regimes = clean_table.index.get_level_values("regime").nunique()
        n_seeds = clean_table.index.get_level_values("seed").nunique()
        n_splits = clean_table.shape[1]
        clean_array = clean_table.to_numpy().reshape(n_regimes, n_seeds, n_splits)
        for severity in [3, 5]:
            # Savings di recalibrated_threshold come array (regimi, seed, corruption, split), con lo stesso ordinamento.
            shifted = subset[(subset.method == "recalibrated_threshold") & (subset.severity == severity)]
            n_corruptions = shifted.corruption.nunique()
            cube = shifted.set_index(["regime", "seed", "corruption", "split"]).savings.unstack("split").sort_index()
            cube_array = cube.to_numpy().reshape(n_regimes, n_seeds, n_corruptions, n_splits)
            # Stima puntuale: media dei savings di recalibrated_threshold diviso media dei savings clean, entrambe
            # sulle network.
            recalibrated_savings = shifted.groupby(["regime", "seed"]).savings.mean().mean()
            clean_savings = subset[subset.method == "clean"].groupby(["regime", "seed"]).savings.mean().mean()
            share = recalibrated_savings / clean_savings
            low, high = hierarchical_bootstrap(cube_array, clean_array, np.random.default_rng(0))
            print(f"   {dataset:8s} severity {severity}: recalibrated_threshold {recalibrated_savings:.3f} / clean "
                  f"{clean_savings:.3f} = {share:.3f} [{low:.3f}, {high:.3f}] ({share:.0%} [{low:.0%}, {high:.0%}])")

    # 3. Scomposizione media del risk alla threshold di recalibrated_threshold e harmful share E1 / risk. Sul clean
    # (severity 0) la threshold clean è anche quella ricalibrata, quindi entrano le righe clean.
    recalibrated = results[results.method.isin(["clean", "recalibrated_threshold"])]
    table = by_severity(recalibrated, ["risk", "E1", "E2", "E3", "acc9"])
    table["E1_share"] = table.E1 / table.risk
    print(f"\n3. Consistency risk decomposition at recalibrated_threshold (eps = {EPS}):")
    print(table.round(3).to_string())

    # 4. clean_threshold viola spesso la consistency, ma il net accuracy gap G = E1 - E2 = acc9 - acc resta quasi
    # sempre entro EPS. I suoi savings mostrano il calo che avviene già alla threshold clean; ricalibrare
    # (recalibrated_threshold) toglie altri savings per poca accuracy. Le quote contano i casi (network, corruption,
    # split).
    clean_threshold = clean_threshold_rows.assign(G=clean_threshold_rows.E1 - clean_threshold_rows.E2)
    recalibration_cost = clean_threshold.groupby(["dataset", "severity"]).agg(
        clean_threshold_risk_above_eps=("risk", lambda risk: (risk > EPS).mean()),
        clean_threshold_gap_within_eps=("G", lambda gap: (gap <= EPS).mean()))
    shifted = by_severity(recalibrated[recalibrated.severity > 0], ["savings", "acc"])
    kept = by_severity(clean_threshold, ["savings", "acc"])
    recalibration_cost["clean_threshold_savings"] = kept.savings
    recalibration_cost["savings_lost_by_recalibrating"] = kept.savings - shifted.savings
    recalibration_cost["accuracy_gained_by_recalibrating"] = shifted.acc - kept.acc
    print("\n4. Cost of recalibrating (recalibrated_threshold against clean_threshold):")
    print(recalibration_cost.round(3).to_string())

    print("\n5. head_adaptation recovery of the clean - recalibrated_threshold savings drop (severity >= 3): median,")
    print("   share of cases >= 0.25, seeds where that share is >= 0.5:")
    print(recovery_table(results).round(3).to_string())

    # 6. Payback a severity 3: costo medio dell'adaptation (fit più adapt_rows portate a exit 9, in forward della
    # ResNet-20 plain) diviso il guadagno medio di savings per input di head_adaptation su recalibrated_threshold,
    # sugli stessi casi (network, corruption, split).
    severity3 = results[results.severity == 3]
    paired = severity3[severity3.method == "head_adaptation"].merge(
        severity3[severity3.method == "recalibrated_threshold"], on=KEYS, suffixes=("", "_recalibrated"))
    payback = paired.groupby("dataset").agg(recalibrated_threshold=("savings_recalibrated", "mean"),
                                            head_adaptation=("savings", "mean"),
                                            adaptation_forwards=("adaptation_forwards", "mean"))
    payback["gain"] = payback.head_adaptation - payback.recalibrated_threshold
    payback["payback_inputs"] = payback.adaptation_forwards / payback.gain
    print("\n6. head_adaptation payback at severity 3 (12 networks x 15 corruptions x 3 splits per dataset):")
    print(payback.round(3).to_string())

    print("\n7. CIFAR-10.1 (natural shift, mean over the 12 CIFAR-10 networks):")
    natural = pd.read_csv("results/cifar101.csv").mean(numeric_only=True)
    print(f"   clean_threshold risk {natural.clean_threshold_risk:.3f}; recalibrated_threshold savings "
          f"{natural.recalibrated_shifted:.3f} / clean {natural.recalibrated_clean:.3f} = "
          f"{natural.recalibrated_shifted / natural.recalibrated_clean:.0%}; savings gained by the offline maps "
          f"{natural.maps_gain:.3f}")

    # 8. Controllo empirico del certificate sul clean: prove (24 network x 5 split) in cui il risk misurato sulle
    # 3.000 righe di evaluation supera EPS alla threshold certificata. Il certificate riguarda il risk sulla
    # popolazione, quindi questo conteggio è un controllo e non una verifica di DELTA.
    clean = results[results.method == "clean"]
    above = (clean.risk > EPS).groupby(clean.dataset).agg(above_eps="sum", trials="size")
    print("\n8. Certificate check on clean data: trials (12 networks x 5 splits) with evaluation risk above eps:")
    print(above.to_string())


if __name__ == "__main__":
    main()
