"""Riassume le misure offline leggendo soltanto le tabelle nella cartella results."""

import numpy as np
import pandas as pd

from eesavings.analysis import DATASETS, EPS

KEYS = ["dataset", "regime", "seed", "corruption", "severity", "split"]


def hierarchical_bootstrap(cube, clean, rng, n_boot=50000):
    """Stima con il bootstrap l'intervallo al 95% della quota di savings clean mantenuta dopo la ricalibrazione."""
    # cube ha shape (regimi, seed, corruption, split), clean ha shape (regimi, seed, split).
    n_regimes, n_seeds, n_corruptions, n_splits = cube.shape
    # A ogni replica si estraggono con reinserimento le corruption e gli split,
    # condivisi tra tutte le reti. I seed si estraggono separatamente per ciascun regime.
    corruption_draws = rng.integers(0, n_corruptions, size=(n_boot, n_corruptions))
    split_draws = rng.integers(0, n_splits, size=(n_boot, n_splits))
    seed_draws = rng.integers(0, n_seeds, size=(n_boot, n_regimes, n_seeds))
    regimes = np.arange(n_regimes)[:, None]
    ratios = np.empty(n_boot)
    for replica in range(n_boot):
        # Le medie sui campioni estratti restituiscono due matrici di shape (regimi, seed).
        shifted = cube[:, :, corruption_draws[replica]][:, :, :, split_draws[replica]].mean(axis=(2, 3))
        reference = clean[:, :, split_draws[replica]].mean(axis=2)
        seeds = seed_draws[replica]
        # shifted[regimes, seeds] seleziona, per ogni regime, i seed estratti in questa replica.
        ratios[replica] = shifted[regimes, seeds].sum() / reference[regimes, seeds].sum()
    return np.percentile(ratios, [2.5, 97.5])


def by_severity(table, columns):
    """Calcola le medie per dataset e severity."""
    return table.groupby(["dataset", "severity"])[columns].mean()


def recovery_table(results, min_drop=0.01):
    """Misura quanto del calo dei savings recuperiamo con la head adaptation, dopo la media sui tre split."""
    run_keys = ["dataset", "regime", "seed", "split"]
    # Il confronto usa solo i tre split in cui è stata eseguita la head adaptation.
    splits = results.loc[results.method == "head_adaptation", run_keys].drop_duplicates()
    matched = results.merge(splits, on=run_keys)
    network = ["dataset", "regime", "seed"]
    clean = matched[matched.method == "clean"].groupby(network).savings.mean()
    shifted = matched[matched.method.isin(["recalibrated_threshold", "head_adaptation"])]
    # La media sugli split produce una riga per (rete, corruption, severity) e una colonna per metodo.
    paired = shifted.pivot_table(index=network + ["corruption", "severity"], columns="method",
                                 values="savings").reset_index()
    paired = paired.merge(clean.rename("clean"), on=network)
    paired["drop"] = paired.clean - paired.recalibrated_threshold
    # A severity 3–5 richiediamo un calo di almeno un punto percentuale per evitare rapporti instabili.
    severe = paired[(paired.severity >= 3) & (paired["drop"] >= min_drop)].copy()
    severe["recovery"] = (severe.head_adaptation - severe.recalibrated_threshold) / severe["drop"]
    severe["quarter"] = severe.recovery >= 0.25
    table = severe.groupby(["dataset", "regime"]).agg(median=("recovery", "median"), share_quarter=("quarter", "mean"))
    # Per ciascun seed si verifica se almeno metà dei casi recupera un quarto del calo.
    share_by_seed = severe.groupby(["dataset", "regime", "seed"]).quarter.mean()
    table["seeds_passing"] = (share_by_seed >= 0.5).groupby(["dataset", "regime"]).sum()
    return table


def main():
    """Printa i risultati offline, compresi CIFAR-10.1 e il controllo sui dati clean."""
    results = pd.read_csv("results/offline.csv.gz")

    print("1. clean_threshold mean consistency risk by severity:")
    clean_threshold_rows = results[results.method == "clean_threshold"]
    print(clean_threshold_rows.groupby(["dataset", "severity"]).risk.mean().unstack().round(3).to_string())

    print("\n2. recalibrated_threshold share of clean savings retained (95% hierarchical bootstrap CI):")
    for dataset in DATASETS:
        subset = results[results.dataset == dataset]
        # Ordinare per regime e seed garantisce che le reti corrispondano nelle due tabelle.
        clean_table = (
            subset[subset.method == "clean"]
            .set_index(["regime", "seed", "split"])
            .savings.unstack("split")
            .sort_index()
        )
        n_regimes = clean_table.index.get_level_values("regime").nunique()
        n_seeds = clean_table.index.get_level_values("seed").nunique()
        n_splits = clean_table.shape[1]
        # Con gli split in colonna si passa da (reti, split) a (regimi, seed, split).
        clean_array = clean_table.to_numpy().reshape(n_regimes, n_seeds, n_splits)
        clean_savings = clean_array.mean()
        for severity in [3, 5]:
            shifted = subset[(subset.method == "recalibrated_threshold") & (subset.severity == severity)]
            n_corruptions = shifted.corruption.nunique()
            cube = shifted.set_index(["regime", "seed", "corruption", "split"]).savings.unstack("split").sort_index()
            cube_array = cube.to_numpy().reshape(n_regimes, n_seeds, n_corruptions, n_splits)
            recalibrated_savings = cube_array.mean()
            # Si dividono le medie sui due domini. Ogni rete ha lo stesso peso.
            share = recalibrated_savings / clean_savings
            low, high = hierarchical_bootstrap(cube_array, clean_array, np.random.default_rng(0))
            print(f"   {dataset:8s} severity {severity}: recalibrated_threshold {recalibrated_savings:.3f} / clean "
                  f"{clean_savings:.3f} = {share:.3f} [{low:.3f}, {high:.3f}] ({share:.0%} [{low:.0%}, {high:.0%}])")

    # La severity 0 indica il test clean. La quota di E1 è il rapporto tra la frequenza media di E1 e il risk medio.
    recalibrated = results[results.method.isin(["clean", "recalibrated_threshold"])]
    table = by_severity(recalibrated, ["risk", "E1", "E2", "E3", "acc9"])
    table["E1_share"] = table.E1 / table.risk
    print(f"\n3. Consistency risk decomposition at recalibrated_threshold (eps = {EPS}):")
    print(table.round(3).to_string())

    # G misura il calo di accuracy rispetto all'exit 9. E3 non lo modifica.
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

    # I due metodi si confrontano sulle stesse combinazioni di rete, corruption e split.
    severity3 = results[results.severity == 3]
    paired = severity3[severity3.method == "head_adaptation"].merge(
        severity3[severity3.method == "recalibrated_threshold"], on=KEYS, suffixes=("", "_recalibrated"))
    payback = paired.groupby("dataset").agg(recalibrated_threshold=("savings_recalibrated", "mean"),
                                            head_adaptation=("savings", "mean"),
                                            adaptation_forwards=("adaptation_forwards", "mean"))
    payback["gain"] = payback.head_adaptation - payback.recalibrated_threshold
    # Con un gain medio costante, il payback è il costo iniziale diviso per il gain per input.
    # Se il gain è nullo o negativo, il costo non si recupera mai (inf).
    payback["payback_inputs"] = (payback.adaptation_forwards / payback.gain).where(payback.gain > 0, np.inf)
    print("\n6. head_adaptation payback at severity 3 (12 networks x 15 corruptions x 3 splits per dataset):")
    print(payback.round(3).to_string())

    print("\n7. CIFAR-10.1 (natural shift, mean over the 12 CIFAR-10 networks):")
    natural = pd.read_csv("results/cifar101.csv").mean(numeric_only=True)
    print(f"   clean_threshold risk {natural.clean_threshold_risk:.3f}; recalibrated_threshold savings "
          f"{natural.recalibrated_shifted:.3f} / clean {natural.recalibrated_clean:.3f} = "
          f"{natural.recalibrated_shifted / natural.recalibrated_clean:.0%}; savings gained by the offline maps "
          f"{natural.maps_gain:.3f}")

    clean = results[results.method == "clean"]
    # Il risk empirico può superare EPS per variabilità campionaria. Questo conteggio
    # non misura direttamente la probabilità di fallimento della garanzia sulla popolazione.
    above = (clean.risk > EPS).groupby(clean.dataset).agg(above_eps="sum", trials="size")
    print("\n8. Certificate check on clean data: trials (12 networks x 5 splits) with evaluation risk above eps:")
    print(above.to_string())


if __name__ == "__main__":
    main()
