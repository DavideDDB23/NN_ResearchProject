"""Riassume i risultati offline: risk di `clean_threshold`, quota di savings clean che `recalibrated_threshold`
mantiene, recupero di `head_adaptation`, payback, CIFAR-10.1 e controllo del certificate sul clean.

Legge `results/offline.csv.gz`, `results/payback.csv` e `results/cifar101.csv` e stampa le tabelle senza scrivere file.
"""

import numpy as np
import pandas as pd

from eesavings.analysis import DATASETS, DELTA, EPS


# Confidence interval bootstrap al 95% per mean(cube) / mean(clean). cube contiene i savings di recalibrated_threshold
# con shape (regimi, seed, corruption, split), clean quelli clean con shape (regimi, seed, split). I regimi restano
# fissi, corruption e split resampled sono condivisi da tutte le network e il resampling dei seed avviene dentro ogni
# regime.
def hierarchical_bootstrap(cube, clean, rng, n_boot=50000):
    n_regimes, n_seeds, n_corruptions, n_splits = cube.shape
    # Sampling with replacement per ogni replica bootstrap.
    corruption_draws = rng.integers(0, n_corruptions, size=(n_boot, n_corruptions))
    split_draws = rng.integers(0, n_splits, size=(n_boot, n_splits))
    seed_draws = rng.integers(0, n_seeds, size=(n_boot, n_regimes, n_seeds))

    # Le repliche si elaborano a blocchi, per limitare la memoria usata dalle einsum.
    ratios = np.empty(n_boot, dtype=np.float64)
    chunk_size = 5000
    regime_index = np.arange(n_regimes)[None, :, None]
    for start in range(0, n_boot, chunk_size):
        end = min(start + chunk_size, n_boot)
        batch_size = end - start
        split_batch = split_draws[start:end]
        corruption_batch = corruption_draws[start:end]
        seed_batch = seed_draws[start:end]
        # Il sampling diventa un weight: ogni split (o corruption) pesa quante volte è stato estratto, diviso
        # per il numero di draw. La weighted mean equivale alla media sul sample resampled.
        split_weights = np.zeros((batch_size, n_splits), dtype=np.float64)
        np.add.at(split_weights, (np.arange(batch_size)[:, None], split_batch), 1.0 / n_splits)
        corruption_weights = np.zeros((batch_size, n_corruptions), dtype=np.float64)
        np.add.at(corruption_weights, (np.arange(batch_size)[:, None], corruption_batch), 1.0 / n_corruptions)
        # Media resampled di ogni network: numeratore e denominatore con shape (replica, regime, seed).
        numerator_per_network = np.einsum("rscp,bc,bp->brs", cube, corruption_weights, split_weights)
        denominator_per_network = np.einsum("rsp,bp->brs", clean, split_weights)
        # Seed resampled dentro ogni regime: (replica, regime, seed estratto), poi somma su regimi e seed.
        batch_index = np.arange(batch_size)[:, None, None]
        numerator = numerator_per_network[batch_index, regime_index, seed_batch].sum(axis=(1, 2))
        denominator = denominator_per_network[batch_index, regime_index, seed_batch].sum(axis=(1, 2))
        ratios[start:end] = numerator / denominator
    return np.percentile(ratios, [2.5, 97.5])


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


# Stampa le sei tabelle del summary offline.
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

    print("\n3. head_adaptation recovery of the clean - recalibrated_threshold savings drop (severity >= 3): median,")
    print("   share of cases >= 0.25, seeds where that share is >= 0.5:")
    print(recovery_table(results).round(3).to_string())

    print("\n4. head_adaptation payback at severity 3:")
    payback = pd.read_csv("results/payback.csv")[["dataset", "recalibrated_threshold", "head_adaptation", "gain",
                                                  "payback_inputs"]]
    print(payback.round(3).to_string(index=False))

    print("\n5. CIFAR-10.1 (natural shift, mean over the 12 CIFAR-10 networks):")
    natural = pd.read_csv("results/cifar101.csv").mean(numeric_only=True)
    print(f"   clean_threshold risk {natural.clean_threshold_risk:.3f}; recalibrated_threshold savings "
          f"{natural.recalibrated_shifted:.3f} / clean {natural.recalibrated_clean:.3f} = "
          f"{natural.recalibrated_shifted / natural.recalibrated_clean:.0%}; savings gained by the offline maps "
          f"{natural.maps_gain:.3f}")

    # Controllo del certificate sulle nostre reti: sul clean, quota delle prove (24 reti x 5 split) in cui il risk
    # di evaluation alla threshold certificata supera EPS; con DELTA = 0.1 ci si aspetta al massimo circa il 10%.
    clean = results[results.method == "clean"]
    above = clean.risk > EPS
    shares = above.groupby(clean.dataset).mean()
    print(f"\n6. Certificate check on clean data (share of the 24 networks x 5 splits with risk above eps, "
          f"delta = {DELTA}):")
    print(f"   cifar10 {shares['cifar10']:.1%}, cifar100 {shares['cifar100']:.1%}, all {above.mean():.1%} of "
          f"{len(above)} trials")


if __name__ == "__main__":
    main()
