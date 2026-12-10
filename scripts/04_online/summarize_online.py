"""Stampa i summary degli stream online e i confronti appaiati con bootstrap interval.

Legge `results/online_step.csv.gz` e `results/online_return.csv.gz` e non scrive file.
"""

import numpy as np
import pandas as pd

# Colonne che identificano un caso (network e domain).
CASE = ["dataset", "regime", "seed", "domain"]
BOOTSTRAP_SAMPLES = 2000


# Bootstrap interval al 95% della media di una tabella (network x domain): il resampling è su righe e colonne
# in modo indipendente.
def bootstrap_interval(table, samples=BOOTSTRAP_SAMPLES, seed=0):
    values = table.to_numpy()
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for sample in range(samples):
        rows = rng.integers(values.shape[0], size=values.shape[0])
        columns = rng.integers(values.shape[1], size=values.shape[1])
        # np.ix_ seleziona il sotto-blocco righe x colonne estratte, repetition comprese.
        means[sample] = np.mean(values[np.ix_(rows, columns)])
    return np.percentile(means, [2.5, 97.5])


# Per ogni confronto (metodo A, metodo B, window) stampa, per dataset e severity, la differenza media di net savings
# A - B sui casi, con bootstrap interval, la quota di casi (network, domain) con differenza positiva e la differenza
# media di risk.
def print_paired(table, comparisons):
    for method_a, method_b, window in comparisons:
        means = table[table.window == window].set_index(CASE + ["method"])[["net", "risk"]]
        difference = (means.xs(method_a, level="method") - means.xs(method_b, level="method")).reset_index()
        difference["network"] = difference.dataset + "/" + difference.regime + "/" + difference.seed.astype(str)
        difference["severity"] = difference.domain.str.split(":").str[1].astype(int)
        print(f"   {method_a} - {method_b}, window {window}:")
        for (dataset, severity), group in difference.groupby(["dataset", "severity"]):
            low, high = bootstrap_interval(group.pivot_table(index="network", columns="domain", values="net"))
            print(f"      {dataset:8s} sev {severity}: {group.net.mean():+.4f} [{low:+.4f}, {high:+.4f}] "
                  f"(pos {(group.net > 0).mean():.2f}, drisk {group.risk.mean():+.4f})")


# Stampa le due sezioni del summary online: step shift e return to clean.
def main():
    # 1. Step shift: medie per metodo e window di net savings e risk.
    step = pd.read_csv("results/online_step.csv.gz")
    step["severity"] = step.domain.str.split(":").str[1].astype(int)
    print("1. STEP SHIFT (24 networks, 15 corruptions, 10 repetitions):")
    windows = ["pre", "post_all", "post_last_10k"]
    for column in ["net", "risk"]:
        table = step.groupby(["dataset", "severity", "method", "window"])[column].mean().unstack("window")
        print(f"\n   {column}\n" + table[windows].round(4).to_string())

    # Net gain dell'adaptation su 30.000 input (pos = quota di casi in cui si ripaga) e in steady state, costo del
    # detector rispetto alla partenza oracle, regola statica cost-aware contro controller e contro adaptation.
    print("\n   Paired comparisons (95% two-way bootstrap over networks and corruptions):")
    print_paired(step, [("controller_maps_oracle", "controller", "post_all"),
                        ("controller_maps_oracle", "controller", "post_last_10k"),
                        ("controller_maps_detector", "controller_maps_oracle", "post_all"),
                        ("controller_cost_aware", "controller", "pre"),
                        ("controller_cost_aware", "controller", "post_last_10k"),
                        ("controller_cost_aware", "controller_maps_oracle", "post_all"),
                        ("controller_cost_aware", "controller_maps_oracle", "post_last_10k")])

    # Partenze del detector: prima dello shift sono false alarm, dall'input 25.000 il fit usa immagini del pool di
    # evaluation. I conteggi valgono per tutto lo stream e sono ripetuti in ogni window, quindi se ne legge una sola.
    detector = step[(step.method == "controller_maps_detector") & (step.window == "post_all")]
    print(f"\n   controller_maps_detector starts: {detector.starts.sum()}, of which {detector.early_starts.sum()} "
          f"before the shift (false alarms) and {detector.late_starts.sum()} from input 25,000 (fit on the "
          f"evaluation pool)")

    # 2. Return to clean: risk e net savings nei primi 5.000 input clean dopo il ritorno e su tutto lo stream.
    back = pd.read_csv("results/online_return.csv.gz")
    table = back.groupby(["dataset", "method", "window"])[["net", "risk"]].mean().unstack("window")
    print("\n2. RETURN TO CLEAN (seed 0, severity 3, 6 repetitions):\n" + table.round(4).to_string())


if __name__ == "__main__":
    main()
