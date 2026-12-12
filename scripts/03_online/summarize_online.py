"""Printa i risultati online e i confronti paired con intervalli bootstrap al 95%."""

import numpy as np
import pandas as pd

CASE = ["dataset", "regime", "seed", "domain", "severity"]
BOOTSTRAP_SAMPLES = 2000


def bootstrap_interval(table, samples=BOOTSTRAP_SAMPLES, seed=0):
    """Stima l'intervallo bootstrap della differenza media di net savings dalla tabella (reti, domini)."""
    values = table.to_numpy()
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for sample in range(samples):
        # Estraiamo con reinserimento le reti e le corruption separatamente, così i casi
        # che condividono la stessa rete o la stessa corruption restano raggruppati.
        rows = rng.integers(values.shape[0], size=values.shape[0])
        columns = rng.integers(values.shape[1], size=values.shape[1])
        # np.ix_ seleziona tutte le coppie di righe e colonne estratte, comprese le ripetizioni.
        means[sample] = np.mean(values[np.ix_(rows, columns)])
    return np.percentile(means, [2.5, 97.5])


def print_paired(table, comparisons):
    """Printa i confronti paired tra A e B a parità di rete, dominio e finestra temporale."""
    for method_a, method_b, window in comparisons:
        means = table[table.window == window].set_index(CASE + ["method"])[["net", "risk"]]
        # L'indice allinea le misure per rete e dominio prima di calcolare A − B.
        difference = (means.xs(method_a, level="method") - means.xs(method_b, level="method")).reset_index()
        print(f"   {method_a} - {method_b}, window {window}:")
        for (dataset, severity), group in difference.groupby(["dataset", "severity"]):
            # Il bootstrap riguarda i net savings. pos indica la quota di casi in cui A risparmia
            # più di B e drisk è la differenza media di risk.
            # Dentro il gruppo (dataset, severity) ogni colonna domain è una delle 15 corruption a quella severity.
            low, high = bootstrap_interval(group.pivot(index=["regime", "seed"], columns="domain", values="net"))
            print(f"      {dataset:8s} sev {severity}: {group.net.mean():+.4f} [{low:+.4f}, {high:+.4f}] "
                  f"(pos {(group.net > 0).mean():.2f}, drisk {group.risk.mean():+.4f})")


def main():
    """Printa le medie prima e dopo lo shift e le differenze tra i metodi."""
    results = pd.read_csv("results/online.csv.gz")
    results["severity"] = results.domain.str.split(":").str[1].astype(int)
    print("Step shift (24 networks, 15 corruptions, 10 repetitions):")
    windows = ["pre", "post_all", "post_last_10k"]
    for column in ["net", "risk"]:
        table = results.groupby(["dataset", "severity", "method", "window"])[column].mean().unstack("window")
        print(f"\n   {column}\n" + table[windows].round(4).to_string())

    print("\n   Paired comparisons (95% two-way bootstrap over networks and corruptions):")
    # post_all include il costo iniziale dell'adaptation. post_last_10k mostra il risultato a regime.
    print_paired(results, [("controller_maps_oracle", "controller", "post_all"),
                           ("controller_maps_oracle", "controller", "post_last_10k"),
                           ("controller_cost_aware", "controller", "pre"),
                           ("controller_cost_aware", "controller", "post_last_10k"),
                           ("controller_cost_aware", "controller_maps_oracle", "post_all"),
                           ("controller_cost_aware", "controller_maps_oracle", "post_last_10k")])


if __name__ == "__main__":
    main()
