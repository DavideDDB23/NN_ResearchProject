"""Rigenera le tre figure di `docs/figures/` dalle tabelle di `results/`.

Figura 1: savings offline per severity. Figura 2: scomposizione del consistency risk alla threshold di
recalibrated_threshold. Figura 3: stream online con shift a gradino. Ogni metodo compare con il suo nome nel codice,
una breve descrizione e lo stesso colore in tutte le figure.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from eesavings.analysis import DATASETS, EPS, REGIMES

# Le curve online sono salvate a blocchi di BLOCK input (come in run_online.py) e disegnate a step di STEP input.
BLOCK = 100
STEP = 500
DATASET_TITLES = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
# Colori di testo, testo secondario, grid, assi e sfondo della zona evidenziata.
TEXT, TEXT2, GRID, AXIS, WASH = "#191919", "#666666", "#e6e6e6", "#999999", "#f2f2f2"

# Stile matplotlib comune alle tre figure.
PLOT_RC = {
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.6, "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.titlecolor": TEXT, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round", "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
}

# Colore fisso di ogni metodo, uguale in tutte le figure; i colori che compaiono nella stessa figura restano
# distinguibili anche con daltonismo. La label di legenda è il nome del metodo nel codice seguito da cosa fa.
METHOD_COLOR = {"clean_threshold": "#ec4647", "recalibrated_threshold": "#008a17", "head_adaptation": "#6a4ce2",
                "controller": "#257de0", "controller_cost_aware": "#f2a600", "controller_maps_oracle": "#00b894"}
METHOD_LABEL = {
    "clean_threshold": "clean_threshold: clean λ kept under shift",
    "recalibrated_threshold": "recalibrated_threshold: λ recalibrated on the shifted data",
    "head_adaptation": "head_adaptation: heads 1-8 adapted, then λ recalibrated",
    "controller": "controller: λ updated online from 5% audits",
    "controller_cost_aware": "controller_cost_aware: controller with cost-aware exit scores",
    "controller_maps_oracle": "controller_maps_oracle: controller + logit maps fitted from the shift",
}


# Scrive il titolo della figura subito sopra la legenda, che sta in cima alla figura.
def title_above_legend(fig, legend, text):
    # Il draw fissa la posizione della legenda; la sua estensione si converte in coordinate della figura.
    fig.canvas.draw()
    legend_top = legend.get_window_extent().transformed(fig.transFigure.inverted()).y1
    fig.suptitle(text, y=legend_top + 0.01, va="bottom", fontsize=9.5)


# Figura 1: savings offline al variare della severity per clean_threshold, recalibrated_threshold e head_adaptation,
# un pannello per dataset e regime.
# La severity 0 è il clean; ogni punto è la media sulle 15 corruption standard, sugli split e sulle network.
def fig1_offline_savings(out_dir):
    results = pd.read_csv("results/offline.csv.gz")
    groups = ["dataset", "regime", "method", "severity"]
    # Ogni network ha lo stesso numero di righe per severity, quindi la media sulle righe è la media delle network.
    # Il punto clean (severity 0) è lo stesso per clean_threshold e recalibrated_threshold.
    table = results[results.method != "head_adaptation"].groupby(groups).savings.mean().reset_index(name="value")
    clean = table[table.method == "clean"]
    table = pd.concat([table[table.method != "clean"], clean.assign(method="clean_threshold"),
                       clean.assign(method="recalibrated_threshold")])
    table = table.sort_values(groups)

    # head_adaptation si disegna come la media di recalibrated_threshold sui 5 split più il guadagno appaiato
    # head_adaptation - recalibrated_threshold sulle righe dove head_adaptation esiste (3 split). A severity 0 il
    # guadagno manca e vale 0, quindi la curva parte dal punto clean.
    key = ["dataset", "regime", "seed", "corruption", "severity", "split"]
    adapted = results[results.method == "head_adaptation"].set_index(key).savings
    recalibrated = results[results.method == "recalibrated_threshold"].set_index(key).savings
    gain = (adapted - recalibrated.reindex(adapted.index)).reset_index(name="gain").groupby(
        ["dataset", "regime", "severity"]
    ).gain.mean().reset_index()
    adapted_curve = table[table.method == "recalibrated_threshold"].merge(gain, on=["dataset", "regime", "severity"],
                                                                          how="left")
    adapted_curve["value"] = adapted_curve.value + adapted_curve.gain.fillna(0.0)
    table = pd.concat([table, adapted_curve.drop(columns="gain").assign(method="head_adaptation")], ignore_index=True)

    methods = ["clean_threshold", "recalibrated_threshold", "head_adaptation"]
    with plt.rc_context(PLOT_RC):
        # Grid 2 x 4: righe = dataset, colonne = regimi di training; asse y condiviso per riga.
        fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True, sharey="row")
        for row_index, dataset in enumerate(DATASETS):
            for col_index, regime in enumerate(REGIMES):
                ax = axes[row_index, col_index]
                for method in methods:
                    subset = table[(table.dataset == dataset) & (table.regime == regime) & (table.method == method)]
                    ax.plot(subset.severity, subset.value, color=METHOD_COLOR[method], marker="o", ms=4.2,
                            mec="white", mew=1.0)
                ax.axhline(0, color=AXIS, lw=0.8)
                ax.set_title(f"{DATASET_TITLES[dataset]} · {regime}", pad=4)
                if col_index == 0:
                    ax.set_ylabel(f"savings at ε = {EPS}")
                if row_index == 1:
                    ax.set_xlabel("severity (0 = clean)")
        fig.tight_layout()
        handles = [Line2D([], [], color=METHOD_COLOR[method], marker="o", ms=4.2, mec="white") for method in methods]
        legend = fig.legend(handles, [METHOD_LABEL[method] for method in methods], loc="lower center",
                            bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, columnspacing=2.4)
        title_above_legend(fig, legend, f"Offline savings at ε = {EPS} under shift (max softmax score, mean over the "
                                        "15 CIFAR-C corruptions)")
        path = os.path.join(out_dir, "fig1_savings_by_method.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


# Figura 2: share E1, E2 ed E3 del consistency risk realizzato alla threshold di recalibrated_threshold (stacked bar
# che sommano a 1) per severity, con l'accuracy di exit 9 sovrapposta come linea.
def fig2_consistency_decomposition(out_dir):
    results = pd.read_csv("results/offline.csv.gz")
    # Sul clean (severity 0) la threshold clean è anche quella di recalibrated_threshold, quindi entrano le righe clean.
    recalibrated = results[results.method.isin(["clean", "recalibrated_threshold"])]
    summary = recalibrated.groupby(["dataset", "severity"])[["risk", "E1", "E2", "E3", "acc9"]].mean().reset_index()
    parts = [
        ("E1", "E1: early exit wrong, exit 9 right (harmful)", "#257de0"),
        ("E2", "E2: early exit right, exit 9 wrong", "#f47230"),
        ("E3", "E3: both wrong, different classes", "#00b894"),
    ]
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
        for ax, (dataset, title) in zip(axes, DATASET_TITLES.items()):
            group = summary[summary.dataset == dataset].sort_values("severity")
            severities = group.severity.to_numpy()
            # Stacked bar: ogni componente parte dalla somma di quelle precedenti.
            bottom = np.zeros(len(group))
            for column, _, color in parts:
                share = (group[column] / group.risk).to_numpy()
                ax.bar(severities, share, width=0.62, bottom=bottom, color=color,
                       edgecolor="white", linewidth=1.2, zorder=2)
                bottom += share
            ax.plot(severities, group.acc9, color=TEXT, lw=1.3, zorder=3)
            ax.plot(severities, group.acc9, "o", color=TEXT, ms=4.2, mec="white", mew=1.0, zorder=4)
            # Valore della quota E1 scritto al centro della sua barra, senza lo zero iniziale (".62").
            for severity_value, e1_share in zip(severities, group.E1 / group.risk):
                ax.text(severity_value, e1_share / 2, f"{e1_share:.2f}".replace("0.", "."), ha="center", va="center",
                        fontsize=6.8, color="white", zorder=4)
            # La prima severity è 0, etichettata come clean.
            ax.set_xticks(severities, ["clean"] + [str(severity) for severity in severities[1:]])
            ax.set_xlabel("severity")
            ax.set_title(title, pad=4)
            ax.set_ylim(0, 1.0)
        axes[0].set_ylabel("share of the consistency risk")
        fig.subplots_adjust(wspace=0.08)
        # Se i disagreement fossero indipendenti dalla correttezza di exit 9, la share E1 sarebbe pari ad acc9.
        handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in parts]
        handles.append(Line2D([], [], color=TEXT, lw=1.3, marker="o", ms=4.2, mec="white"))
        labels = [label for _, label, _ in parts] + [
            "accuracy of exit 9 (E1 share if disagreements were independent of it)"
        ]
        legend = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
                            frameon=False, columnspacing=1.6)
        title_above_legend(fig, legend, "Consistency risk at the λ of recalibrated_threshold, split into E1 + E2 + E3")
        path = os.path.join(out_dir, "fig2_consistency_decomposition.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


# Scrive nel margine destro il nome di ogni curva, con un trattino del suo colore. ends contiene tuple
# (y, nome, colore); le label sono ordinate per y e distanziate di almeno min_gap (in coordinate dei dati) per non
# sovrapporsi.
def end_labels(ax, ends, min_gap):
    ordered = sorted(ends)
    positions = [entry[0] for entry in ordered]
    for index in range(1, len(positions)):
        positions[index] = max(positions[index], positions[index - 1] + min_gap)
    # Ricentra la pila di label distanziate sulla media delle y originali.
    shift = np.mean([entry[0] for entry in ordered]) - np.mean(positions)
    # x in coordinate dell'asse (oltre 1 = fuori dal pannello, a destra), y in coordinate dei dati.
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    for (_, name, color), y_pos in zip(ordered, positions):
        ax.plot([1.02, 1.08], [y_pos + shift] * 2, transform=transform, color=color, lw=1.6, clip_on=False)
        ax.text(1.095, y_pos + shift, name, transform=transform, ha="left", va="center", fontsize=7.2, color=TEXT,
                clip_on=False)


# Media i valori a blocchi di BLOCK input su intervalli da STEP input: (n_blocks,) -> (n_blocks // 5,).
def coarse(values):
    return values.reshape(-1, STEP // BLOCK).mean(axis=1)


# Figura 3: stream online a severity 3 (10.000 input clean, poi 30.000 shiftati), medie su network e corruption.
# Colonne = dataset; in alto il consistency risk, in basso i net savings, con il nome di ogni metodo a destra
# all'altezza della sua media sugli ultimi 10.000 input (zona evidenziata).
def fig3_online_step_shift(out_dir):
    curves = pd.read_csv("results/online_curves.csv.gz")
    methods = ["clean_threshold", "recalibrated_threshold", "controller", "controller_cost_aware",
               "controller_maps_oracle"]
    label_gap = {"cifar10": 0.022, "cifar100": 0.0127}
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.0), sharex=True)
        for col_index, (dataset, title) in enumerate(DATASET_TITLES.items()):
            for row_index, metric in enumerate(["risk", "net"]):
                ax = axes[row_index, col_index]
                ax.axvspan(30, 40, color=WASH, zorder=0, lw=0)
                ax.axvline(10, color=AXIS, lw=0.8, zorder=1)
                ends = []
                for method in methods:
                    curve = curves[(curves.dataset == dataset) & (curves.method == method)].sort_values("start")
                    # Ascissa in migliaia di input, al centro di ogni intervallo da STEP input.
                    x_thousands = coarse(curve.start.to_numpy() + BLOCK / 2) / 1000
                    ax.plot(x_thousands, coarse(curve[metric].to_numpy()), color=METHOD_COLOR[method], zorder=2)
                    ends.append((curve[metric][curve.start >= 30000].mean(), method, METHOD_COLOR[method]))
                ax.set_xlim(0, 40)
                if row_index == 0:
                    # x in coordinate dei dati, y in coordinate dell'asse (0 in basso, 1 in alto).
                    transform = blended_transform_factory(ax.transData, ax.transAxes)
                    ax.text(10.4, 0.985, "shift", transform=transform, ha="left", va="top", fontsize=7, color=TEXT2)
                    ax.text(30.4, 0.985, "last 10,000", transform=transform, ha="left", va="top", fontsize=6.8,
                            color=TEXT2)
                    ax.axhline(EPS, color=TEXT2, lw=0.9, ls=(0, (4, 3)), zorder=1)
                    ax.text(0.3, EPS, f"ε = {EPS}", ha="left", va="bottom", fontsize=7, color=TEXT2)
                    ax.set_ylim(0.02, 0.125)
                    ax.set_title(title, pad=4)
                    ax.set_ylabel("consistency risk")
                else:
                    end_labels(ax, ends, label_gap[dataset])
                    ax.set_ylabel("net savings")
                    ax.set_xlabel("inputs of the stream (thousands)")
        fig.subplots_adjust(top=0.87, wspace=1.05, hspace=0.14)
        handles = [Line2D([], [], color=METHOD_COLOR[method], lw=1.6) for method in methods]
        legend = fig.legend(handles, [METHOD_LABEL[method] for method in methods], loc="lower center",
                            bbox_to_anchor=(0.5, 0.915), ncol=2, frameon=False, handlelength=2.6, columnspacing=1.6)
        title_above_legend(fig, legend, "Online stream at severity 3: 10,000 clean inputs, then 30,000 shifted "
                                        "(mean over networks and corruptions)")
        path = os.path.join(out_dir, "fig3_online_step_shift.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


# Genera le tre figure nella cartella --out-dir.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="docs/figures")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fig1_offline_savings(args.out_dir)
    fig2_consistency_decomposition(args.out_dir)
    fig3_online_step_shift(args.out_dir)


if __name__ == "__main__":
    main()
