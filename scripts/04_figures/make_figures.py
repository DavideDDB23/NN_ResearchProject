"""Rigenera le tre figure in docs/figures usando soltanto le tabelle di results."""

import os

import matplotlib
# Il backend Agg permette di salvare i PNG anche senza un display.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from eesavings.analysis import DATASETS, EPS, REGIMES

OUT_DIR = "docs/figures"
# Le curve sono salvate ogni 100 input e disegnate ogni 500.
BLOCK = 100
STEP = 500
DATASET_TITLES = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
TEXT, TEXT2, GRID, AXIS, WASH = "#191919", "#666666", "#e6e6e6", "#999999", "#f2f2f2"

PLOT_RC = {
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.6, "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.titlecolor": TEXT, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round", "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
}

# Ogni metodo mantiene lo stesso nome e lo stesso colore in tutte le figure.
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


def title_above_legend(fig, legend, text):
    """Posiziona il titolo subito sopra la legenda, in coordinate relative alla figura."""
    # Il primo rendering serve a misurare l'altezza effettiva della legenda.
    fig.canvas.draw()
    legend_top = legend.get_window_extent().transformed(fig.transFigure.inverted()).y1
    fig.suptitle(text, y=legend_top + 0.01, va="bottom", fontsize=9.5)


def fig1_offline_savings(results):
    """Figura 1. Mostra i savings al variare della severity per ogni dataset e regime di training."""
    groups = ["dataset", "regime", "method", "severity"]
    # Si calcola la media dei savings su seed, corruption e split. A severity 0 i metodi coincidono sul clean.
    table = results[results.method != "head_adaptation"].groupby(groups).savings.mean().reset_index(name="value")
    clean = table[table.method == "clean"]
    # Il punto clean a severity 0 è la partenza comune: lo copio come prima riga di entrambe le curve.
    table = pd.concat([table[table.method != "clean"], clean.assign(method="clean_threshold"),
                       clean.assign(method="recalibrated_threshold")])
    table = table.sort_values(groups)

    # L'adaptation è disponibile su tre dei cinque split. Si misura il gain sui tre split comuni ai due metodi
    # e lo si somma alla media di recalibrated_threshold sui cinque split. Sul clean il gain è zero.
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
        # Nella griglia 2 × 4 ogni riga è un dataset e ogni colonna un regime di training.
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
        path = os.path.join(OUT_DIR, "fig1_savings_by_method.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


def fig2_consistency_decomposition(results):
    """Figura 2. Scompone il consistency risk dopo la ricalibrazione e mostra l'accuracy dell'exit 9."""
    # A severity 0 la threshold ricalibrata coincide con quella clean.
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
            # Le tre quote si calcolano come rapporti tra medie e si sommano fino a 1.
            bottom = np.zeros(len(group))
            for column, _, color in parts:
                share = (group[column] / group.risk).to_numpy()
                ax.bar(severities, share, width=0.62, bottom=bottom, color=color,
                       edgecolor="white", linewidth=1.2, zorder=2)
                bottom += share
            # Se il disagreement fosse indipendente dalla correttezza dell'exit 9, E1 / risk coinciderebbe con acc9.
            ax.plot(severities, group.acc9, color=TEXT, lw=1.3, zorder=3)
            ax.plot(severities, group.acc9, "o", color=TEXT, ms=4.2, mec="white", mew=1.0, zorder=4)
            # Il numero nella prima sezione della barra indica la quota di disagreement dannosi.
            for severity_value, e1_share in zip(severities, group.E1 / group.risk):
                ax.text(severity_value, e1_share / 2, f"{e1_share:.2f}".replace("0.", "."), ha="center", va="center",
                        fontsize=6.8, color="white", zorder=4)
            ax.set_xticks(severities, ["clean"] + [str(severity) for severity in severities[1:]])
            ax.set_xlabel("severity")
            ax.set_title(title, pad=4)
            ax.set_ylim(0, 1.0)
        axes[0].set_ylabel("share of the consistency risk")
        fig.subplots_adjust(wspace=0.08)
        handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in parts]
        handles.append(Line2D([], [], color=TEXT, lw=1.3, marker="o", ms=4.2, mec="white"))
        labels = [label for _, label, _ in parts] + [
            "accuracy of exit 9 (E1 share if disagreements were independent of it)"
        ]
        legend = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
                            frameon=False, columnspacing=1.6)
        title_above_legend(fig, legend, "Consistency risk at the λ of recalibrated_threshold, split into E1 + E2 + E3")
        path = os.path.join(OUT_DIR, "fig2_consistency_decomposition.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


def end_labels(ax, ends, min_gap):
    """Scrive i nomi delle curve a destra, distanziandoli di almeno min_gap per evitare sovrapposizioni."""
    # Ogni elemento di ends contiene la media sugli ultimi 10.000 input, il nome del metodo e il colore.
    ordered = sorted(ends)
    positions = [entry[0] for entry in ordered]
    for index in range(1, len(positions)):
        positions[index] = max(positions[index], positions[index - 1] + min_gap)
    # Dopo aver separato le label, si riporta il gruppo all'altezza media originale.
    shift = np.mean([entry[0] for entry in ordered]) - np.mean(positions)
    # La x è relativa all'asse (oltre 1 si è nel margine), la y è espressa nelle unità dei dati.
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    for (_, name, color), y_pos in zip(ordered, positions):
        ax.plot([1.02, 1.08], [y_pos + shift] * 2, transform=transform, color=color, lw=1.6, clip_on=False)
        ax.text(1.095, y_pos + shift, name, transform=transform, ha="left", va="center", fontsize=7.2, color=TEXT,
                clip_on=False)


def coarse(values):
    """Media cinque blocchi da 100 input alla volta, da (n_blocks,) a (n_blocks // 5,)."""
    return values.reshape(-1, STEP // BLOCK).mean(axis=1)


def fig3_online_step_shift():
    """Figura 3. Mostra il risk e i net savings medi prima e dopo lo shift a severity 3."""
    curves = pd.read_csv("results/online_curves.csv.gz")
    methods = ["clean_threshold", "recalibrated_threshold", "controller", "controller_cost_aware",
               "controller_maps_oracle"]
    # Distanza minima tra le label finali, tarata sulla scala y dei due dataset.
    label_gap = {"cifar10": 0.022, "cifar100": 0.0127}
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.0), sharex=True)
        for col_index, (dataset, title) in enumerate(DATASET_TITLES.items()):
            for row_index, metric in enumerate(["risk", "net"]):
                ax = axes[row_index, col_index]
                # La linea verticale segna lo shift dopo 10.000 input. La fascia evidenzia gli ultimi 10.000.
                ax.axvspan(30, 40, color=WASH, zorder=0, lw=0)
                ax.axvline(10, color=AXIS, lw=0.8, zorder=1)
                ends = []
                for method in methods:
                    curve = curves[(curves.dataset == dataset) & (curves.method == method)].sort_values("start")
                    # L'ascissa è il centro del blocco di 500 input, espresso in migliaia.
                    x_thousands = coarse(curve.start.to_numpy() + BLOCK / 2) / 1000
                    ax.plot(x_thousands, coarse(curve[metric].to_numpy()), color=METHOD_COLOR[method], zorder=2)
                    ends.append((curve[metric][curve.start >= 30000].mean(), method, METHOD_COLOR[method]))
                ax.set_xlim(0, 40)
                if row_index == 0:
                    # La x segue i dati, la y è relativa all'altezza del pannello.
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
        path = os.path.join(OUT_DIR, "fig3_online_step_shift.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


def main():
    """Crea la cartella di destinazione e salva le tre figure."""
    os.makedirs(OUT_DIR, exist_ok=True)
    results = pd.read_csv("results/offline.csv.gz")
    fig1_offline_savings(results)
    fig2_consistency_decomposition(results)
    fig3_online_step_shift()


if __name__ == "__main__":
    main()
