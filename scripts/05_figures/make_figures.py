"""Rigenera le sei figure di `docs/figures/` dalle tabelle di `results/`.

Scrive le figure da `fig1_savings_by_method.png` a `fig6_online_return_to_clean.png`.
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
DATASET_TITLES = [("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100")]
# Colori delle serie, poi colori di testo, testo secondario, grid, assi e sfondo delle zone evidenziate.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, AXIS, WASH = "#191919", "#666666", "#e6e6e6", "#999999", "#f2f2f2"

# Stile matplotlib comune alle figure 2-6 (la figura 1 imposta lo stile da sola).
PLOT_RC = {
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.6, "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.titlecolor": TEXT, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "lines.dash_capstyle": "round", "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
}

# Colore, label di legenda e tratteggio fissi per ogni metodo online, uguali in tutte le figure.
METHOD_COLOR = {"controller": PALETTE[0], "controller_maps_oracle": PALETTE[1],
                "controller_maps_detector": PALETTE[2], "controller_cost_aware": PALETTE[3],
                "clean_threshold": PALETTE[4], "recalibrated_threshold": PALETTE[5]}
METHOD_LABEL = {
    "clean_threshold": "clean_threshold  clean threshold kept",
    "recalibrated_threshold": "recalibrated_threshold  recalibrated offline on each domain",
    "controller": "controller  online controller with 5% audits",
    "controller_cost_aware": "controller_cost_aware  controller + cost-aware exit rule",
    "controller_maps_oracle": "controller_maps_oracle  controller + logit maps from the shift",
    "controller_maps_detector": "controller_maps_detector  logit maps from the detector, with guard",
}
DASHED = {"controller_maps_detector": (0, (3.2, 2.2))}


# Chiave di ordinamento: il primo elemento della tupla, cioè la y della label.
def first_item(entry):
    return entry[0]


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

    labels = {
        "clean_threshold": "clean_threshold  clean λ kept (its risk is often above ε)",
        "recalibrated_threshold": "recalibrated_threshold  λ recalibrated on the shifted data",
        "head_adaptation": "head_adaptation  heads adapted, then λ recalibrated (paired gain on 3 of the 5 splits)",
    }
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    text_color, muted_color, grid_color = "#1f1f1e", "#6b6a64", "#e5e4df"
    # Grid 2 x 4: righe = dataset, colonne = regimi di training; asse y condiviso per riga.
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True, sharey="row")
    for row_index, dataset in enumerate(DATASETS):
        for col_index, regime in enumerate(REGIMES):
            ax = axes[row_index, col_index]
            ax.grid(axis="y", color=grid_color, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(muted_color)
            ax.tick_params(colors=muted_color, labelsize=8)
            for method_index, method in enumerate(["clean_threshold", "recalibrated_threshold", "head_adaptation"]):
                subset = table[(table.dataset == dataset) & (table.regime == regime) & (table.method == method)]
                ax.plot(subset.severity, subset.value, color=colors[method_index], lw=2, marker="o", ms=4,
                        label=labels[method])
            ax.axhline(0, color=muted_color, lw=0.8)
            ax.set_title(f"{dict(DATASET_TITLES)[dataset]} · {regime}", fontsize=9, color=text_color)
            if col_index == 0:
                ax.set_ylabel(f"savings at ε = {EPS}", fontsize=8, color=text_color)
            if row_index == 1:
                ax.set_xlabel("severity (0 = clean)", fontsize=8, color=text_color)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Savings at ε = {EPS} under shift, max softmax score (mean over the 15 standard corruptions)",
                 fontsize=10, color=text_color, y=1.07)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig1_savings_by_method.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


# Figura 2: share E1, E2 ed E3 del consistency risk realizzato alla threshold di recalibrated_threshold (stacked bar
# che sommano a 1) per severity, con l'accuracy di exit 9 sovrapposta come linea.
def fig2_consistency_decomposition(out_dir):
    decomposition = pd.read_csv("results/decomposition.csv.gz")
    # Sul clean la threshold clean è anche quella di recalibrated_threshold; le righe di clean_threshold restano fuori.
    recalibrated = decomposition[decomposition.method != "clean_threshold"]
    summary = recalibrated.groupby(["dataset", "severity"])[["risk", "E1", "E2", "E3", "acc9"]].mean().reset_index()
    summary["E1_share"] = summary.E1 / summary.risk
    parts = [
        ("E1", "E1  exit used wrong, exit 9 right (harmful)", PALETTE[0]),
        ("E2", "E2  exit used right, exit 9 wrong", PALETTE[1]),
        ("E3", "E3  both wrong, different classes", PALETTE[2]),
    ]
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
        for ax, (dataset, title) in zip(axes, DATASET_TITLES):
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
            for severity_value, e1_share in zip(severities, group.E1_share):
                ax.text(severity_value, e1_share / 2, f"{e1_share:.2f}".replace("0.", "."), ha="center", va="center",
                        fontsize=6.8, color="white", zorder=4)
            # La prima severity è 0, etichettata come clean.
            ax.set_xticks(severities, ["clean"] + [str(severity) for severity in severities[1:]])
            ax.set_xlabel("severity")
            ax.set_title(title, pad=4)
            ax.set_ylim(0, 1.0)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("share of the realized consistency risk")
        # Se i disagreement fossero indipendenti dalla correttezza di exit 9, la share E1 sarebbe pari ad acc9.
        handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in parts]
        handles.append(Line2D([], [], color=TEXT, lw=1.3, marker="o", ms=4.2, mec="white"))
        labels = [label for _, label, _ in parts] + [
            "accuracy of exit 9 (E1 share if disagreements were independent of it)"
        ]
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
                   frameon=False, columnspacing=1.6)
        fig.subplots_adjust(wspace=0.08)
        path = os.path.join(out_dir, "fig2_consistency_decomposition.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


# Scrive nel margine destro il nome di ogni curva, con un trattino del suo colore. Le label sono ordinate per y
# e distanziate di almeno min_gap (in coordinate dei dati) per non sovrapporsi.
def end_labels(ax, ends, min_gap):
    # ends: tuple (y, nome, colore, tratteggio).
    ordered = sorted(ends, key=first_item)
    positions = [entry[0] for entry in ordered]
    for index in range(1, len(positions)):
        positions[index] = max(positions[index], positions[index - 1] + min_gap)
    # Ricentra la pila di label distanziate sulla media delle y originali.
    shift = np.mean([entry[0] for entry in ordered]) - np.mean(positions)
    # x in coordinate dell'asse (oltre 1 = fuori dal pannello, a destra), y in coordinate dei dati.
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    for (_, name, color, linestyle), y_pos in zip(ordered, positions):
        ax.plot([1.02, 1.08], [y_pos + shift] * 2, transform=transform, color=color,
                ls=linestyle, lw=1.6, clip_on=False)
        ax.text(1.095, y_pos + shift, name, transform=transform, ha="left", va="center",
                fontsize=7.2, color=TEXT, clip_on=False)


# Figura 3: CIFAR-100 a severity 3, frontiera accuracy-savings di ciascun regime (media sui seed) con il punto
# certificato da recalibrated_threshold di ogni regime.
def fig3_regime_frontier(out_dir):
    levels = [0.1, 0.2, 0.3, 0.4, 0.5]
    columns = [f"acc@{level}" for level in levels]
    curve = pd.read_csv("results/frontier.csv").groupby("regime")[columns].mean()

    # Punti certificati: savings e accuracy del sistema di recalibrated_threshold, sulle righe di evaluation.
    decomposition = pd.read_csv("results/decomposition.csv.gz")
    runs = decomposition[(decomposition.method == "recalibrated_threshold") & (decomposition.dataset == "cifar100")
                         & (decomposition.severity == 3)]
    certified = runs.groupby("regime")[["savings", "acc"]].mean()

    colors = {"joint_sd": PALETTE[0], "disjoint": PALETTE[1], "joint": PALETTE[2], "mixed": PALETTE[3]}
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(7.4, 3.1))
        ends = []
        for regime in ["disjoint", "mixed", "joint", "joint_sd"]:
            ax.plot(levels, curve.loc[regime, columns], color=colors[regime], lw=1.4, zorder=2)
            ax.plot(levels, curve.loc[regime, columns], "o", color=colors[regime],
                    ms=4.2, mec="white", mew=1.0, zorder=3)
            ax.plot(certified.loc[regime, "savings"], certified.loc[regime, "acc"], "D",
                    color=colors[regime], ms=7.5, mec="white", mew=1.4, zorder=4)
            # Label a destra all'altezza dell'ultimo punto della curva (savings 0.5).
            ends.append((float(curve.loc[regime, columns[-1]]), regime, colors[regime], "-"))
        end_labels(ax, ends, 0.0085)
        ax.set_xlim(0.04, 0.52)
        ax.set_xlabel("savings (share of the MACs of the plain ResNet-20 saved)")
        ax.set_ylabel("system accuracy")
        ax.set_title("CIFAR-100, severity 3: accuracy against compute of the four training regimes", pad=6)
        handles = [Line2D([], [], color=colors[regime], lw=1.4, marker="o", ms=4.2, mec="white") for regime in colors]
        handles.append(Line2D([], [], color=TEXT2, lw=0, marker="D", ms=6.5, mec="white"))
        ax.legend(handles, list(colors) + [f"certified point of recalibrated_threshold (consistency, ε = {EPS})"],
                  loc="lower left", frameon=False, fontsize=7.2)
        path = os.path.join(out_dir, "fig3_regime_frontier_inversion.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


# Figura 4: curve accuracy-costo medie sui 30 casi (2 network x 15 corruption, split 0) di recalibrated_threshold,
# bn_adaptation e head_adaptation, con il punto certificato medio di ciascuna configurazione, per dataset e severity.
def fig4_bn_vs_heads(out_dir):
    runs = pd.read_csv("results/bn_heads.csv.gz")
    curves = pd.read_csv("results/bn_curves.csv.gz")
    configs = [
        ("recalibrated_threshold", "recalibrated_threshold  original network, λ recalibrated", PALETTE[0]),
        ("bn_adaptation", "bn_adaptation  BatchNorm statistics re-estimated (4,000 images)", PALETTE[1]),
        ("head_adaptation", "head_adaptation  heads 1-8 adapted (4,000 images)", PALETTE[2]),
    ]
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2))
        for row_index, (dataset, title) in enumerate(DATASET_TITLES):
            for col_index, severity in enumerate([3, 5]):
                ax = axes[row_index, col_index]
                for config, _, color in configs:
                    case = (curves.dataset == dataset) & (curves.severity == severity) & (curves.config == config)
                    ax.plot(curves[case].cost, curves[case].acc, color=color, lw=1.4, zorder=2)
                    group = runs[(runs.dataset == dataset) & (runs.severity == severity) & (runs.config == config)]
                    ax.plot(1.0 - group.savings.mean(), group.acc.mean(), "o", color=color,
                            ms=6, mec="white", mew=1.2, zorder=3)
                ax.set_title(f"{title}, severity {severity}", pad=4)
                if col_index == 0:
                    ax.set_ylabel("system accuracy")
                if row_index == 1:
                    ax.set_xlabel("compute cost (fraction of the plain ResNet-20)")
        handles = [Line2D([], [], color=color, lw=1.4) for _, _, color in configs]
        handles.append(Line2D([], [], color=TEXT2, lw=0, marker="o", ms=6, mec="white"))
        labels = [label for _, label, _ in configs] + [f"certified point (consistency, ε = {EPS})"]
        fig.subplots_adjust(hspace=0.32, wspace=0.22)
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.91), ncol=2, frameon=False,
                   columnspacing=1.6)
        path = os.path.join(out_dir, "fig4_bn_vs_heads_frontier.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


# Curve online della tabella di run_online.collect (severity 3, media su network e corruption), a blocchi di BLOCK
# input: dizionario {(dataset, metodo): {"net": net savings, "risk": consistency risk}}.
def load_online_curves(stream):
    table = pd.read_csv(f"results/curves_{stream}.csv.gz")
    return {key: {"net": group.net.to_numpy(), "risk": group.risk.to_numpy()}
            for key, group in table.groupby(["dataset", "method"])}


# Media i blocchi da BLOCK input in intervalli da STEP input per il grafico: (n_blocks,) -> (n_blocks // 5,).
def coarse(values):
    factor = STEP // BLOCK
    return values[:len(values) // factor * factor].reshape(-1, factor).mean(axis=1)


# Media di una serie a blocchi di BLOCK input sugli indici dello stream [start, end).
def window_mean(values, start, end):
    return float(values[start // BLOCK: end // BLOCK].mean())


# Disegna una figura online 2 x 2: colonne = dataset, consistency risk in alto e net savings in basso.
# events sono le linee verticali con label (shift, return to clean); shade è la zona evidenziata, con testo
# shade_text nella riga shade_where; le label a destra usano la media delle serie sulla label_window.
def stream_figure(curves, methods, events, shade, shade_text, shade_where, label_window, risk_ylim, path,
                  label_gap, height=4.0):
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(2, 2, figsize=(7.6, height), sharex=True)
        # Ascissa in migliaia di input, al centro di ogni intervallo da STEP input.
        n_inputs = len(next(iter(curves.values()))["net"]) * BLOCK
        x_thousands = (np.arange(n_inputs // STEP) + 0.5) * STEP / 1000
        for col_index, (dataset, title) in enumerate(DATASET_TITLES):
            for row_index, metric in enumerate(["risk", "net"]):
                ax = axes[row_index, col_index]
                # x in coordinate dei dati, y in coordinate dell'asse (0 in basso, 1 in alto).
                mixed_transform = blended_transform_factory(ax.transData, ax.transAxes)
                ax.axvspan(shade[0] / 1000, shade[1] / 1000, color=WASH, zorder=0, lw=0)
                for step_pos, label_text in events:
                    ax.axvline(step_pos / 1000, color=AXIS, lw=0.8, zorder=1)
                    if row_index == 0:
                        ax.text(step_pos / 1000 + 0.4, 0.985, label_text, transform=mixed_transform,
                                ha="left", va="top", fontsize=7, color=TEXT2)
                if row_index == 0:
                    ax.axhline(EPS, color=TEXT2, lw=0.9, ls=(0, (4, 3)), zorder=1)
                    ax.text(0.3, EPS, f"ε = {EPS}", ha="left", va="bottom", fontsize=7, color=TEXT2)
                # Testo della zona evidenziata solo nella riga indicata da shade_where, a destra del suo inizio
                # come le label degli eventi.
                if (row_index == 0) == (shade_where == "risk"):
                    y_text, valign = (0.985, "top") if shade_where == "risk" else (0.03, "bottom")
                    ax.text(shade[0] / 1000 + 0.4, y_text, shade_text, transform=mixed_transform,
                            ha="left", va=valign, fontsize=6.8, color=TEXT2)
                ends = []
                for method in methods:
                    series = curves[(dataset, method)][metric]
                    linestyle = DASHED.get(method, "-")
                    ax.plot(x_thousands, coarse(series), color=METHOD_COLOR[method], ls=linestyle, lw=1.4,
                            zorder=3 if method in DASHED else 2)
                    ends.append((window_mean(series, *label_window), method, METHOD_COLOR[method], linestyle))
                # Label dei metodi solo a destra dei pannelli dei net savings.
                if row_index == 1:
                    end_labels(ax, ends, label_gap[col_index])
                ax.set_xlim(0, n_inputs / 1000)
                if row_index == 0:
                    ax.set_ylim(*risk_ylim[col_index])
                    ax.set_title(title, pad=4)
                    ax.set_ylabel("consistency risk")
                else:
                    ax.set_ylabel("net savings")
                    ax.set_xlabel("inputs of the stream (thousands)")
        handles = [Line2D([], [], color=METHOD_COLOR[method], ls=DASHED.get(method, "-"), lw=1.6) for method in methods]
        # Spazio in alto per la legenda, in proporzione all'altezza della figura.
        top = 1 - 0.52 / height
        fig.subplots_adjust(top=top, wspace=1.05, hspace=0.14)
        fig.legend(handles, [METHOD_LABEL[method] for method in methods], loc="lower center",
                   bbox_to_anchor=(0.5, top + 0.18 / height), ncol=2, frameon=False,
                   handlelength=2.6, columnspacing=1.6)
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


# Figura 5: stream con shift a gradino a severity 3 (10.000 input clean, poi 30.000 shiftati); evidenzia gli ultimi
# 10.000 input.
def fig5_step_shift(out_dir):
    methods = ["clean_threshold", "recalibrated_threshold", "controller", "controller_cost_aware",
               "controller_maps_oracle", "controller_maps_detector"]
    stream_figure(
        load_online_curves("step"), methods, [(10000, "shift")], (30000, 40000), "last 10,000", "risk",
        (30000, 40000), [(0.02, 0.125), (0.02, 0.125)], os.path.join(out_dir, "fig5_online_step_shift.png"),
        label_gap=[0.022, 0.0127],
    )


# Figura 6: stream con return to clean a severity 3 (shift a 10.000, return to clean a 25.000); evidenzia
# i primi 5.000 input clean dopo il ritorno.
def fig6_return_to_clean(out_dir):
    methods = ["controller", "controller_maps_oracle", "controller_maps_detector"]
    stream_figure(
        load_online_curves("return"), methods, [(10000, "shift"), (25000, "back to clean")], (25000, 30000),
        "first 5,000\nclean inputs", "net", (30000, 40000), [(0.02, 0.17), (0.02, 0.17)],
        os.path.join(out_dir, "fig6_online_return_to_clean.png"), label_gap=[0.022, 0.0163],
    )


# Genera le sei figure nella cartella --out-dir.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="docs/figures")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fig1_offline_savings(args.out_dir)
    fig2_consistency_decomposition(args.out_dir)
    fig3_regime_frontier(args.out_dir)
    fig4_bn_vs_heads(args.out_dir)
    fig5_step_shift(args.out_dir)
    fig6_return_to_clean(args.out_dir)


if __name__ == "__main__":
    main()
