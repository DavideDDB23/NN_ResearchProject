# Regenerate all 6 figures of the final report in docs/figures/ in one command:
#   fig1_savings_by_method.png         Offline savings vs severity for M1, M2, M8b (outputs/offline/results.csv)
#   fig2_consistency_decomposition.png E1/E2/E3 decomposition of M2 consistency risk vs exit-9 acc (outputs/diagnosis/)
#   fig3_regime_frontier_inversion.png Regime accuracy-compute frontier on CIFAR-100 sev 3 (outputs/diagnosis/)
#   fig4_bn_vs_heads_frontier.png      BN vs head adaptation frontier, seed 0 split 0 (outputs/diagnosis/bn_vs_heads/)
#   fig5_online_step_shift.png         Online step shift at sev 3 (outputs/online/step_shift/)
#   fig6_online_return_to_clean.png    Online return to clean at sev 3 (outputs/online/return_to_clean/)
#
# Usage: python scripts/06_figures/make_figures.py [--out-dir docs/figures]

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from eesavings.analysis import DATASETS, REGIMES
from eesavings.data import CORRUPTIONS

EPS = 0.05
BLOCK = 100
STEP = 500
DATASET_TITLES = [("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100")]
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, AXIS, WASH = "#191919", "#666666", "#e6e6e6", "#999999", "#f2f2f2"

PLOT_RC = {
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.6, "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.titlecolor": TEXT, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "lines.dash_capstyle": "round", "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
}

METHOD_COLOR = {
    "M4": PALETTE[0], "M7w": PALETTE[1], "M7wgd": PALETTE[2], "M4h": PALETTE[3],
    "M1": PALETTE[4], "M2": PALETTE[5], "M7wg": PALETTE[6],
}
METHOD_LABEL = {
    "M1": "M1  clean threshold kept",
    "M2": "M2  threshold recalibrated offline on the new domain",
    "M4": "M4  online controller with audits",
    "M4h": "M4h  M4 with the static cost-aware exit rule",
    "M7w": "M7w  M4 + adaptation phase (oracle start)",
    "M7wg": "M7wg  M7w + guard against domain changes",
    "M7wgd": "M7wgd  M7wg started by the label-free detector",
}
DASHED = {"M7wgd": (0, (3.2, 2.2))}
CURVE_PATTERN = re.compile(r"^(cifar10|cifar100)_(joint_sd|joint|disjoint|mixed)_seed(\d)_(.+)_(\d)_(M\w+)\.npz$")


def first_item(entry):
    return entry[0]


# ---------------- Figure 1: Offline savings vs severity (M1, M2, M8b) ----------------

def fig1_offline_savings(out_dir, results_path="outputs/offline/results.csv"):
    # Figure 1: offline MAC savings vs severity (0 = clean, 1..5) for M1, M2, and M8b across all 2 datasets x 4 regimes.
    # Reads outputs/offline/results.csv; M8b is drawn as M2 plus the paired M8b - M2 gain on matched splits.
    results = pd.read_csv(results_path, dtype={"l2": str})
    filtered = results[(results.score == "max_softmax") & np.isclose(results.eps, EPS)].copy()
    clean = filtered[filtered.method == "clean"].groupby(["dataset", "regime", "seed"]).savings.mean()
    rows = []
    for method in ["M1", "M2"]:
        by_sev = (
            filtered[filtered.method == method]
            .groupby(["dataset", "regime", "seed", "severity"])
            .savings.mean()
            .reset_index()
        )
        for (dataset, regime, seed), group in by_sev.groupby(["dataset", "regime", "seed"]):
            rows.append({
                "dataset": dataset, "regime": regime, "seed": seed,
                "method": method, "severity": 0, "value": clean[dataset, regime, seed],
            })
            for severity, value in zip(group.severity, group.savings):
                rows.append({
                    "dataset": dataset, "regime": regime, "seed": seed,
                    "method": method, "severity": severity, "value": value,
                })
    table = pd.DataFrame(rows).groupby(["dataset", "regime", "method", "severity"]).value.mean().reset_index()

    key = ["dataset", "regime", "seed", "corruption", "severity", "split"]
    m8b = filtered[filtered.method == "M8b"].set_index(key).savings
    m2 = filtered[filtered.method == "M2"].set_index(key).savings
    gain = (m8b - m2.reindex(m8b.index)).reset_index(name="gain").groupby(
        ["dataset", "regime", "severity"]
    ).gain.mean().reset_index()
    m8b_curve = table[table.method == "M2"].merge(gain, on=["dataset", "regime", "severity"], how="left")
    m8b_curve["value"] = m8b_curve.value + m8b_curve.gain.fillna(0.0)
    table = pd.concat([table, m8b_curve.drop(columns="gain").assign(method="M8b")], ignore_index=True)

    seeds = sorted(filtered[filtered.method == "M8b"].seed.unique())
    seed_text = ", ".join(str(seed) for seed in seeds)
    labels = {
        "M1": "M1 clean λ kept (its risk is often above ε)",
        "M2": "M2 λ recalibrated on the shifted data",
        "M8b": f"M8b heads adapted, then λ recalibrated (M2 + gain measured on {len(seeds)} seeds ({seed_text}))",
    }
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    text_color, muted_color, grid_color = "#1f1f1e", "#6b6a64", "#e5e4df"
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
            for method_index, method in enumerate(["M1", "M2", "M8b"]):
                subset = table[(table.dataset == dataset) & (table.regime == regime) & (table.method == method)]
                ax.plot(subset.severity, subset.value, color=colors[method_index], lw=2, marker="o", ms=4,
                        label=labels[method])
            ax.axhline(0, color=muted_color, lw=0.8)
            ax.set_title(f"{dataset.upper()} · {regime}", fontsize=9, color=text_color)
            if col_index == 0:
                ax.set_ylabel("savings at ε = 0.05", fontsize=8, color=text_color)
            if row_index == 1:
                ax.set_xlabel("severity (0 = clean)", fontsize=8, color=text_color)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Savings at ε = 0.05 under shift, max softmax score (mean over the 15 standard corruptions)",
                 fontsize=10, color=text_color, y=1.07)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig1_savings_by_method.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


# ---------------- Figure 2: Consistency risk decomposition ----------------

def fig2_consistency_decomposition(out_dir, cons_dir="outputs/diagnosis/consistency"):
    # Figure 2: stacked E1/E2/E3 shares of M2 consistency risk vs severity with exit-9 accuracy overlaid.
    # Reads outputs/diagnosis/consistency/*.csv (12 networks per dataset x 15 corruptions).
    consistency = pd.concat([pd.read_csv(path) for path in sorted(glob.glob(f"{cons_dir}/*.csv"))], ignore_index=True)
    consistency = consistency[(consistency.method == "M2_cons") & np.isclose(consistency.eps, EPS)].copy()
    consistency["dataset"] = consistency.network.str.extract(r"^(cifar10|cifar100)_")[0]
    summary = consistency.groupby(["dataset", "severity"])[["cons", "E1", "E2", "E3", "acc9"]].mean().reset_index()
    summary["E1_share"] = summary.E1 / summary.cons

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
            bottom = np.zeros(len(group))
            for column, _, color in parts:
                share = (group[column] / group.cons).to_numpy()
                ax.bar(severities, share, width=0.62, bottom=bottom, color=color,
                       edgecolor="white", linewidth=1.2, zorder=2)
                bottom += share
            ax.plot(severities, group.acc9, color=TEXT, lw=1.3, zorder=3)
            ax.plot(severities, group.acc9, "o", color=TEXT, ms=4.2, mec="white", mew=1.0, zorder=4)
            for severity_value, e1_share in zip(severities, group.E1_share):
                ax.text(severity_value, e1_share / 2, f"{e1_share:.2f}".replace("0.", "."), ha="center", va="center",
                        fontsize=6.8, color="white", zorder=4)
            ax.set_xticks(severities, ["clean"] + [str(severity) for severity in severities[1:]])
            ax.set_xlabel("severity")
            ax.set_title(title, pad=4)
            ax.set_ylim(0, 1.0)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("share of the realized consistency risk")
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


# ---------------- Figure 3: Regime frontier inversion (CIFAR-100 sev 3) ----------------

def end_labels(ax, ends, min_gap):
    # Place non-overlapping right-margin labels aligned to the final y-values of plotted curves
    ordered = sorted(ends, key=first_item)
    positions = [entry[0] for entry in ordered]
    for index in range(1, len(positions)):
        positions[index] = max(positions[index], positions[index - 1] + min_gap)
    shift = np.mean([entry[0] for entry in ordered]) - np.mean(positions)
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    for (_, name, color, linestyle), y_pos in zip(ordered, positions):
        ax.plot([1.02, 1.08], [y_pos + shift] * 2, transform=transform, color=color,
                ls=linestyle, lw=1.6, clip_on=False)
        ax.text(1.095, y_pos + shift, name, transform=transform, ha="left", va="center",
                fontsize=7.2, color=TEXT, clip_on=False)


def fig3_regime_frontier(
    out_dir, frontier_path="outputs/diagnosis/frontier.csv", cons_dir="outputs/diagnosis/consistency"
):
    # Figure 3: accuracy-savings curves of the 4 training regimes on CIFAR-100 severity 3 with M2 certified diamonds.
    # Reads outputs/diagnosis/frontier.csv and outputs/diagnosis/consistency/cifar100_*.csv.
    levels = [0.1, 0.2, 0.3, 0.4, 0.5]
    columns = [f"acc@{level}" for level in levels]
    frontier = pd.read_csv(frontier_path)
    curve = frontier[(frontier.dataset == "cifar100") & (frontier.severity == 3)].groupby("regime")[columns].mean()

    runs = pd.concat([pd.read_csv(path) for path in sorted(glob.glob(f"{cons_dir}/cifar100_*.csv"))], ignore_index=True)
    runs = runs[(runs.method == "M2_cons") & np.isclose(runs.eps, EPS) & (runs.severity == 3)].copy()
    runs["regime"] = runs.network.str.extract(r"^cifar100_(joint_sd|joint|disjoint|mixed)_seed\d$")[0]
    runs["acc"] = runs.acc9 - runs.G
    certified = runs.groupby("regime")[["sav", "acc"]].mean()

    colors = {"joint_sd": PALETTE[0], "disjoint": PALETTE[1], "joint": PALETTE[2], "mixed": PALETTE[3]}
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(7.4, 3.1))
        ends = []
        for regime in ["disjoint", "mixed", "joint", "joint_sd"]:
            ax.plot(levels, curve.loc[regime, columns], color=colors[regime], lw=1.4, zorder=2)
            ax.plot(levels, curve.loc[regime, columns], "o", color=colors[regime],
                    ms=4.2, mec="white", mew=1.0, zorder=3)
            ax.plot(certified.loc[regime, "sav"], certified.loc[regime, "acc"], "D",
                    color=colors[regime], ms=7.5, mec="white", mew=1.4, zorder=4)
            ends.append((float(curve.loc[regime, columns[-1]]), regime, colors[regime], "-"))
        end_labels(ax, ends, 0.0085)
        ax.set_xlim(0.04, 0.52)
        ax.set_xlabel("savings (share of the MACs of the plain ResNet-20 saved)")
        ax.set_ylabel("system accuracy")
        ax.set_title("CIFAR-100, severity 3: accuracy against compute of the four training regimes", pad=6)
        handles = [Line2D([], [], color=colors[regime], lw=1.4, marker="o", ms=4.2, mec="white") for regime in colors]
        handles.append(Line2D([], [], color=TEXT2, lw=0, marker="D", ms=6.5, mec="white"))
        ax.legend(handles, list(colors) + ["certified point of M2 (consistency, ε = 0.05)"],
                  loc="lower left", frameon=False, fontsize=7.2)
        path = os.path.join(out_dir, "fig3_regime_frontier_inversion.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


# ---------------- Figure 4: BN vs head adaptation frontier ----------------

def fig4_bn_vs_heads(out_dir, bn_dir="outputs/diagnosis/bn_vs_heads"):
    # Figure 4: accuracy vs compute cost (1 - savings) for M2, head adaptation, BN adaptation, and combined BN+heads.
    # Reads outputs/diagnosis/bn_vs_heads/{runs,curves} (seed 0, joint and joint_sd, split 0, severities 3 and 5).
    key_cols = ["dataset", "regime", "seed", "corruption", "severity", "split"]
    frontier_configs = ["m2", "head_grid_n4000", "head_k10_n1000", "bn_n4000", "c_head_grid_n4000"]
    runs = pd.concat([pd.read_csv(path) for path in sorted(glob.glob(f"{bn_dir}/runs/*.csv"))], ignore_index=True)
    runs = runs[runs.split == 0]

    curves = {}
    for path in sorted(glob.glob(f"{bn_dir}/curves/*.npz")):
        stem = os.path.basename(path)[:-4]
        corruption = next(name for name in CORRUPTIONS if stem.endswith("_" + name))
        rest = stem[:-len(corruption) - 1]
        dataset = rest.split("_")[0]
        regime = rest[len(dataset) + 1:rest.rindex("_seed")]
        seed = int(rest.rsplit("_seed", 1)[1])
        case = (dataset, regime, seed, corruption)
        with np.load(path) as data:
            configs, severities_arr, splits = data["config"], data["severity"], data["split"]
            costs, accs = data["cost"], data["acc"]
        for index, (config_name, severity, split) in enumerate(zip(configs, severities_arr, splits)):
            curves[case + (int(severity), int(split), str(config_name))] = {
                "cost": costs[index],
                "acc": accs[index],
            }

    severities = [3, 5]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), squeeze=False)
    for row_index, dataset in enumerate(DATASETS):
        for col_index, severity in enumerate(severities):
            ax = axes[row_index][col_index]
            for config_name in frontier_configs:
                group = runs[(runs.dataset == dataset) & (runs.severity == severity) & (runs.config == config_name)]
                config_curves = [
                    curves[tuple(row) + (config_name,)]
                    for row in group[key_cols].values
                    if tuple(row) + (config_name,) in curves
                ]
                if not config_curves:
                    continue
                cost = np.mean([curve["cost"] for curve in config_curves], axis=0)
                accuracy = np.mean([curve["acc"] for curve in config_curves], axis=0)
                line, = ax.plot(cost, accuracy, label=f"{config_name} ({len(config_curves)})", linewidth=1)
                ax.scatter(1.0 - group.savings.mean(), group.acc_system.mean(), color=line.get_color(), zorder=3)
            ax.set_xlabel("cost (fraction of the plain network)")
            ax.set_ylabel("system accuracy")
            ax.set_title(f"{dataset}, severity {severity}, split 0")
            ax.legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig4_bn_vs_heads_frontier.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("saved", path)


# ---------------- Figures 5 & 6: Online streams ----------------

def load_online_curves(folder, methods, severity=3):
    # Average per-block (BLOCK = 100 inputs) net savings and consistency risk over all networks and corruptions
    grouped = {}
    for path in glob.glob(f"{folder}/curves/*.npz"):
        match = CURVE_PATTERN.match(os.path.basename(path))
        if match is None:
            raise ValueError(f"unexpected curve file {path}")
        dataset, _, _, _, file_severity, method = match.groups()
        if int(file_severity) != severity or method not in methods:
            continue
        with np.load(path) as data:
            grouped.setdefault((dataset, method), []).append((1.0 - data["cost"], data["z"]))
    return {
        key: {
            "net": np.mean([entry[0] for entry in entries], axis=0),
            "risk": np.mean([entry[1] for entry in entries], axis=0),
            "n": len(entries),
        }
        for key, entries in grouped.items()
    }


def coarse(values):
    # Re-bin saved 100-input blocks (BLOCK) into 500-input bins (STEP) for smoother stream curves
    factor = STEP // BLOCK
    return values[:len(values) // factor * factor].reshape(-1, factor).mean(axis=1)


def window_mean(values, start, end):
    # Mean of a BLOCK-binned curve over stream inputs [start, end)
    return float(values[start // BLOCK: end // BLOCK].mean())


def stream_figure(curves, methods, events, shade, shade_text, shade_where, label_window, risk_ylim, path,
                  label_gap, height=4.0):
    # Shared 2x2 template for Figures 5 and 6: consistency risk (top) and net savings (bottom) for CIFAR-10 / CIFAR-100
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(2, 2, figsize=(7.6, height), sharex=True)
        n_inputs = len(next(iter(curves.values()))["net"]) * BLOCK
        x_thousands = (np.arange(n_inputs // STEP) + 0.5) * STEP / 1000
        for col_index, (dataset, title) in enumerate(DATASET_TITLES):
            for row_index, metric in enumerate(["risk", "net"]):
                ax = axes[row_index, col_index]
                mixed_transform = blended_transform_factory(ax.transData, ax.transAxes)
                ax.axvspan(shade[0] / 1000, shade[1] / 1000, color=WASH, zorder=0, lw=0)
                for step_pos, label_text in events:
                    ax.axvline(step_pos / 1000, color=AXIS, lw=0.8, zorder=1)
                    if row_index == 0:
                        ax.text(step_pos / 1000 + 0.4, 0.985, label_text, transform=mixed_transform,
                                ha="left", va="top", fontsize=7, color=TEXT2)
                if row_index == 0:
                    ax.axhline(EPS, color=TEXT2, lw=0.9, ls=(0, (4, 3)), zorder=1)
                    ax.text(0.3, EPS, "ε = 0.05", ha="left", va="bottom", fontsize=7, color=TEXT2)
                if (row_index == 0) == (shade_where == "risk"):
                    y_text, valign = (0.985, "top") if shade_where == "risk" else (0.03, "bottom")
                    ax.text(np.mean(shade) / 1000, y_text, shade_text, transform=mixed_transform,
                            ha="center", va=valign, fontsize=6.8, color=TEXT2)
                ends = []
                for method in methods:
                    series = curves[(dataset, method)][metric]
                    linestyle = DASHED.get(method, "-")
                    ax.plot(x_thousands, coarse(series), color=METHOD_COLOR[method], ls=linestyle, lw=1.4,
                            zorder=3 if method in DASHED else 2)
                    ends.append((window_mean(series, *label_window), method, METHOD_COLOR[method], linestyle))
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
        top = 1 - 0.52 / height
        fig.subplots_adjust(top=top, wspace=0.5, hspace=0.14)
        fig.legend(handles, [METHOD_LABEL[method] for method in methods], loc="lower center",
                   bbox_to_anchor=(0.5, top + 0.18 / height), ncol=2, frameon=False,
                   handlelength=2.6, columnspacing=1.6)
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


def fig5_step_shift(out_dir, online_dir="outputs/online"):
    # Figure 5: online step shift at severity 3 (10k clean + 30k shifted); reads outputs/online/step_shift/curves/
    methods = ["M1", "M2", "M4", "M4h", "M7w", "M7wgd"]
    curves = load_online_curves(f"{online_dir}/step_shift", methods, severity=3)
    stream_figure(
        curves, methods, [(10000, "shift")], (30000, 40000), "last 10,000", "risk", (30000, 40000),
        [(0.02, 0.125), (0.02, 0.125)], os.path.join(out_dir, "fig5_online_step_shift.png"),
        label_gap=[0.022, 0.0127],
    )


def fig6_return_to_clean(out_dir, online_dir="outputs/online"):
    # Figure 6: online return to clean at sev 3 (10k clean, 15k shift, 15k clean); reads outputs/online/return_to_clean/
    methods = ["M4", "M7w", "M7wg", "M7wgd"]
    curves = load_online_curves(f"{online_dir}/return_to_clean", methods, severity=3)
    stream_figure(
        curves, methods, [(10000, "shift"), (25000, "back to clean")], (25000, 30000),
        "first 5,000\nclean inputs", "net", (30000, 40000), [(0.02, 0.17), (0.02, 0.17)],
        os.path.join(out_dir, "fig6_online_return_to_clean.png"), label_gap=[0.022, 0.0163],
    )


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
