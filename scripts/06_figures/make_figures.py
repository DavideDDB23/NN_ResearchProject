# Regenerate all 6 figures of the final report in docs/figures/ in one command:
#   fig1_savings_by_method.png         Offline savings vs severity for M1, M2, M8b (outputs/offline/results.csv)
#   fig2_consistency_decomposition.png E1/E2/E3 decomposition of M2 consistency risk vs exit-9 acc (outputs/diagnosis/)
#   fig3_regime_frontier_inversion.png Regime accuracy-compute frontier on CIFAR-100 sev 3 (outputs/diagnosis/)
#   fig4_bn_vs_heads_frontier.png      BN vs head adaptation frontier on seed 0, split 0 (outputs/diagnosis/bn_vs_heads/)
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
DS_TITLES = [("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100")]
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, AXIS, WASH = "#191919", "#666666", "#e6e6e6", "#999999", "#f2f2f2"

PLOT_RC = {
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.6, "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.titlecolor": TEXT, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "lines.dash_capstyle": "round", "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
}

METHOD_COLOR = {"M4": SLOT[0], "M7w": SLOT[1], "M7wgd": SLOT[2], "M4h": SLOT[3], "M1": SLOT[4], "M2": SLOT[5],
                "M7wg": SLOT[6]}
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
CURVE_RE = re.compile(r"^(cifar10|cifar100)_(joint_sd|joint|disjoint|mixed)_seed(\d)_(.+)_(\d)_(M\w+)\.npz$")


# ---------------- Figure 1: Offline savings vs severity (M1, M2, M8b) ----------------

def fig1_offline_savings(out_dir, results_path="outputs/offline/results.csv"):
    df = pd.read_csv(results_path, dtype={"l2": str})
    d = df[(df.score == "max_softmax") & np.isclose(df.eps, EPS)].copy()
    clean = d[d.method == "clean"].groupby(["dataset", "regime", "seed"]).savings.mean()
    rows = []
    for method in ["M1", "M2"]:
        m = d[d.method == method].groupby(["dataset", "regime", "seed", "severity"]).savings.mean().reset_index()
        for (ds, reg, seed), g in m.groupby(["dataset", "regime", "seed"]):
            rows.append({"dataset": ds, "regime": reg, "seed": seed, "method": method,
                         "severity": 0, "value": clean[ds, reg, seed]})
            rows += [{"dataset": ds, "regime": reg, "seed": seed, "method": method, "severity": s, "value": v}
                     for s, v in zip(g.severity, g.savings)]
    tab = pd.DataFrame(rows).groupby(["dataset", "regime", "method", "severity"]).value.mean().reset_index()

    key = ["dataset", "regime", "seed", "corruption", "severity", "split"]
    m8b = d[d.method == "M8b"].set_index(key).savings
    m2 = d[d.method == "M2"].set_index(key).savings
    gain = (m8b - m2.reindex(m8b.index)).reset_index(name="gain").groupby(["dataset", "regime", "severity"]).gain.mean().reset_index()
    m8b_curve = tab[tab.method == "M2"].merge(gain, on=["dataset", "regime", "severity"], how="left")
    m8b_curve["value"] = m8b_curve.value + m8b_curve.gain.fillna(0.0)
    tab = pd.concat([tab, m8b_curve.drop(columns="gain").assign(method="M8b")], ignore_index=True)

    seeds = sorted(d[d.method == "M8b"].seed.unique())
    labels = {
        "M1": "M1 clean λ kept (its risk is often above ε)",
        "M2": "M2 λ recalibrated on the shifted data",
        "M8b": f"M8b heads adapted, then λ recalibrated (M2 + gain measured on {len(seeds)} seeds ({', '.join(map(str, seeds))}))",
    }
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    text, muted, grid = "#1f1f1e", "#6b6a64", "#e5e4df"
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True, sharey="row")
    for i, ds in enumerate(DATASETS):
        for j, reg in enumerate(REGIMES):
            ax = axes[i, j]
            ax.grid(axis="y", color=grid, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(muted)
            ax.tick_params(colors=muted, labelsize=8)
            for k, m in enumerate(["M1", "M2", "M8b"]):
                sub = tab[(tab.dataset == ds) & (tab.regime == reg) & (tab.method == m)]
                ax.plot(sub.severity, sub.value, color=colors[k], lw=2, marker="o", ms=4, label=labels[m])
            ax.axhline(0, color=muted, lw=0.8)
            ax.set_title(f"{ds.upper()} · {reg}", fontsize=9, color=text)
            if j == 0:
                ax.set_ylabel("savings at ε = 0.05", fontsize=8, color=text)
            if i == 1:
                ax.set_xlabel("severity (0 = clean)", fontsize=8, color=text)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Savings at ε = 0.05 under shift, max softmax score (mean over the 15 standard corruptions)",
                 fontsize=10, color=text, y=1.07)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig1_savings_by_method.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


# ---------------- Figure 2: Consistency risk decomposition ----------------

def fig2_consistency_decomposition(out_dir, cons_dir="outputs/diagnosis/consistency"):
    r = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{cons_dir}/*.csv"))], ignore_index=True)
    r = r[(r.method == "M2_cons") & np.isclose(r.eps, EPS)].copy()
    r["dataset"] = r.network.str.extract(r"^(cifar10|cifar100)_")[0]
    d = r.groupby(["dataset", "severity"])[["cons", "E1", "E2", "E3", "acc9"]].mean().reset_index()
    d["E1_share"] = d.E1 / d.cons

    parts = [("E1", "E1  exit used wrong, exit 9 right (harmful)", SLOT[0]),
             ("E2", "E2  exit used right, exit 9 wrong", SLOT[1]),
             ("E3", "E3  both wrong, different classes", SLOT[2])]
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
        for ax, (ds, title) in zip(axes, DS_TITLES):
            g = d[d.dataset == ds].sort_values("severity")
            x = g.severity.to_numpy()
            bottom = np.zeros(len(g))
            for col, _, color in parts:
                share = (g[col] / g.cons).to_numpy()
                ax.bar(x, share, width=0.62, bottom=bottom, color=color, edgecolor="white", linewidth=1.2, zorder=2)
                bottom += share
            ax.plot(x, g.acc9, color=TEXT, lw=1.3, zorder=3)
            ax.plot(x, g.acc9, "o", color=TEXT, ms=4.2, mec="white", mew=1.0, zorder=4)
            for xi, e1s in zip(x, g.E1_share):
                ax.text(xi, e1s / 2, f"{e1s:.2f}".replace("0.", "."), ha="center", va="center",
                        fontsize=6.8, color="white", zorder=4)
            ax.set_xticks(x, ["clean"] + [str(s) for s in x[1:]])
            ax.set_xlabel("severity")
            ax.set_title(title, pad=4)
            ax.set_ylim(0, 1.0)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("share of the realized consistency risk")
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts]
        handles.append(Line2D([], [], color=TEXT, lw=1.3, marker="o", ms=4.2, mec="white"))
        labels = [lab for _, lab, _ in parts] + ["accuracy of exit 9 (E1 share if disagreements were independent of it)"]
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, columnspacing=1.6)
        fig.subplots_adjust(wspace=0.08)
        path = os.path.join(out_dir, "fig2_consistency_decomposition.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


# ---------------- Figure 3: Regime frontier inversion (CIFAR-100 sev 3) ----------------

def end_labels(ax, ends, min_gap):
    ends = sorted(ends, key=lambda e: e[0])
    ys = [e[0] for e in ends]
    for k in range(1, len(ys)):
        ys[k] = max(ys[k], ys[k - 1] + min_gap)
    shift = np.mean([e[0] for e in ends]) - np.mean(ys)
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    for (_, name, color, ls), y in zip(ends, ys):
        ax.plot([1.02, 1.08], [y + shift] * 2, transform=trans, color=color, ls=ls, lw=1.6, clip_on=False)
        ax.text(1.095, y + shift, name, transform=trans, ha="left", va="center", fontsize=7.2, color=TEXT, clip_on=False)


def fig3_regime_frontier(out_dir, frontier_path="outputs/diagnosis/frontier.csv", cons_dir="outputs/diagnosis/consistency"):
    levels = [0.1, 0.2, 0.3, 0.4, 0.5]
    cols = [f"acc@{lv}" for lv in levels]
    f = pd.read_csv(frontier_path)
    curve = f[(f.dataset == "cifar100") & (f.severity == 3)].groupby("regime")[cols].mean()

    runs = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{cons_dir}/cifar100_*.csv"))], ignore_index=True)
    runs = runs[(runs.method == "M2_cons") & np.isclose(runs.eps, EPS) & (runs.severity == 3)].copy()
    runs["regime"] = runs.network.str.extract(r"^cifar100_(joint_sd|joint|disjoint|mixed)_seed\d$")[0]
    runs["acc"] = runs.acc9 - runs.G
    cert = runs.groupby("regime")[["sav", "acc"]].mean()

    color = {"joint_sd": SLOT[0], "disjoint": SLOT[1], "joint": SLOT[2], "mixed": SLOT[3]}
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(7.4, 3.1))
        ends = []
        for r in ["disjoint", "mixed", "joint", "joint_sd"]:
            ax.plot(levels, curve.loc[r, cols], color=color[r], lw=1.4, zorder=2)
            ax.plot(levels, curve.loc[r, cols], "o", color=color[r], ms=4.2, mec="white", mew=1.0, zorder=3)
            ax.plot(cert.loc[r, "sav"], cert.loc[r, "acc"], "D", color=color[r], ms=7.5, mec="white", mew=1.4, zorder=4)
            ends.append((float(curve.loc[r, cols[-1]]), r, color[r], "-"))
        end_labels(ax, ends, 0.0085)
        ax.set_xlim(0.04, 0.52)
        ax.set_xlabel("savings (share of the MACs of the plain ResNet-20 saved)")
        ax.set_ylabel("system accuracy")
        ax.set_title("CIFAR-100, severity 3: accuracy against compute of the four training regimes", pad=6)
        handles = [Line2D([], [], color=color[r], lw=1.4, marker="o", ms=4.2, mec="white") for r in color]
        handles.append(Line2D([], [], color=TEXT2, lw=0, marker="D", ms=6.5, mec="white"))
        ax.legend(handles, list(color) + ["certified point of M2 (consistency, ε = 0.05)"],
                  loc="lower left", frameon=False, fontsize=7.2)
        path = os.path.join(out_dir, "fig3_regime_frontier_inversion.png")
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


# ---------------- Figure 4: BN vs head adaptation frontier ----------------

def fig4_bn_vs_heads(out_dir, bn_dir="outputs/diagnosis/bn_vs_heads"):
    key_cols = ["dataset", "regime", "seed", "corruption", "severity", "split"]
    frontier_cfgs = ["m2", "head_grid_n4000", "head_k10_n1000", "bn_n4000", "c_head_grid_n4000"]
    runs = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{bn_dir}/runs/*.csv"))], ignore_index=True)
    runs = runs[runs.split == 0]

    curves = {}
    for f in sorted(glob.glob(f"{bn_dir}/curves/*.npz")):
        stem = os.path.basename(f)[:-4]
        corr = next(c for c in CORRUPTIONS if stem.endswith("_" + c))
        rest = stem[:-len(corr) - 1]
        ds = rest.split("_")[0]
        case = (ds, rest[len(ds) + 1:rest.rindex("_seed")], int(rest.rsplit("_seed", 1)[1]), corr)
        z = np.load(f)
        for i, (cfg, sev, split) in enumerate(zip(z["config"], z["severity"], z["split"])):
            curves[case + (int(sev), int(split), str(cfg))] = {"cost": z["cost"][i], "acc": z["acc"][i]}

    sevs = [3, 5]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), squeeze=False)
    for i, ds in enumerate(DATASETS):
        for j, sev in enumerate(sevs):
            ax = axes[i][j]
            for cfg in frontier_cfgs:
                g = runs[(runs.dataset == ds) & (runs.severity == sev) & (runs.config == cfg)]
                cs = [curves[tuple(k) + (cfg,)] for k in g[key_cols].values if tuple(k) + (cfg,) in curves]
                if not cs:
                    continue
                cost, acc = np.mean([c["cost"] for c in cs], axis=0), np.mean([c["acc"] for c in cs], axis=0)
                line, = ax.plot(cost, acc, label=f"{cfg} ({len(cs)})", linewidth=1)
                ax.scatter(1.0 - g.savings.mean(), g.acc_system.mean(), color=line.get_color(), zorder=3)
            ax.set_xlabel("cost (fraction of the plain network)")
            ax.set_ylabel("system accuracy")
            ax.set_title(f"{ds}, severity {sev}, split 0")
            ax.legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig4_bn_vs_heads_frontier.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("saved", path)


# ---------------- Figures 5 & 6: Online streams ----------------

def load_online_curves(folder, methods, severity=3):
    acc = {}
    for path in glob.glob(f"{folder}/curves/*.npz"):
        m = CURVE_RE.match(os.path.basename(path))
        if m is None:
            raise ValueError(f"unexpected curve file {path}")
        ds, _, _, _, sev, meth = m.groups()
        if int(sev) != severity or meth not in methods:
            continue
        d = np.load(path)
        acc.setdefault((ds, meth), []).append((1.0 - d["cost"], d["z"]))
    return {k: {"net": np.mean([c[0] for c in v], axis=0), "risk": np.mean([c[1] for c in v], axis=0), "n": len(v)}
            for k, v in acc.items()}


def coarse(v):
    k = STEP // BLOCK
    return v[:len(v) // k * k].reshape(-1, k).mean(axis=1)


def window_mean(v, a, b):
    return float(v[a // BLOCK: b // BLOCK].mean())


def stream_figure(curves, methods, events, shade, shade_text, shade_where, label_window, risk_ylim, path,
                  label_gap, height=4.0):
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(2, 2, figsize=(7.6, height), sharex=True)
        n = len(next(iter(curves.values()))["net"]) * BLOCK
        x = (np.arange(n // STEP) + 0.5) * STEP / 1000
        for j, (ds, title) in enumerate(DS_TITLES):
            for i, key in enumerate(["risk", "net"]):
                ax = axes[i, j]
                mixed = blended_transform_factory(ax.transData, ax.transAxes)
                ax.axvspan(shade[0] / 1000, shade[1] / 1000, color=WASH, zorder=0, lw=0)
                for t, txt in events:
                    ax.axvline(t / 1000, color=AXIS, lw=0.8, zorder=1)
                    if i == 0:
                        ax.text(t / 1000 + 0.4, 0.985, txt, transform=mixed, ha="left", va="top",
                                fontsize=7, color=TEXT2)
                if i == 0:
                    ax.axhline(EPS, color=TEXT2, lw=0.9, ls=(0, (4, 3)), zorder=1)
                    ax.text(0.3, EPS, "ε = 0.05", ha="left", va="bottom", fontsize=7, color=TEXT2)
                if (i == 0) == (shade_where == "risk"):
                    y_text, va = (0.985, "top") if shade_where == "risk" else (0.03, "bottom")
                    ax.text(np.mean(shade) / 1000, y_text, shade_text, transform=mixed, ha="center", va=va,
                            fontsize=6.8, color=TEXT2)
                ends = []
                for m in methods:
                    c = curves[(ds, m)][key]
                    ax.plot(x, coarse(c), color=METHOD_COLOR[m], ls=DASHED.get(m, "-"), lw=1.4,
                            zorder=3 if m in DASHED else 2)
                    ends.append((window_mean(c, *label_window), m, METHOD_COLOR[m], DASHED.get(m, "-")))
                if i == 1:
                    end_labels(ax, ends, label_gap[j])
                ax.set_xlim(0, n / 1000)
                if i == 0:
                    ax.set_ylim(*risk_ylim[j])
                    ax.set_title(title, pad=4)
                    ax.set_ylabel("consistency risk")
                else:
                    ax.set_ylabel("net savings")
                    ax.set_xlabel("inputs of the stream (thousands)")
        handles = [Line2D([], [], color=METHOD_COLOR[m], ls=DASHED.get(m, "-"), lw=1.6) for m in methods]
        top = 1 - 0.52 / height
        fig.subplots_adjust(top=top, wspace=0.5, hspace=0.14)
        fig.legend(handles, [METHOD_LABEL[m] for m in methods], loc="lower center",
                   bbox_to_anchor=(0.5, top + 0.18 / height), ncol=2, frameon=False,
                   handlelength=2.6, columnspacing=1.6)
        fig.savefig(path)
        plt.close(fig)
    print("saved", path)


def fig5_step_shift(out_dir, online_dir="outputs/online"):
    methods = ["M1", "M2", "M4", "M4h", "M7w", "M7wgd"]
    curves = load_online_curves(f"{online_dir}/step_shift", methods, severity=3)
    stream_figure(curves, methods, [(10000, "shift")], (30000, 40000), "last 10,000", "risk", (30000, 40000),
                  [(0.02, 0.125), (0.02, 0.125)], os.path.join(out_dir, "fig5_online_step_shift.png"),
                  label_gap=[0.022, 0.0127])


def fig6_return_to_clean(out_dir, online_dir="outputs/online"):
    methods = ["M4", "M7w", "M7wg", "M7wgd"]
    curves = load_online_curves(f"{online_dir}/return_to_clean", methods, severity=3)
    stream_figure(curves, methods, [(10000, "shift"), (25000, "back to clean")], (25000, 30000),
                  "first 5,000\nclean inputs", "net", (30000, 40000), [(0.02, 0.17), (0.02, 0.17)],
                  os.path.join(out_dir, "fig6_online_return_to_clean.png"), label_gap=[0.022, 0.0163])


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
