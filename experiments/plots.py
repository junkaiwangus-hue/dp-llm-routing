"""Report figures from results/*.csv and results/system.json -> results/figures/*.{png,pdf}.

    .venv/bin/python -m experiments.plots
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
FIG = RES / "figures"

# Categorical palette in fixed slot order; each entity keeps its colour in every figure.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
REGIME = {"collab": ("Collaborative (ours)", BLUE, "o", "-"), "central": ("Centralized DP", ORANGE, "s", "--"),
          "local": ("Local only", AQUA, "^", ":")}
RULE = {"cert": ("Certificate (ours)", BLUE, "o", "-"), "credible": ("Posterior credible bound", ORANGE, "s", "--"),
        "bayes": ("Posterior mean", AQUA, "^", ":"), "mean": ("Plug-in mean", YELLOW, "D", "-.")}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 9, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 2.0, "lines.markersize": 5.5, "legend.frameon": False, "legend.fontsize": 8.5,
    "text.color": INK,
})

EPS_ORDER = [0.5, 1.0, 2.0, 4.0, 8.0, np.inf]


def eps_axis(ax, eps=EPS_ORDER):
    ax.set_xticks(range(len(eps)))
    ax.set_xticklabels(["∞\n(no privacy)" if np.isinf(e) else f"{e:g}" for e in eps])
    ax.set_xlabel("Privacy budget ε per client (smaller = more private)")


def pct(ax, top=None):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, top)


def line(ax, x, y, spec, err=None):
    label, color, marker, ls = spec
    ax.plot(x, y, color=color, marker=marker, linestyle=ls, label=label, markeredgecolor=SURFACE, markeredgewidth=1.0,
            clip_on=False, zorder=3)
    if err is not None:
        ax.fill_between(x, y - err, y + err, color=color, alpha=0.15, linewidth=0, zorder=2)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def sem(g):
    return g.std(ddof=1) / np.sqrt(g.count())


def fig_privacy():
    df = pd.read_csv(RES / "privacy.csv")
    df = df[df.rule == "cert"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), sharey=True)
    for ax, eta in zip(axes, (0.10, 0.20)):
        for regime, spec in REGIME.items():
            g = df[(df.eta == eta) & (df.regime == regime)].groupby("eps").saving
            m, e = g.mean().reindex(EPS_ORDER), sem(g).reindex(EPS_ORDER)
            line(ax, np.arange(len(EPS_ORDER)), m.values, spec, e.values)
        ax.set_title(f"Quality tolerance η = {eta:.2f}")
        eps_axis(ax)
        pct(ax, 0.85)
    axes[0].set_ylabel("Cost saving vs. always GPT-4")
    axes[0].legend(loc="upper left")
    fig.suptitle("Certified cost saving: collaboration beats local training; separate releases cost privacy budget",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig1_privacy")


def fig_coverage():
    df = pd.read_csv(RES / "coverage.csv")
    df = df[df.k == 5]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.6), sharex=True)
    for j, eta in enumerate((0.10, 0.20)):
        for rule, spec in RULE.items():
            d = df[(df.eta == eta) & (df.rule == rule)].groupby("eps")
            x = np.arange(len(EPS_ORDER))
            line(axes[0, j], x, d.violation.mean().reindex(EPS_ORDER).values, spec)
            line(axes[1, j], x, d.saving.mean().reindex(EPS_ORDER).values, spec)
        axes[0, j].axhline(0.05, color=INK2, linewidth=1.0, linestyle=(0, (2, 2)), zorder=1)
        axes[0, j].annotate("target β = 5%", (len(EPS_ORDER) - 1, 0.05), xytext=(0, 4), textcoords="offset points",
                            ha="right", fontsize=8, color=INK2)
        axes[0, j].set_title(f"η = {eta:.2f}: P(constraint violated)")
        axes[1, j].set_title(f"η = {eta:.2f}: expected cost saving")
        pct(axes[0, j], 1.02)
        pct(axes[1, j], 1.0)
        eps_axis(axes[1, j])
    axes[0, 0].set_ylabel("Violation probability")
    axes[1, 0].set_ylabel("Cost saving")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Same private releases, four selection rules (1,000 trials each, ground truth known)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig2_coverage")


def fig_fragmentation():
    df = pd.read_csv(RES / "fragmentation.csv")
    df = df[(df.rule == "cert") & (df.eta == 0.20)]
    ks = sorted(df.k.unique())
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), sharey=True)
    for ax, eps in zip(axes, (1.0, 4.0)):
        for regime in ("collab", "local"):
            g = df[(df.eps == eps) & (df.regime == regime)].groupby("k").saving
            line(ax, np.arange(len(ks)), g.mean().reindex(ks).values, REGIME[regime], sem(g).reindex(ks).values)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(ks)
        ax.set_xlabel("Number of clients K (same 23,927 records in total)")
        ax.set_title(f"ε = {eps:g}, η = 0.20")
        pct(ax, 0.85)
    axes[0].set_ylabel("Certified cost saving")
    axes[1].legend(loc="upper right")
    fig.suptitle("Fragmentation: more separately privatized releases, less saving",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig3_fragmentation")


def fig_features():
    df = pd.read_csv(RES / "features.csv")
    df = df[df.rule == "cert"]
    series = [("partition", 8, "Partition, 8 cells (ours)", BLUE, "o", "-"), ("partition", 32, "Partition, 32 cells", ORANGE, "s", "--"),
              ("pca", 2, "PCA, d = 2", AQUA, "^", ":"), ("pca", 8, "PCA, d = 8", YELLOW, "D", "-.")]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), sharey=True)
    for ax, eta in zip(axes, (0.10, 0.20)):
        for feature, size, *spec in series:
            g = df[(df.eta == eta) & (df.feature == feature) & (df["size"] == size)].groupby("eps").saving
            line(ax, np.arange(len(EPS_ORDER)), g.mean().reindex(EPS_ORDER).values, tuple(spec))
        ax.set_title(f"η = {eta:.2f}")
        eps_axis(ax)
        pct(ax, 1.0)
    axes[0].set_ylabel("Certified cost saving")
    axes[0].legend(loc="upper left")
    fig.suptitle("Feature map ablation: certified cost saving by feature map",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig4_features")


def fig_frontier():
    df = pd.read_csv(RES / "frontier.csv")
    ref_cost, ref_q = df.cost.max(), None
    series = [("fed-kmeans (non-private)", "Federated K-means (no privacy, no guarantee)", ORANGE, "s", "--"),
              ("ours cert (eps=4)", "Ours, certificate (ε = 4)", BLUE, "o", "-"),
              ("ours mean (eps=4)", "Ours, plug-in mean (ε = 4)", YELLOW, "D", "-.")]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for method, label, color, marker, ls in series:
        d = df[df.method == method].copy()
        d["pos"] = d.groupby("seed").cumcount()
        m = d.groupby("pos")[["cost", "quality"]].mean().sort_values("cost")
        # upper envelope: best quality achievable at or below each cost
        m["quality"] = m.quality.cummax()
        ax.plot(m.cost * 1e3, m.quality, color=color, linestyle=ls, label=label, zorder=3)
        if method.startswith("ours cert"):
            ref_q = d[d.knob == 0.0].quality.mean()
            ref_cost = d[d.knob == 0.0].cost.mean()
    ax.scatter([ref_cost * 1e3], [ref_q], s=55, color=INK, zorder=4, edgecolor=SURFACE, linewidth=1.5)
    ax.annotate("always GPT-4\n(reference)", (ref_cost * 1e3, ref_q), xytext=(-8, -26), textcoords="offset points",
                ha="right", fontsize=8, color=INK2)
    ax.set_xlabel("Mean cost per request (10⁻³ USD)")
    ax.set_ylabel("Mean quality on held-out requests")
    ax.set_xlim(0, None)
    ax.legend(loc="lower right")
    ax.set_title("Quality–cost frontier, K = 5 clients")
    fig.tight_layout()
    save(fig, "fig5_frontier")


def fig_system():
    d = json.loads((RES / "system.json").read_text())["message_loss"]
    loss = [r["loss_rate"] for r in d]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9))
    x = np.arange(len(loss))
    for ax, key, title, fmt in ((axes[0], "mean_upload_attempts", "Upload attempts per client (mean)", "{:.2f}"),
                                (axes[1], "median_completion_s", "Time to published router (median, s)", "{:.2f}")):
        vals = [r[key] for r in d]
        ax.bar(x, vals, width=0.55, color=BLUE, zorder=3)
        for xi, v in zip(x, vals):
            ax.annotate(fmt.format(v), (xi, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(100 * l)}%" for l in loss])
        ax.set_xlabel("Injected message loss rate (requests + replies)")
        ax.set_title(title)
        ax.set_ylim(0, max(vals) * 1.2)
    fig.suptitle("Fault injection on the real prototype: all 40 runs published the reference router",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig6_message_loss")


def oracle_line(ax, x, y):
    ax.plot(x, y, color=INK, linewidth=1.4, linestyle=(0, (4, 2)), label="Oracle (knows the true gaps)", zorder=2)


def fig_oracle():
    df = pd.read_csv(RES / "oracle.csv")
    series = {1: ("One release, K = 1 (centralized)", ORANGE, "s", "--"), 5: ("K = 5 clients (ours)", BLUE, "o", "-"),
              20: ("K = 20 clients", AQUA, "^", ":")}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
    x = np.arange(len(EPS_ORDER))
    for ax, eta in zip(axes, (0.10, 0.20)):
        d = df[df.eta == eta]
        oracle_line(ax, x, np.full(len(x), d.oracle.mean()))
        for k, spec in series.items():
            line(ax, x, d[d.k == k].groupby("eps").saving.mean().reindex(EPS_ORDER).values, spec)
        ax.set_title(f"η = {eta:.2f}")
        eps_axis(ax)
        pct(ax, 1.0)
    axes[0].set_ylabel("Expected cost saving")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Distance to the oracle: certified saving vs. the best achievable under the same constraint",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig7_oracle")


def fig_pool():
    df = pd.read_csv(RES / "pool.csv")
    sizes = sorted(df.candidates.unique())
    series = {1.0: ("ε = 1", "#86b6ef", "^", ":"), 4.0: ("ε = 4", BLUE, "o", "-"), np.inf: ("no privacy", "#104281", "s", "--")}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
    x = np.arange(len(sizes))
    for ax, eta in zip(axes, (0.10, 0.20)):
        d = df[df.eta == eta]
        oracle_line(ax, x, d.groupby("candidates").oracle.mean().reindex(sizes).values)
        for eps, spec in series.items():
            line(ax, x, d[d.eps == eps].groupby("candidates").saving.mean().reindex(sizes).values, spec)
        ax.set_xticks(x)
        ax.set_xticklabels(sizes)
        ax.set_xlabel("Candidate models in the pool (plus the reference)")
        ax.set_title(f"η = {eta:.2f}")
        pct(ax, 1.0)
    axes[0].set_ylabel("Expected cost saving")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Model-pool size: more candidates help the oracle more than the certified router",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig8_pool")

if __name__ == "__main__":
    for f in (fig_privacy, fig_coverage, fig_fragmentation, fig_features, fig_frontier, fig_system, fig_oracle, fig_pool):
        f()
        print("wrote", f.__name__)
