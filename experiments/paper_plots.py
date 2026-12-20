"""Figures for the written report, in a print style -> ../report/figures/*.pdf.

Reads the same results/*.csv as experiments.plots; only the styling differs. Figures are drawn at
their final printed size (text width 6.5 in), so the font sizes below are the sizes on the page.

    .venv/bin/python -m experiments.paper_plots
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT.parent / "report" / "figures"

BLUE, ORANGE, GREEN, YELLOW = "#1f6fd0", "#f0906a", "#5cc6a2", "#f0bf45"
INK, GRID = "#000000", "#d9d9d9"
TEXTWIDTH = 6.5

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4, "axes.axisbelow": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.color": INK, "ytick.color": INK,
    "lines.linewidth": 1.1, "lines.markersize": 4.2,
    "legend.frameon": False, "legend.handlelength": 2.0, "legend.columnspacing": 1.6,
    "legend.handletextpad": 0.5, "legend.borderaxespad": 0.3,
    "pdf.fonttype": 42,
})

# label, colour, marker, linestyle, filled marker
REGIME = {"collab": ("Collaborative (ours)", BLUE, "o", "-", True),
          "central": ("Centralized DP", ORANGE, "s", (0, (5, 2)), False),
          "local": ("Local only", GREEN, "^", (0, (1, 1.5)), False)}
RULE = {"cert": ("Certificate (ours)", BLUE, "o", "-", True),
        "credible": ("Posterior credible bound", ORANGE, "s", (0, (5, 2)), False),
        "bayes": ("Posterior mean", GREEN, "^", (0, (1, 1.5)), False),
        "mean": ("Plug-in mean", YELLOW, "D", (0, (4, 1.5, 1, 1.5)), False)}
EPS_ORDER = [0.5, 1.0, 2.0, 4.0, 8.0, np.inf]
EPS_LABEL = r"Privacy budget $\varepsilon$"


def line(ax, x, y, spec, err=None):
    """One series: solid line, round marker, identified by colour. The proposed method (last field
    of the spec) is drawn heavier and on top; baselines are thinner so that they recede."""
    label, color, ours = spec[0], spec[1], spec[-1]
    ax.plot(x, 100 * np.asarray(y, float), color=color, marker="o", linestyle="-", label=label,
            linewidth=2.0 if ours else 0.9, markersize=5.0 if ours else 3.0,
            markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.6 if ours else 0.3,
            clip_on=False, zorder=5 if ours else 3)
    if err is not None:
        y, err = 100 * np.asarray(y, float), 100 * np.asarray(err, float)
        ax.fill_between(x, y - err, y + err, color=color, alpha=0.18 if ours else 0.10, linewidth=0, zorder=2)


def eps_axis(ax, label=True):
    ax.set_xticks(range(len(EPS_ORDER)))
    ax.set_xticklabels([r"$\infty$" if np.isinf(e) else f"{e:g}" for e in EPS_ORDER])
    ax.set_xlim(-0.25, len(EPS_ORDER) - 0.75)
    if label:
        ax.set_xlabel(EPS_LABEL)


def yaxis(ax, top=100, step=20):
    ax.set_ylim(0, top)
    ax.set_yticks(np.arange(0, top + 1, step))


def panel(ax, letter, text):
    ax.set_title(f"({letter}) {text}", pad=4)


def top_legend(fig, ax, ncol, y=1.0):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def sem(g):
    return g.std(ddof=1) / np.sqrt(g.count())


def fig_privacy():
    df = pd.read_csv(RES / "privacy.csv")
    df = df[df.rule == "cert"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.1), sharey=True)
    x = np.arange(len(EPS_ORDER))
    for ax, letter, eta in zip(axes, "ab", (0.10, 0.20)):
        for regime, spec in REGIME.items():
            g = df[(df.eta == eta) & (df.regime == regime)].groupby("eps").saving
            line(ax, x, g.mean().reindex(EPS_ORDER).values, spec, sem(g).reindex(EPS_ORDER).values)
        panel(ax, letter, rf"$\eta = {eta:.2f}$")
        eps_axis(ax)
        yaxis(ax, 80)
    axes[0].set_ylabel("Certified cost saving (%)")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.2)
    top_legend(fig, axes[0], 3)
    save(fig, "fig1_privacy")


def fig_coverage():
    df = pd.read_csv(RES / "coverage.csv")
    df = df[df.k == 5]
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 3.55), sharex=True, sharey=True)
    x = np.arange(len(EPS_ORDER))
    for j, eta in enumerate((0.10, 0.20)):
        for rule, spec in RULE.items():
            d = df[(df.eta == eta) & (df.rule == rule)].groupby("eps")
            line(axes[0, j], x, d.violation.mean().reindex(EPS_ORDER).values, spec)
            line(axes[1, j], x, d.saving.mean().reindex(EPS_ORDER).values, spec)
        axes[0, j].axhline(5, color=INK, linewidth=0.7, linestyle=(0, (2, 2)), zorder=1,
                           label=r"Target $\beta = 5\%$" if j == 0 else None)
        panel(axes[0, j], "ab"[j], rf"Violation probability, $\eta = {eta:.2f}$")
        panel(axes[1, j], "cd"[j], rf"Expected cost saving, $\eta = {eta:.2f}$")
        eps_axis(axes[0, j], label=False)
        eps_axis(axes[1, j])
        yaxis(axes[0, j])
        yaxis(axes[1, j])
    axes[0, 0].set_ylabel("Violation probability (%)")
    axes[1, 0].set_ylabel("Expected cost saving (%)")
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=1.2, h_pad=0.9)
    top_legend(fig, axes[0, 0], 5)
    save(fig, "fig2_coverage")


def fig_fragmentation():
    df = pd.read_csv(RES / "fragmentation.csv")
    df = df[(df.rule == "cert") & (df.eta == 0.20)]
    ks = sorted(df.k.unique())
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.1), sharey=True)
    x = np.arange(len(ks))
    for ax, letter, eps in zip(axes, "ab", (1.0, 4.0)):
        for regime in ("collab", "local"):
            g = df[(df.eps == eps) & (df.regime == regime)].groupby("k").saving
            line(ax, x, g.mean().reindex(ks).values, REGIME[regime], sem(g).reindex(ks).values)
        ax.set_xticks(x)
        ax.set_xticklabels(ks)
        ax.set_xlim(-0.25, len(ks) - 0.75)
        ax.set_xlabel(r"Number of clients $K$")
        panel(ax, letter, rf"$\varepsilon = {eps:g}$")
        yaxis(ax, 80)
    axes[0].set_ylabel("Certified cost saving (%)")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.2)
    top_legend(fig, axes[0], 2)
    save(fig, "fig3_fragmentation")


def fig_features():
    df = pd.read_csv(RES / "features.csv")
    df = df[df.rule == "cert"]
    series = [("partition", 8, "Partition, 8 cells (ours)", BLUE, "o", "-", True),
              ("partition", 32, "Partition, 32 cells", ORANGE, "s", (0, (5, 2)), False),
              ("pca", 2, r"PCA, $d = 2$", GREEN, "^", (0, (1, 1.5)), False),
              ("pca", 8, r"PCA, $d = 8$", YELLOW, "D", (0, (4, 1.5, 1, 1.5)), False)]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.1), sharey=True)
    x = np.arange(len(EPS_ORDER))
    for ax, letter, eta in zip(axes, "ab", (0.10, 0.20)):
        for feature, size, *spec in series:
            g = df[(df.eta == eta) & (df.feature == feature) & (df["size"] == size)].groupby("eps").saving
            line(ax, x, g.mean().reindex(EPS_ORDER).values, tuple(spec))
        panel(ax, letter, rf"$\eta = {eta:.2f}$")
        eps_axis(ax)
        yaxis(ax)
    axes[0].set_ylabel("Certified cost saving (%)")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.2)
    top_legend(fig, axes[0], 4)
    save(fig, "fig4_features")


def fig_frontier():
    df = pd.read_csv(RES / "frontier.csv")
    series = [("fed-kmeans (non-private)", "Federated K-means (non-private)", ORANGE, (0, (5, 2))),
              ("ours cert (eps=4)", r"Certificate, $\varepsilon = 4$ (ours)", BLUE, "-"),
              ("ours mean (eps=4)", r"Plug-in mean, $\varepsilon = 4$", YELLOW, (0, (4, 1.5, 1, 1.5)))]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ref_cost = ref_q = None
    for method, label, color, ls in series:
        d = df[df.method == method].copy()
        d["pos"] = d.groupby("seed").cumcount()
        m = d.groupby("pos")[["cost", "quality"]].mean().sort_values("cost")
        m["quality"] = m.quality.cummax()  # best quality achievable at or below each cost
        ours = method.startswith("ours cert")
        ax.plot(m.cost * 1e3, m.quality, color=color, linestyle="-", label=label,
                linewidth=2.0 if ours else 0.9, zorder=5 if ours else 3)
        if method.startswith("ours cert"):
            ref_q, ref_cost = d[d.knob == 0.0].quality.mean(), d[d.knob == 0.0].cost.mean()
    ax.plot([ref_cost * 1e3], [ref_q], marker="*", color=INK, markersize=7, linestyle="none",
            label="Reference model only", zorder=4, clip_on=False)
    ax.set_xlabel(r"Mean cost per request ($10^{-3}$ USD)")
    ax.set_ylabel("Mean quality")
    ax.set_xlim(0, 3.5)
    ax.set_ylim(0.3, 0.82)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "fig5_frontier")


def oracle_line(ax, x, y):
    ax.plot(x, 100 * np.asarray(y, float), color=INK, linewidth=0.9, linestyle=(0, (3, 2)), label="Oracle", zorder=2)


def fig_oracle():
    df = pd.read_csv(RES / "oracle.csv")
    series = {1: (r"Certified, $K = 1$", ORANGE, "s", (0, (5, 2)), False),
              5: (r"Certified, $K = 5$", BLUE, "o", "-", True),
              20: (r"Certified, $K = 20$", GREEN, "^", (0, (1, 1.5)), False)}
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.1), sharey=True)
    x = np.arange(len(EPS_ORDER))
    for ax, letter, eta in zip(axes, "ab", (0.10, 0.20)):
        d = df[df.eta == eta]
        oracle_line(ax, x, np.full(len(x), d.oracle.mean()))
        for k, spec in series.items():
            line(ax, x, d[d.k == k].groupby("eps").saving.mean().reindex(EPS_ORDER).values, spec)
        panel(ax, letter, rf"$\eta = {eta:.2f}$")
        eps_axis(ax)
        yaxis(ax)
    axes[0].set_ylabel("Expected cost saving (%)")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.2)
    top_legend(fig, axes[0], 4)
    save(fig, "fig7_oracle")


def fig_pool():
    df = pd.read_csv(RES / "pool.csv")
    sizes = sorted(df.candidates.unique())
    series = {np.inf: ("No privacy noise", "#8a8f98", "s", (0, (5, 2)), False),
              4.0: (r"$\varepsilon = 4$", BLUE, "o", "-", True),
              1.0: (r"$\varepsilon = 1$", "#b9bdc4", "^", (0, (1, 1.5)), False)}
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.1), sharey=True)
    x = np.arange(len(sizes))
    for ax, letter, eta in zip(axes, "ab", (0.10, 0.20)):
        d = df[df.eta == eta]
        oracle_line(ax, x, d.groupby("candidates").oracle.mean().reindex(sizes).values)
        for eps, spec in series.items():
            line(ax, x, d[d.eps == eps].groupby("candidates").saving.mean().reindex(sizes).values, spec)
        ax.set_xticks(x)
        ax.set_xticklabels(sizes)
        ax.set_xlim(-0.25, len(sizes) - 0.75)
        ax.set_xlabel(r"Number of candidate models $M - 1$")
        panel(ax, letter, rf"$\eta = {eta:.2f}$")
        yaxis(ax)
    axes[0].set_ylabel("Expected cost saving (%)")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.2)
    top_legend(fig, axes[0], 4)
    save(fig, "fig8_pool")


if __name__ == "__main__":
    for f in (fig_privacy, fig_coverage, fig_fragmentation, fig_features, fig_frontier, fig_oracle, fig_pool):
        f()
        print("wrote", f.__name__)
