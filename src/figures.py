"""Figures of the paper, drawn from saved results only.

fig_reliability.pdf  S&P 500: IC by disagreement tercile; double sort on |forecast|; IC by year
fig_decisions.pdf    S&P 500: Sharpe ratio against portfolio size (raw vs EB); pairwise concordance by forecast
                     gap for pairs with low and high contrast uncertainty
fig_simulation.pdf   simulation: top-10 alpha capture by regime; realized IC by disagreement tercile

Text is typeset by XeLaTeX through the PGF backend, so the figures use the paper's font with embedded
outline fonts. Error bars are 95% intervals: Newey-West for monthly series, Student t over replications.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from portfolio import newey_west_t, sharpe, to_excess  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "paper", "figures")
TAG = "vs_primary"
# Validated categorical slots (light mode) and text/grid inks
BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#8a8985", "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "pgf.texsystem": "xelatex", "pgf.rcfonts": False, "pgf.preamble": r"\usepackage{fontspec}",
    "font.family": "serif", "font.size": 8.5,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def ci_mean(x, lags=3):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    m = x.mean(); t = newey_west_t(x, lags)
    se = abs(m / t) if t != 0 else np.nan
    return m, 1.96 * se


def t_half(entry):
    """Half-width of a 95% Student-t interval from a {'mean','se','n'} summary."""
    n = entry.get("n", 6)
    return student_t.ppf(0.975, n - 1) * entry["se"]


def panel_label(ax, s):
    ax.set_title(s, loc="left", fontweight="bold", color=INK)


def bars(ax, groups, series, values, errs, colors, ylabel, legend=True):
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for j, (name, col) in enumerate(zip(series, colors)):
        ax.bar(x + (j - (n - 1) / 2) * w, values[j], w * 0.92, yerr=errs[j] if errs is not None else None,
               color=col, label=name, error_kw={"elinewidth": 0.7, "capsize": 1.8, "ecolor": MUTED}, zorder=3)
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    ax.axhline(0, color=MUTED, lw=0.6, zorder=2)
    if legend:
        ax.legend(loc="upper left", ncol=n, handlelength=1.0, columnspacing=1.0)


def fig_simulation():
    s = json.load(open(os.path.join(ROOT, "results", "simulation", "summary.json")))
    rel = json.load(open(os.path.join(ROOT, "results", TAG, "summary_sp500.json")))["reliability"]
    regs = ["A_name_specific", "B_noise_directions", "C_signal_directions"]
    labels = ["Regime A", "Regime B", "Regime C"]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.35), gridspec_kw={"width_ratios": [1.15, 1]})
    raw = [s[r]["cap_raw_10"]["mean"] for r in regs]; eb = [s[r]["cap_eb_10"]["mean"] for r in regs]
    raw_e = [t_half(s[r]["cap_raw_10"]) for r in regs]; eb_e = [t_half(s[r]["cap_eb_10"]) for r in regs]
    bars(axs[0], labels, ["Raw ranking", "Shrunk by disagreement"], [raw, eb], [raw_e, eb_e], [BLUE, ORANGE],
         "True alpha of top 10 / oracle")
    axs[0].set_ylim(0, 1.18); axs[0].legend(loc="upper left", ncol=2, handlelength=1.0)
    panel_label(axs[0], "(a) Alpha captured by the top 10 names")
    B, C = s["B_noise_directions"], s["C_signal_directions"]
    lo = [B["ic_real_lo"]["mean"], C["ic_real_lo"]["mean"], rel["ic_lo"]["mean"]]
    hi = [B["ic_real_hi"]["mean"], C["ic_real_hi"]["mean"], rel["ic_hi"]["mean"]]
    lo_e = [t_half(B["ic_real_lo"]), t_half(C["ic_real_lo"]), 1.96 * abs(rel["ic_lo"]["mean"] / rel["ic_lo"]["t"])]
    hi_e = [t_half(B["ic_real_hi"]), t_half(C["ic_real_hi"]), 1.96 * abs(rel["ic_hi"]["mean"] / rel["ic_hi"]["t"])]
    bars(axs[1], ["Regime B", "Regime C", r"S\&P 500"], ["Low disagreement", "High disagreement"],
         [lo, hi], [lo_e, hi_e], [BLUE, ORANGE], "Realized rank IC")
    axs[1].set_ylim(0, 0.17)
    panel_label(axs[1], "(b) Realized IC by disagreement tercile")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(FIG, "fig_simulation.pdf"))
    plt.close(fig)


def fig_reliability():
    rel = pd.read_csv(os.path.join(ROOT, "results", TAG, "reliability_sp500.csv"), index_col=0, parse_dates=True)
    summ = json.load(open(os.path.join(ROOT, "results", TAG, "summary_sp500.json")))["reliability"]
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.5), gridspec_kw={"width_ratios": [0.85, 1.15, 1.3]})
    vals, errs = zip(*[ci_mean(rel[c]) for c in ("ic_lo", "ic_mid", "ic_hi")])
    axs[0].bar(np.arange(3), vals, 0.62, yerr=errs, color=[BLUE, GRAY, ORANGE], zorder=3,
               error_kw={"elinewidth": 0.7, "capsize": 1.8, "ecolor": MUTED})
    axs[0].set_xticks(range(3), ["Low", "Mid", "High"]); axs[0].set_xlabel("Disagreement tercile")
    axs[0].set_ylabel("Rank IC (3-month)"); axs[0].axhline(0, color=MUTED, lw=0.6)
    axs[0].set_ylim(-0.01, 0.19)
    panel_label(axs[0], "(a) IC by disagreement")
    lo = [summ[f"ds_ic_absm{t}_slo"]["mean"] for t in range(3)]
    hi = [summ[f"ds_ic_absm{t}_shi"]["mean"] for t in range(3)]
    lo_e = [1.96 * abs(summ[f"ds_ic_absm{t}_slo"]["mean"] / summ[f"ds_ic_absm{t}_slo"]["t"]) for t in range(3)]
    hi_e = [1.96 * abs(summ[f"ds_ic_absm{t}_shi"]["mean"] / summ[f"ds_ic_absm{t}_shi"]["t"]) for t in range(3)]
    bars(axs[1], ["Weak", "Mid", "Strong"], ["Low disagreement", "High disagreement"], [lo, hi],
         [lo_e, hi_e], [BLUE, ORANGE], "", legend=False)
    axs[1].set_xlabel(r"Forecast-strength tercile, $|m|$"); axs[1].set_ylim(-0.01, 0.19)
    panel_label(axs[1], r"(b) Same, holding $|m|$ fixed")
    yr = rel.groupby(rel.index.year)[["ic_lo", "ic_hi"]].mean()
    axs[2].plot(yr.index, yr["ic_lo"], color=BLUE, lw=1.6, marker="o", ms=3.2, label="Low disagreement")
    axs[2].plot(yr.index, yr["ic_hi"], color=ORANGE, lw=1.6, marker="o", ms=3.2, label="High disagreement")
    axs[2].axhline(0, color=MUTED, lw=0.6)
    axs[2].set_ylabel("Mean monthly rank IC"); axs[2].set_xticks([2006, 2010, 2014, 2018])
    axs[2].set_ylim(-0.1, 0.25)
    panel_label(axs[2], "(c) By calendar year")
    h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.62, 1.04), handlelength=1.4)
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(FIG, "fig_reliability.pdf"))
    plt.close(fig)


def fig_decisions():
    p = pd.read_csv(os.path.join(ROOT, "results", TAG, "portfolio_returns_sp500.csv"), index_col=0, parse_dates=True)
    pr = pd.read_csv(os.path.join(ROOT, "results", TAG, "pairs_sp500.csv"), index_col=0, parse_dates=True)
    Ks = [5, 10, 20, 30, 50]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.4))
    for rule, col, lab in [("raw", BLUE, "Raw ranking"), ("eb", ORANGE, "Shrunk by disagreement")]:
        axs[0].plot(Ks, [sharpe(to_excess(p[f"{rule}_{K}"])) for K in Ks], color=col, lw=1.6, marker="o", ms=3.5,
                    label=lab)
    sb = sharpe(to_excess(p["bench"]))
    axs[0].axhline(sb, color=GRAY, lw=1.2, ls=(0, (4, 3)))
    axs[0].text(5, sb + 0.012, "Equal-weight covered universe", color=MUTED, ha="left", va="bottom", fontsize=8)
    axs[0].set_xlabel("Number of stocks $K$"); axs[0].set_ylabel("Sharpe ratio, excess, net of costs")
    axs[0].set_xticks(Ks); axs[0].set_ylim(0.45, 0.95)
    axs[0].legend(loc="lower right", bbox_to_anchor=(1.0, 0.24), handlelength=1.2)
    panel_label(axs[0], "(a) Portfolios: shrinkage does not help")
    x = np.arange(1, 11)
    for key, col, lab in [("lowv", BLUE, "Low contrast uncertainty"), ("highv", ORANGE, "High contrast uncertainty")]:
        m, e = zip(*[ci_mean(pr[f"conc_d{k}_{key}"]) for k in range(10)])
        axs[1].errorbar(x, m, yerr=e, color=col, lw=1.6, marker="o", ms=3.2, capsize=1.6, elinewidth=0.7,
                        label=lab)
    axs[1].axhline(0.5, color=MUTED, lw=0.6)
    axs[1].set_xlabel(r"Decile of the forecast gap $|m_i-m_j|$"); axs[1].set_ylabel("Pairs ordered correctly")
    axs[1].set_xticks([1, 3, 5, 7, 9]); axs[1].set_ylim(0.49, 0.58)
    axs[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}\\%"))
    axs[1].legend(loc="upper left", handlelength=1.2)
    panel_label(axs[1], "(b) Pairs: uncertainty marks better order")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(FIG, "fig_decisions.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_reliability(); fig_decisions(); fig_simulation()
    print("figures written to", FIG)
