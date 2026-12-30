"""Figures for the README and slides. Run backtest.py and hedging.py first."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import PORTFOLIOS
from compare import RESULTS, load, mean_and_error

SLIDES = RESULTS.parent / "slides"
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "font.size": 11, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})


def bars_with_errors(gains):
    mean, se = np.transpose([mean_and_error(g) for g in gains])
    return mean, 1.96 * se


def gain(loss):
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for name, color, shift, models in [
        ("Linear", "0.65", -0.18, ["linear_own", "linear_market"]),
        ("Neural network", "C0", 0.18, ["network_own", "network_market"]),
    ]:
        height, error = bars_with_errors([loss.garch - loss[m] for m in models])
        ax.bar(np.arange(2) + shift, height, 0.34, yerr=error, color=color, label=name,
               capsize=3, error_kw={"lw": 1})
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(2), ["Own history", "Own history + market"])
    ax.set_ylabel("QLIKE gain over GARCH")
    ax.legend(loc="upper left")
    fig.savefig(SLIDES / "gain.pdf")
    fig.savefig(RESULTS / "gain.png", dpi=200)


def cumulative(loss):
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for model, label, color, style in [
        ("network_market", "Network with market", "C0", "-"),
        ("linear_market", "Linear with market", "0.35", "-"),
        ("network_own", "Network, own history", "C0", "--"),
        ("garch_10y", "Ten-year GARCH", "C3", "-"),
    ]:
        ax.plot((loss.garch - loss[model]).cumsum(), color=color, ls=style, lw=1.3, label=label)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Cumulative QLIKE gain")
    ax.legend()
    ax.margins(x=0.01)
    fig.savefig(SLIDES / "cumulative.pdf")


def market_effect(panel):
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    losses = [panel[f"qlike_{g}"].unstack() for g in PORTFOLIOS]
    mean, error = bars_with_errors([x.network_own - x.network_market for x in losses])
    ax.errorbar(range(3), mean, yerr=error, fmt="o", color="C0", capsize=4, lw=1.4)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(3), ["Long-only", "Random long-short", "Dollar-neutral"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("QLIKE gain from adding market data")
    fig.savefig(SLIDES / "portfolios.pdf")


def fixing_errors():
    table = pd.read_csv(RESULTS / "hedging.csv")
    table = table[(table.industries == 49) & (table.measure == "realized / forecast variance on top days")]
    table = table.set_index(["group", "model"])
    models = ["own", "market", "own_corr", "market_corr"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3), sharey=True)
    for ax, group, title in zip(axes, ["long_only", "dollar_neutral"], ["Long-only", "Dollar-neutral"]):
        for x, model in enumerate(models):
            ratio, se = table.loc[(group, model), ["value", "se"]]
            ax.errorbar(x, ratio, yerr=1.96 * se, fmt="o", ms=7, capsize=3, lw=1.2, color="0.6" if x == 0 else "C0")
            ax.annotate(f"{ratio:.2f}", (x, ratio), xytext=(7, 7 if ratio >= 1 else -7),
                        textcoords="offset points", va="center")
        ax.axhline(1, color="k", lw=0.8, zorder=0)
        ax.set_xticks(range(4), ["Neither", "Volatility", "Correlation", "Both"])
        ax.set_xlim(-0.4, 3.6)
        ax.set_xlabel("Error fixed")
        ax.set_title(title, fontsize=11)
    axes[1].text(-0.3, 1.38, "Above 1: too little risk forecast\nBelow 1: too much", va="center", color="0.35")
    axes[0].set_ylabel("Realized variance / forecast")
    fig.tight_layout()
    fig.savefig(SLIDES / "turbulent.pdf")


if __name__ == "__main__":
    panel = load(49, 2000, 2026)
    loss = panel.filter(like="industry_").mean(axis=1).unstack()
    gain(loss)
    cumulative(loss)
    market_effect(panel)
    fixing_errors()
