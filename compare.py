"""Summarize the daily scores. Gain = loss of the benchmark minus loss of the model."""

import numpy as np
import pandas as pd

from backtest import DAILY, MODELS, PORTFOLIOS

RESULTS = DAILY.parent
PERIODS = {"1990-1999": (1990, 1999), "2000-2026": (2000, 2026)}


def load(d, first, last):
    frames = [pd.read_csv(DAILY / f"{d}_{y}.csv", parse_dates=["date"]) for y in range(first, last + 1)]
    return pd.concat(frames).set_index(["date", "model"]).sort_index()


def mean_and_error(x):
    """Mean and standard error, using 20-day blocks because of autocorrelation."""
    return x.mean(), x.groupby(np.arange(len(x)) // 20).mean().sem()


def effects(loss):
    """Daily loss differences between pairs of models."""
    market_linear = loss.linear_own - loss.linear_market
    market_network = loss.network_own - loss.network_market
    return {
        "market data, linear": market_linear,
        "market data, network": market_network,
        "hidden layer, own history": loss.linear_own - loss.network_own,
        "hidden layer, with market data": loss.linear_market - loss.network_market,
        "interaction": market_network - market_linear,
        "linear with market vs network without": loss.network_own - loss.linear_market,
    }


def summarize(d, period):
    panel = load(d, *PERIODS[period])
    industries = panel.filter(like="industry_")
    losses = {("qlike", "industries"): industries.mean(axis=1).unstack()}
    losses |= {(s, g): panel[f"{s}_{g}"].unstack() for s in ("qlike", "fz0") for g in PORTFOLIOS}
    gains, parts = [], []
    for key, loss in losses.items():
        for model in MODELS:
            for base in ("garch", "garch_10y"):
                if model != base:
                    gains.append((*key, model, base, *mean_and_error(loss[base] - loss[model])))
        parts += [(*key, effect, *mean_and_error(gap)) for effect, gap in effects(loss).items()]
    breaches = [(g, m, panel[f"breach_{g}"].unstack()[m].mean()) for g in PORTFOLIOS for m in MODELS]
    by_industry = industries.groupby("model").mean().T.rename_axis("industry").reset_index()
    by_industry["industry"] = by_industry.industry.str.removeprefix("industry_")
    daily = losses["qlike", "industries"]
    tables = {
        "gains": pd.DataFrame(gains, columns=["score", "group", "model", "benchmark", "gain", "se"]),
        "effects": pd.DataFrame(parts, columns=["score", "group", "effect", "gain", "se"]),
        "breaches": pd.DataFrame(breaches, columns=["group", "model", "rate"]),
        "by_industry": by_industry,
        "by_year": daily.groupby(daily.index.year).mean().rename_axis("year").reset_index(),
    }
    for table in tables.values():
        table.insert(0, "industries", d)
        table.insert(1, "period", period)
    return tables


if __name__ == "__main__":
    summaries = [summarize(d, p) for d in (5, 12, 30, 49) for p in PERIODS]
    for name in summaries[0]:
        table = pd.concat([s[name] for s in summaries])
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.5f")
