"""Fit all models each January, forecast the year day by day and save the scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from correction import corrected_volatility
from data import load_returns
from garch import expected_return, fit_dcc, garch_volatility

ALPHA = 0.025
DAILY = Path(__file__).parent / "results" / "daily"
PORTFOLIOS = ("long_only", "long_short", "dollar_neutral")
MODELS = ("garch", "garch_10y", "linear_own", "linear_market", "network_own", "network_market")


def portfolios(d):
    """100 random portfolios of each kind, absolute weights sum to 1."""
    rng = np.random.default_rng(0)
    long = rng.dirichlet(np.ones(d), 100)
    signs = rng.choice([-1, 1], size=long.shape)
    # redraw if all signs are the same (happens with 5 industries)
    while (one_side := np.abs(signs.sum(axis=1)) == d).any():
        signs[one_side] = rng.choice([-1, 1], size=(one_side.sum(), d))
    signed = long * signs
    buys, sells = signed.clip(min=0), (-signed).clip(min=0)
    neutral = 0.5 * (buys / buys.sum(axis=1, keepdims=True) - sells / sells.sum(axis=1, keepdims=True))
    return dict(long_only=long, long_short=signed, dollar_neutral=neutral)


def volatilities(e, n_train, steps=1500):
    """Volatility forecasts of all six models."""
    garch = garch_volatility(e, n_train)
    yield "garch", garch
    yield "garch_10y", garch_volatility(e, n_train, base=garch, window=10 * 252)
    for name, linear, market in [
        ("linear_own", True, False), ("linear_market", True, True),
        ("network_own", False, False), ("network_market", False, True),
    ]:
        yield name, corrected_volatility(e, garch, n_train, steps=steps, linear=linear, market=market)


def portfolio_forecast(model, weights, start):
    """Exact, since a weighted sum of joint Student-t returns is Student-t."""
    nu = model.nu
    mean = model.mean[start:] @ weights.T
    w = weights * model.vol[start:, None, :]
    variance = ((w @ model.corr[start:]) * w).sum(axis=2)
    # a standard Student-t has variance nu / (nu - 2)
    scale = np.sqrt(variance * (nu - 2) / nu)
    q = t.ppf(ALPHA, nu)
    tail_mean = -t.pdf(q, nu) * (nu + q**2) / ((nu - 1) * ALPHA)
    return mean, variance, mean + scale * q, mean + scale * tail_mean


def qlike(surprise, variance):
    """Loss for a variance forecast, lower is better."""
    return np.log(variance) + surprise**2 / variance


def fz0(y, var, es):
    """Joint loss for VaR and ES. Both are returns here, so ES has to be negative."""
    if not ((es < 0) & (es <= var)).all():
        raise ValueError("Invalid VaR or ES")
    return (y <= var) * (var - y) / (ALPHA * -es) + var / es + np.log(-es) - 1


def run_year(returns, year):
    """One row per model and day."""
    returns = returns.loc[:str(year)]
    n = int((returns.index.year < year).sum())
    r = returns.to_numpy()
    mean = expected_return(r, n)
    e = r - mean
    groups = portfolios(r.shape[1])
    weights = np.vstack([groups[g] for g in PORTFOLIOS])
    y = r[n:] @ weights.T
    rows = []
    for name, vol in volatilities(e, n):
        center, variance, var, es = portfolio_forecast(fit_dcc(r, mean, vol, n), weights, n)
        frame = pd.DataFrame(qlike(e[n:], vol[n:]**2), index=returns.index[n:], columns=returns.columns)
        frame = frame.add_prefix("industry_")
        scores = {"qlike": qlike(y - center, variance), "fz0": fz0(y, var, es), "breach": y <= var}
        for score, values in scores.items():
            for group, x in zip(PORTFOLIOS, np.split(values, len(PORTFOLIOS), axis=1)):
                frame[f"{score}_{group}"] = x.mean(axis=1)
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"Non-finite scores for {name}")
        rows.append(frame.assign(model=name))
    return pd.concat(rows).rename_axis("date").reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--industries", type=int, choices=[5, 12, 30, 49], default=49)
    parser.add_argument("--years", type=int, nargs=2, default=[1990, 2026], metavar=("FIRST", "LAST"))
    args = parser.parse_args()
    DAILY.mkdir(parents=True, exist_ok=True)
    returns = load_returns(args.industries)
    for year in range(args.years[0], args.years[1] + 1):
        path = DAILY / f"{args.industries}_{year}.csv"
        if not path.exists():
            scores = run_year(returns, year)
            # write to .tmp first, so a stopped job doesn't leave a partial csv
            scores.to_csv(path.with_suffix(".tmp"), index=False)
            path.with_suffix(".tmp").replace(path)
            print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
