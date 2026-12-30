"""Look at why dollar-neutral portfolios get worse with market data.

Model names in results/hedging.csv:
own, market              network without / with market data
own_corr, market_corr    same, but with higher correlations (see RAISE)
market_only              own, with the extra variance added to the market part only
"""

import argparse

import numpy as np
import pandas as pd

from backtest import DAILY, PORTFOLIOS, portfolios, qlike
from compare import PERIODS, RESULTS, mean_and_error
from correction import corrected_volatility
from data import load_returns
from garch import expected_return, fit_dcc, garch_volatility


# raises the average correlation on the top days from 0.49 to 0.55 (the realized one)
RAISE = 0.114


def market_part(cov):
    """Part of the covariance explained by the equal-weight market."""
    with_market = cov.mean(axis=2)
    return with_market[:, :, None] * with_market[:, None, :] / cov.mean(axis=(1, 2))[:, None, None]


def average_correlation(products):
    """Mean of the off-diagonal entries for each day."""
    d = products.shape[1]
    return (products.sum(axis=(1, 2)) - np.trace(products, axis1=1, axis2=2)) / (d * (d - 1))


def run_year(returns, year):
    returns = returns.loc[:str(year)]
    n = int((returns.index.year < year).sum())
    r = returns.to_numpy()
    mean = expected_return(r, n)
    e = r - mean
    garch = garch_volatility(e, n)
    vol, cov = {}, {}
    for name, market in [("own", False), ("market", True)]:
        model = fit_dcc(r, mean, corrected_volatility(e, garch, n, market=market), n)
        vol[name] = model.vol[n:]
        product = vol[name][:, :, None] * vol[name][:, None, :]
        cov[name] = model.corr[n:] * product
        cov[f"{name}_corr"] = (1 - RAISE) * cov[name] + RAISE * product
        if name == "own":
            corr = model.corr[n:]
    e = e[n:]
    z = e / vol["own"]
    common = market_part(cov["own"])
    extra = np.trace(cov["market"] - cov["own"], axis1=1, axis2=2) / np.trace(common, axis1=1, axis2=2)
    cov["market_only"] = cov["own"] + extra.clip(-0.8)[:, None, None] * common

    rows = pd.DataFrame({
        "date": returns.index[n:],
        "raised": np.log(vol["market"] / vol["own"]).mean(axis=1),
        "forecast_corr": average_correlation(corr),
        "shock_product": average_correlation(z[:, :, None] * z[:, None, :]),
        "shock_square": (z**2).mean(axis=1),
    })
    for group, w in portfolios(e.shape[1]).items():
        for name, c in cov.items():
            variance = ((w @ c) * w).sum(axis=2)
            rows[f"ratio_{group}_{name}"] = ((e @ w.T)**2 / variance).mean(axis=1)
            rows[f"qlike_{group}_{name}"] = qlike(e @ w.T, variance).mean(axis=1)
    return rows


def summarize(d):
    first, last = PERIODS["2000-2026"]
    days = pd.concat([pd.read_csv(DAILY / f"hedging_{d}_{y}.csv") for y in range(first, last + 1)], ignore_index=True)
    # top 20% of days by how much market data raises the forecasts
    top = days[days.raised >= days.raised.quantile(0.8)]
    out = [("correlation on top days", "all industries", "forecast", top.forecast_corr.mean(), None),
           ("correlation on top days", "all industries", "realized",
            top.shock_product.mean() / top.shock_square.mean(), None)]
    for group in PORTFOLIOS:
        for name in ("own", "market", "own_corr", "market_corr", "market_only"):
            out.append(("realized / forecast variance on top days", group, name,
                        *mean_and_error(top[f"ratio_{group}_{name}"])))
        for name in ("market", "market_only"):
            out.append(("gain over own history, all days", group, name,
                        *mean_and_error(days[f"qlike_{group}_own"] - days[f"qlike_{group}_{name}"])))
    table = pd.DataFrame(out, columns=["measure", "group", "model", "value", "se"])
    table.insert(0, "industries", d)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one year, or all missing years and the summary.")
    parser.add_argument("--industries", type=int, choices=[5, 12, 30, 49], default=49)
    parser.add_argument("--year", type=int)
    args = parser.parse_args()
    first, last = PERIODS["2000-2026"]
    DAILY.mkdir(parents=True, exist_ok=True)
    returns = load_returns(args.industries)
    for year in [args.year] if args.year else range(first, last + 1):
        path = DAILY / f"hedging_{args.industries}_{year}.csv"
        if not path.exists():
            # write to .tmp first, see backtest.py
            run_year(returns, year).to_csv(path.with_suffix(".tmp"), index=False)
            path.with_suffix(".tmp").replace(path)
            print("wrote", path, flush=True)
    if not args.year:
        summarize(args.industries).to_csv(RESULTS / "hedging.csv", index=False, float_format="%.4f")
