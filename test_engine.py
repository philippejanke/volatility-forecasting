import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import t

from backtest import ALPHA, fz0, portfolio_forecast, portfolios, qlike, volatilities
from compare import effects
from correction import corrected_volatility
from garch import DCC, expected_return, fit_dcc, garch_volatility


def test_portfolio_weights():
    long, signed, neutral = portfolios(5).values()
    np.testing.assert_array_equal(long, abs(signed))
    np.testing.assert_allclose(neutral.sum(axis=1), 0, atol=1e-14)
    for weights in (long, signed, neutral):
        np.testing.assert_allclose(abs(weights).sum(axis=1), 1)


def test_no_look_ahead():
    """Forecasts may depend on yesterday's return but not on later ones."""
    n, day = 700, 710
    r = np.random.default_rng(0).standard_t(6, (720, 3))
    weights = portfolios(3)["long_short"][:5]

    def forecasts(x):
        mean = expected_return(x, n)
        return {name: np.array(portfolio_forecast(fit_dcc(x, mean, vol, n), weights, day))[:, 0]
                for name, vol in volatilities(x - mean, n, steps=50)}

    original = forecasts(r)
    r[day:] *= -10
    future = forecasts(r)
    r[day - 1] = [100, -100, 100]
    yesterday = forecasts(r)
    for name in original:
        np.testing.assert_array_equal(original[name], future[name])
        assert not np.array_equal(original[name], yesterday[name])


def test_correction():
    rng = np.random.default_rng(4)
    e = rng.normal(size=(400, 3))
    vol = rng.uniform(.8, 1.2, e.shape)
    changed = e.copy()
    changed[-2, 0] += 10
    for linear in (False, True):
        untrained = corrected_volatility(e, vol, 350, networks=1, steps=0, linear=linear)
        np.testing.assert_array_equal(untrained, vol)
        # without market data, one industry shouldn't affect the others
        before, after = [corrected_volatility(x, vol, 350, networks=1, steps=100, linear=linear, market=False)
                         for x in (e, changed)]
        np.testing.assert_array_equal(before[-1, 1:], after[-1, 1:])


def test_portfolio_formula():
    """Compare VaR and ES with numerical integration."""
    model = DCC(np.array([[.2, -.1]]), np.array([[1., 2.]]), np.array([[[1., .5], [.5, 1.]]]), 7)
    mean, variance, var, es = portfolio_forecast(model, np.array([[.5, -.5]]), 0)
    np.testing.assert_allclose([mean[0, 0], variance[0, 0]], [.15, .75])
    dist = t(df=7, loc=.15, scale=np.sqrt(.75 * 5 / 7))
    np.testing.assert_allclose(dist.cdf(var[0, 0]), ALPHA)
    np.testing.assert_allclose(es[0, 0], dist.expect(ub=var[0, 0], conditional=True))


def test_scores_prefer_the_truth():
    y = t.ppf((np.arange(10000) + .5) / 10000, 7, scale=np.sqrt(5 / 7))
    var = t.ppf(ALPHA, 7, scale=np.sqrt(5 / 7))
    es = y[y <= var].mean()
    for score in (lambda k: qlike(y, k**2), lambda k: fz0(y, k * var, k * es)):
        low, truth, high = [score(k).mean() for k in (.8, 1, 1.2)]
        assert truth < min(low, high)


def test_effects():
    loss = pd.DataFrame({"linear_own": [10], "linear_market": [8], "network_own": [9], "network_market": [5]})
    assert [x.iloc[0] for x in effects(loss).values()] == [2, 4, 1, 3, 2, 1]


def test_short_window_continues_from_its_last_fitted_day():
    e = np.random.default_rng(7).standard_t(7, (800, 1))
    e[:200] *= 10  # volatile days right before the window
    vol = garch_volatility(e, 700, window=500)
    fit = arch_model(e[200:700, 0], mean="Zero", p=1, o=1, q=1, dist="t", rescale=False).fit(disp="off")
    np.testing.assert_allclose(vol[200:700, 0], fit.conditional_volatility)
    np.testing.assert_allclose(vol[700, 0]**2, fit.forecast(horizon=1).variance.iloc[-1, 0])
