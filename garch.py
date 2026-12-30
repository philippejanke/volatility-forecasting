"""AR(1) mean, GJR-GARCH volatilities, DCC correlations and a joint Student-t.

The first n_train days are used for fitting. The forecast for day t uses returns up to t-1.
"""

from dataclasses import dataclass

import numpy as np
from arch import arch_model
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln

MEAN_WINDOW = 10 * 252


@dataclass
class DCC:
    mean: np.ndarray  # (days, assets)
    vol: np.ndarray  # (days, assets)
    corr: np.ndarray  # (days, assets, assets)
    nu: float  # degrees of freedom of the Student-t


def expected_return(r, n_train):
    """AR(1) fitted on the last ten years, the same for all models."""
    mean = np.zeros_like(r)
    for i in range(r.shape[1]):
        recent = r[max(0, n_train - MEAN_WINDOW):n_train, i]
        slope, const = np.polyfit(recent[:-1], recent[1:], 1)
        mean[1:, i] = const + slope * r[:-1, i]
    return mean


def garch_volatility(e, n_train, *, window=None, base=None):
    """GJR-GARCH for each industry, fitted on all past days or the last `window` days."""
    if window is not None and window <= 0:
        raise ValueError("The estimation window must be positive")
    start = max(0, n_train - window) if window else 0
    var = np.empty_like(e)
    if start:
        # DCC also needs volatilities before the window, take them from base
        if base is None:
            base = garch_volatility(e, n_train)
        var[:start] = base[:start]**2
    for i in range(e.shape[1]):
        model = arch_model(e[start:n_train, i], mean="Zero", p=1, o=1,
                           q=1, dist="t", rescale=False)
        fit = model.fit(disp="off")
        if fit.convergence_flag:
            raise RuntimeError(f"GARCH fit failed for column {i}")
        omega, alpha = fit.params["omega"], fit.params["alpha[1]"]
        gamma, beta = fit.params["gamma[1]"], fit.params["beta[1]"]
        if window:
            # continue from the fitted variances
            var[start:n_train, i] = fit.conditional_volatility**2
        else:
            var[0, i] = e[:n_train, i].var()
        for t in range(n_train if window else 1, len(e)):
            # gamma: extra reaction to negative surprises
            reaction = (alpha + gamma * (e[t - 1, i] < 0)) * e[t - 1, i] ** 2
            var[t, i] = omega + reaction + beta * var[t - 1, i]
    return np.sqrt(var)


def dcc_correlation(z, average_corr, a, b):
    Q = np.empty((len(z), *average_corr.shape))
    Q[0] = average_corr
    for t in range(1, len(z)):
        Q[t] = (1 - a - b) * average_corr + a * np.outer(z[t - 1], z[t - 1]) + b * Q[t - 1]
    # rescale, since the diagonal of Q isn't exactly 1
    scale = np.sqrt(np.diagonal(Q, axis1=1, axis2=2))
    return Q / (scale[:, :, None] * scale[:, None, :])


def log_det_and_distance(z, corr):
    """log|R| and z' R^-1 z for each day."""
    solved = np.linalg.solve(corr, z[:, :, None])[:, :, 0]
    return np.linalg.slogdet(corr)[1], (z * solved).sum(axis=1)


def fit_dcc(r, mean, vol, n_train):
    """Fit DCC and the joint Student-t for given volatilities."""
    z = (r - mean) / vol

    train = z[:n_train]
    average_corr = np.corrcoef(train.T)
    d = r.shape[1]

    # Gaussian likelihood for a and b
    def correlation_loss(params):
        a, b = params
        if a < 0 or b < 0 or a + b > 0.9999:
            return np.inf
        log_det, dist = log_det_and_distance(train, dcc_correlation(train, average_corr, a, b))
        return (log_det + dist).mean()

    fit = minimize(correlation_loss, [0.02, 0.93], method="Nelder-Mead",
                    options={"xatol": 1e-4, "fatol": 1e-6})
    if not fit.success:
        raise RuntimeError(f"DCC fit failed: {fit.message}")
    a, b = fit.x
    corr = dcc_correlation(z, average_corr, a, b)

    # then fit nu, where log|R| is a constant
    _, dist = log_det_and_distance(train, corr[:n_train])

    def tail_loss(nu):
        return -(gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * np.log(nu - 2)
                 - (nu + d) / 2 * np.log1p(dist / (nu - 2)).mean())

    tail = minimize_scalar(tail_loss, bounds=(2.1, 100), method="bounded")
    if not tail.success:
        raise RuntimeError(f"Tail fit failed: {tail.message}")
    return DCC(mean, vol, corr, tail.x)
