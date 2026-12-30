"""Network (or linear model) that multiplies the GARCH volatility by exp(f).

GARCH itself runs on its own variance and never sees the correction.
"""

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

WARMUP = 60  # longest lookback in make_inputs


def past_average(x, days):
    """Average of the last days, up to t-1."""
    return pd.DataFrame(x).rolling(days, min_periods=1).mean().shift(1).fillna(0).to_numpy()


def make_inputs(e, vol, n_train):
    """Seven inputs per industry, then the average of each over all industries."""
    # recent volatility relative to GARCH, capped at 5
    own = [np.minimum(np.sqrt(past_average(e**2, days)) / vol, 5) for days in (1, 5, 20, 60)]
    # GARCH volatility relative to its training average
    own.append(np.log(vol) - np.log(vol[:n_train]).mean(axis=0))
    # average shocks with their sign
    own += [past_average(e / vol, days) for days in (1, 5)]
    market = [np.repeat(feature.mean(axis=1, keepdims=True), e.shape[1], axis=1) for feature in own]

    X = np.stack(own + market, axis=-1)
    train = X[WARMUP:n_train]
    spread = np.maximum(train.std(axis=(0, 1)), 1e-6)
    X = (X - train.mean(axis=(0, 1))) / spread
    return torch.tensor(X.clip(-6, 6), dtype=torch.float32)


def surprise(correction, log_nu, z):
    """Student-t negative log likelihood, with z = surprise / GARCH volatility."""
    nu = 2.1 + log_nu.exp()
    fit = correction + (nu + 1) / 2 * torch.log1p((z / correction.exp()) ** 2 / (nu - 2))
    return (fit - torch.lgamma((nu + 1) / 2) + torch.lgamma(nu / 2) + 0.5 * torch.log(nu - 2)).mean()


def train_network(X, z, n_train, seed, steps, linear=False):
    torch.manual_seed(seed)
    if linear:
        net = nn.Sequential(nn.Linear(X.shape[-1], 1), nn.Flatten(-2))
    else:
        net = nn.Sequential(nn.Linear(X.shape[-1], 32), nn.SiLU(), nn.Linear(32, 1), nn.Flatten(-2))
    nn.init.zeros_(net[-2].weight)  # start at f = 0, i.e. plain GARCH
    nn.init.zeros_(net[-2].bias)
    log_nu = nn.Parameter(torch.tensor(1.5))
    optimizer = torch.optim.AdamW([*net.parameters(), log_nu], lr=3e-3, weight_decay=1e-2)

    # last 10% of the training days are for early stopping
    split = WARMUP + int(0.9 * (n_train - WARMUP))
    best, best_loss = None, float("inf")
    for step in range(steps + 1):
        if step % 50 == 0 or step == steps:
            with torch.no_grad():
                loss = surprise(net(X[split:n_train]), log_nu, z[split:n_train]).item()
            if loss < best_loss:
                best, best_loss = copy.deepcopy(net), loss
        if step == steps:
            break
        batch = torch.randint(WARMUP, split, (256,))
        loss = surprise(net(X[batch]), log_nu, z[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if best is None:
        raise RuntimeError("No finite validation loss")
    return best


def corrected_volatility(e, vol, n_train, networks=5, steps=1500, *, linear=False, market=True):
    """Corrected volatility, with f averaged over the seeds."""
    X = make_inputs(e, vol, n_train)
    if not market:
        # set to zero instead of dropping, to keep the same initial weights
        X[..., 7:] = 0
    z = torch.tensor(e / vol, dtype=torch.float32)
    trained = [train_network(X, z, n_train, seed, steps, linear) for seed in range(networks)]
    with torch.no_grad():
        corrections = [net(X).numpy() for net in trained]
    return vol * np.exp(np.mean(corrections, axis=0))
