"""A small fundamental factor risk model.

Each day, stock returns are regressed on exposures known the day before:
    r = X f + e
The covariance of stocks is then X F X' + D: a few factors plus independent stock
risk. Its inverse needs only a small factor-sized system (Woodbury identity).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from pit.panel import Signal


@dataclass(frozen=True)
class FactorModel:
    names: list[str]
    exposures: np.ndarray       # [decisions, stocks, factors]
    row_of_day: np.ndarray      # which decision's exposures each day's return is explained by; -1 for none
    factor_returns: np.ndarray  # [days, factors]
    residuals: np.ndarray       # [days, stocks]

    def covariance(self, day: int, half_life: int = 63,
                   min_days: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(X, F, D) for returns after `day`, using returns up to and including `day`."""
        f, e = self.factor_returns[: day + 1], self.residuals[: day + 1]
        used = np.isfinite(f).all(1)
        if used.sum() < min_days:
            raise ValueError(f"only {int(used.sum())} days of factor returns; need {min_days}")
        w = 0.5 ** (np.arange(day, -1, -1) / half_life) * used
        w /= w.sum()
        g = np.nan_to_num(f)
        F = (g * w[:, None]).T @ g
        ok = np.isfinite(e)
        weight = (w[:, None] * ok).sum(0)
        with np.errstate(all="ignore"):
            D = (w[:, None] * np.nan_to_num(e) ** 2).sum(0) / weight
        D = np.where(weight > 0.2, D, np.nan)
        typical = np.nanmedian(D)
        D = np.where(np.isfinite(D), 0.9 * D + 0.1 * typical, typical)      # a little shrinkage
        following = self.row_of_day[min(day + 1, len(self.row_of_day) - 1)]
        return self.exposures[following], F, D


def fit(exposures: Mapping[str, Signal], rows: np.ndarray, returns: np.ndarray, min_stocks: int = 30) -> FactorModel:
    """The first factor is the market: an exposure of 1 for every stock.
    Only stocks with an exposure to something take part, so the ones we never trade do not set the market.
    Exposures decided on day rows[i] explain returns from the next day until the next decision."""
    names = ["market", *exposures]
    days, n = returns.shape
    X = np.zeros((len(rows), n, len(names)))
    member = np.zeros((len(rows), n), bool)
    for s in exposures.values():
        member |= np.isfinite(s.values)
    X[..., 0] = member
    for j, s in enumerate(exposures.values(), 1):
        X[:, :, j] = np.nan_to_num(s.values)
    row_of_day = np.searchsorted(rows, np.arange(days), side="left") - 1        # strictly before the day
    f, e = np.full((days, len(names)), np.nan), np.full((days, n), np.nan)
    for d in range(1, days):
        if row_of_day[d] < 0:
            continue
        ok = np.isfinite(returns[d]) & member[row_of_day[d]]
        if ok.sum() < max(min_stocks, 3 * len(names)):
            continue
        x = X[row_of_day[d]][ok]
        f[d], *_ = np.linalg.lstsq(x, returns[d, ok], rcond=None)
        e[d, ok] = returns[d, ok] - x @ f[d]
    return FactorModel(names, X, row_of_day, f, e)


def solve(X: np.ndarray, F: np.ndarray, D: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(X F X' + diag(D))^-1 b without forming the big matrix. Works when F is singular."""
    XtDi = X.T / D
    small = np.eye(len(F)) + F @ (XtDi @ X)
    return b / D[:, None] - XtDi.T @ np.linalg.solve(small, F @ (XtDi @ b))


def min_risk(alpha: np.ndarray, X: np.ndarray, F: np.ndarray, D: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    """Weights with the least risk per unit of alpha and zero exposure to the `neutral` columns.
    Scaled to $1 long plus $1 short."""
    A = neutral if neutral.ndim == 2 else neutral[:, None]
    si = solve(X, F, D, np.column_stack([alpha, A]))
    w = si[:, 0] - si[:, 1:] @ np.linalg.lstsq(A.T @ si[:, 1:], A.T @ si[:, 0], rcond=None)[0]
    gross = np.abs(w).sum()
    return w * 2.0 / gross if gross > 0 else w


def attribute(model: FactorModel, holdings: np.ndarray, returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split each day's gross return into factor parts and a stock-specific rest. They sum exactly."""
    w = np.vstack([np.zeros(holdings.shape[1]), holdings[:-1]])
    w = np.where(np.isfinite(returns), w, 0.0)
    fitted = np.isfinite(model.factor_returns).all(1)
    exposure = np.stack([w[d] @ model.exposures[model.row_of_day[d]] for d in range(len(w))])
    parts = np.where(fitted[:, None], exposure * np.nan_to_num(model.factor_returns), 0.0)
    return parts, (w * np.nan_to_num(returns)).sum(1) - parts.sum(1)
