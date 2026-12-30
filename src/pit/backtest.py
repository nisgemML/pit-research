"""A daily long-short backtest.

Timing, for a signal decided at the close of day d:
  day d      16:00, the signal is computed from what is public by then
  day d + 1  the trades happen at the close (delay = 1)
  day d + 2  the first return is earned

Each decision is held for `tranches` decisions, so the portfolio is the average of
the last few. The result then does not depend on which day of the month we trade.
"""
from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np

from pit.panel import Signal

YEAR = 252


@dataclass(frozen=True)
class Result:
    returns: np.ndarray         # daily, after costs, per $1 long and $1 short
    costs: np.ndarray
    turnover: np.ndarray        # dollars traded per day
    holdings: np.ndarray        # weights held after each close

    def summary(self) -> dict[str, float]:
        r = self.returns
        vol = float(r.std(ddof=1) * np.sqrt(YEAR)) if len(r) > 1 else np.nan
        mean = float(r.mean() * YEAR)
        wealth = np.cumsum(r)
        return {"annual_return": mean, "annual_vol": vol, "sharpe": mean / vol if vol > 0 else np.nan,
                "max_drawdown": float((np.maximum.accumulate(wealth) - wealth).max()),
                "annual_turnover": float(self.turnover.mean() * YEAR), "annual_cost": float(self.costs.mean() * YEAR)}


def quantile_weights(row: np.ndarray, fraction: float) -> np.ndarray:
    """Long the top fraction, short the bottom, equal weights, $1 a side."""
    w = np.zeros(len(row))
    ok = np.flatnonzero(np.isfinite(row))
    n = int(len(ok) * fraction)
    if n == 0:
        return w
    order = ok[np.argsort(row[ok], kind="stable")]
    w[order[-n:]], w[order[:n]] = 1.0 / n, -1.0 / n
    return w


@numba.njit(cache=True)
def _simulate(targets, target_of_day, ret, cost):
    days, n = ret.shape
    held = np.zeros((days, n))
    pnl, paid, traded = np.zeros(days), np.zeros(days), np.zeros(days)
    w = np.zeros(n)
    for d in range(days):
        for c in range(n):
            if w[c] != 0.0:
                r = ret[d, c]
                if np.isnan(r):             # no price: leave at the last one, hold cash instead
                    w[c] = 0.0
                else:
                    pnl[d] += w[c] * r
                    w[c] *= 1.0 + r
        if target_of_day[d] >= 0:
            for c in range(n):
                t = targets[target_of_day[d], c] if not np.isnan(ret[d, c]) else 0.0      # cannot trade without a price
                traded[d] += abs(t - w[c])
                w[c] = t
            paid[d] = traded[d] * cost
        held[d] = w
    return pnl - paid, paid, traded, held


def run(signal: Signal, rows: np.ndarray, returns: np.ndarray, tranches: int = 4, fraction: float = 0.2,
        cost_bps: float = 10.0, delay: int = 1) -> Result:
    """signal has one row per decision; `rows` says which day of `returns` each was made on."""
    if not isinstance(signal, Signal):
        raise TypeError("run() takes a Signal; call Panel.decide() first")
    if delay < 1:
        raise ValueError("delay must be at least 1: a signal using today's close cannot trade at it")
    if len(rows) != len(signal.values) or (np.diff(rows) <= 0).any():
        raise ValueError("rows must give one increasing day per signal row")
    weights = np.stack([quantile_weights(row, fraction) for row in signal.values])
    target_of_day = np.full(len(returns), -1)
    targets = np.zeros(weights.shape)
    for i, d in enumerate(rows):
        recent = weights[max(0, i - tranches + 1): i + 1]
        recent = recent[recent.any(1)]
        if len(recent) and d + delay < len(returns):
            targets[i], target_of_day[d + delay] = recent.mean(0), i
    return Result(*_simulate(targets, target_of_day, returns, cost_bps / 1e4))


def information_coefficient(signal: Signal, rows: np.ndarray, returns: np.ndarray, horizon: int = 20,
                            delay: int = 1) -> np.ndarray:
    """Rank correlation between the signal and the return after it, on windows that do not overlap."""
    out: list[float] = []
    growth = np.cumsum(np.log1p(np.nan_to_num(returns)), axis=0)
    free = -1
    for i, d in enumerate(rows):
        if d < free or d + delay + horizon >= len(returns):
            continue
        free = d + horizon
        s, f = signal.values[i], growth[d + delay + horizon] - growth[d + delay]
        ok = np.isfinite(s) & np.isfinite(returns[d + delay])
        if ok.sum() >= 20:
            a, b = (np.argsort(np.argsort(x[ok], kind="stable"), kind="stable").astype(float) for x in (s, f))
            if a.std() > 0 and b.std() > 0:
                out.append(float(np.corrcoef(a, b)[0, 1]))
    return np.array(out)


def bootstrap_mean(x: np.ndarray, block: int = 21, draws: int = 5000, level: float = 0.95, seed: int = 0):
    """Interval for a daily mean, annualised, resampling whole blocks to keep serial dependence.
    Returns (annual mean, low, high)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    blocks = -(-n // block)
    total = np.concatenate([[0.0], np.cumsum(np.concatenate([x, x[:block]]))])
    sums = total[block:block + n] - total[:n]                       # every circular block
    means = sums[rng.integers(0, n, (draws, blocks))].sum(1) / (blocks * block) * YEAR
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(x.mean() * YEAR), float(lo), float(hi)
