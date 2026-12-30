"""Panels that remember when their numbers became public.

A Panel is a dates x companies table with a second table beside it: for every
cell, the latest moment at which any number behind it became known. Every
operation combines both. Nothing asks the user to be careful: if a formula uses a
number from the future, the result carries a time after the decision, and
`Panel.decide` refuses it. Missing cells carry a time too: that a cell was dropped
because of a future number is itself information from the future.

Times are microseconds since 1970, in Eastern time without a zone.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numba
import numpy as np

from pit.derive import NEVER


class LeakError(ValueError):
    """A value was used before it was public."""


@numba.njit(cache=True, parallel=True)
def _row_rank(x):
    """Average ranks within each row, scaled to [-0.5, 0.5]. NaN stays NaN."""
    out = np.full(x.shape, np.nan)
    for d in numba.prange(x.shape[0]):
        ok = np.flatnonzero(~np.isnan(x[d]))
        n = len(ok)
        if n < 2:
            continue
        v = x[d][ok]
        order = np.argsort(v)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):                   # equal values share their average rank
                out[d, ok[order[k]]] = 0.5 * (i + j) / (n - 1) - 0.5
            i = j + 1
    return out


@numba.njit(cache=True, parallel=True)
def _roll(x, known, days, need, std):
    """Mean or standard deviation over a window, and the latest known time inside it."""
    rows, n = x.shape
    out, out_known = np.full((rows, n), np.nan), np.empty((rows, n), np.int64)
    blocks = max(1, n // 64)
    for b in numba.prange(blocks):                      # a block of columns at a time, to stay in cache
        lo, hi = b * n // blocks, (b + 1) * n // blocks
        # Sums are taken relative to the column's first value: running sums then keep their
        # precision. (The column's average would do better, but it comes from the future.)
        base = np.full(hi - lo, np.nan)
        count, s1, s2 = np.zeros(hi - lo), np.zeros(hi - lo), np.zeros(hi - lo)
        latest, at = np.full(hi - lo, NEVER), np.full(hi - lo, -1)
        for d in range(rows):
            for c in range(lo, hi):
                i, v = c - lo, x[d, c]
                if not np.isnan(v):
                    if np.isnan(base[i]):
                        base[i] = v
                    v -= base[i]
                    count[i] += 1
                    s1[i] += v
                    s2[i] += v * v
                if d >= days and not np.isnan(x[d - days, c]):
                    v = x[d - days, c] - base[i]
                    count[i] -= 1
                    s1[i] -= v
                    s2[i] -= v * v
                if known[d, c] >= latest[i]:
                    latest[i], at[i] = known[d, c], d
                elif at[i] <= d - days:                 # the latest one just left the window: look again
                    latest[i] = NEVER
                    for e in range(d - days + 1, d + 1):
                        if known[e, c] >= latest[i]:
                            latest[i], at[i] = known[e, c], e
                out_known[d, c] = latest[i]
                if count[i] >= need:
                    mean = s1[i] / count[i]
                    if std:
                        out[d, c] = np.sqrt(max(s2[i] - count[i] * mean * mean, 0.0) / (count[i] - 1))
                    else:
                        out[d, c] = mean + base[i]
    return out, out_known


@dataclass(frozen=True, eq=False)
class Panel:
    values: np.ndarray      # float64 [dates, companies]
    known: np.ndarray       # int64, same shape

    def __post_init__(self) -> None:
        if self.values.shape != self.known.shape or self.values.ndim != 2:
            raise ValueError(f"shapes differ: {self.values.shape} and {self.known.shape}")
        values = np.asarray(self.values, np.float64).copy()
        values[~np.isfinite(values)] = np.nan
        known = self.known.copy() if self.known.flags.writeable else self.known
        values.flags.writeable = known.flags.writeable = False      # no edits behind our back
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "known", known)

    # -- cell by cell -------------------------------------------------------
    def _with(self, other: Panel | float, f: Callable) -> Panel:
        with np.errstate(all="ignore"):
            if isinstance(other, Panel):
                return Panel(f(self.values, other.values), np.maximum(self.known, other.known))
            return Panel(f(self.values, float(other)), self.known)

    def __add__(self, o): return self._with(o, np.add)
    def __radd__(self, o): return self + o
    def __sub__(self, o): return self._with(o, np.subtract)
    def __rsub__(self, o): return (-self) + o
    def __mul__(self, o): return self._with(o, np.multiply)
    def __rmul__(self, o): return self * o
    def __truediv__(self, o): return self._with(o, np.divide)
    def __neg__(self): return self * -1.0

    def log(self) -> Panel:
        with np.errstate(all="ignore"):
            return Panel(np.log(self.values), self.known)

    def abs(self) -> Panel:
        return Panel(np.abs(self.values), self.known)

    def where(self, keep: Panel) -> Panel:
        """Keep cells where `keep` is above zero. The choice itself is information."""
        return Panel(np.where(keep.values > 0, self.values, np.nan), np.maximum(self.known, keep.known))

    def fill(self, value: float) -> Panel:
        """Replace missing cells by a constant. They keep the time at which they went missing."""
        return Panel(np.where(np.isnan(self.values), value, self.values), self.known)

    def rows(self, days: np.ndarray) -> Panel:
        """Only these dates."""
        return Panel(self.values[days], self.known[days])

    # -- through time -------------------------------------------------------
    def lag(self, days: int) -> Panel:
        """The value `days` rows ago. A negative lag is allowed, and will be caught."""
        values, known = np.full(self.values.shape, np.nan), np.full(self.known.shape, NEVER)
        if days >= 0:
            values[days:], known[days:] = self.values[: len(values) - days], self.known[: len(values) - days]
        else:
            values[:days], known[:days] = self.values[-days:], self.known[-days:]
        return Panel(values, known)

    def rolling_mean(self, days: int, min_count: int | None = None) -> Panel:
        return self._rolling(days, min_count, std=False)

    def rolling_std(self, days: int, min_count: int | None = None) -> Panel:
        return self._rolling(days, min_count, std=True)

    def _rolling(self, days: int, min_count: int | None, std: bool) -> Panel:
        if days < 1:
            raise ValueError("window must be at least one day")
        need = max(days if min_count is None else min_count, 2 if std else 1)
        return Panel(*_roll(self.values, self.known, days, need, std))

    # -- across companies ---------------------------------------------------
    def rank(self) -> Panel:
        """Rank within each day, from -0.5 to 0.5. Every company's rank uses all the others."""
        return Panel(_row_rank(self.values), self._row_known())

    def demean(self, groups: np.ndarray | None = None) -> Panel:
        """Subtract the day's average, overall or within each group (a label per company)."""
        out = np.full(self.values.shape, np.nan)
        labels = np.zeros(self.values.shape[1], int) if groups is None else np.asarray(groups)
        ok = ~np.isnan(self.values)
        x = np.where(ok, self.values, 0.0)
        for g in np.unique(labels):
            c = labels == g
            n = ok[:, c].sum(1, keepdims=True)
            out[:, c] = np.where(n > 0, self.values[:, c] - x[:, c].sum(1, keepdims=True) / np.maximum(n, 1), np.nan)
        return Panel(out, self._row_known())

    def _row_known(self) -> np.ndarray:
        if self.known.shape[1] == 0:
            return self.known
        return np.broadcast_to(self.known.max(1, keepdims=True), self.known.shape)

    # -- anything else ------------------------------------------------------
    def apply(self, f: Callable[[np.ndarray], np.ndarray], reads: str) -> Panel:
        """Use your own function of the whole table.

        We cannot see inside `f`, so you say what each output cell reads:
        "cell", "row" (the same day), "past" (this and earlier days), or "all".
        `pit.audit.scramble` checks whether that was true.
        """
        known = {
            "cell": lambda: self.known,
            "row": self._row_known,
            "past": lambda: np.maximum.accumulate(self._row_known(), axis=0),
            "all": lambda: np.full(self.known.shape, self.known.max(initial=NEVER)),
        }
        if reads not in known:
            raise ValueError(f"reads must be one of {sorted(known)}")
        return Panel(f(self.values.copy()), known[reads]())

    # -- the gate -----------------------------------------------------------
    def leaks(self, decisions: np.ndarray) -> np.ndarray:
        """True where a cell depends on something published after that day's decision."""
        return self.known > np.asarray(decisions, np.int64)[:, None]

    def decide(self, decisions: np.ndarray) -> Signal:
        """Turn the panel into a tradable signal, or refuse."""
        bad = self.leaks(decisions)
        if bad.any():
            d, c = np.argwhere(bad)[0]
            late = (int(self.known[d, c]) - int(decisions[d])) / 86_400e6
            raise LeakError(f"{int(bad.sum())} of {bad.size} cells use information from the future; "
                            f"first at row {d}, column {c}: public {late:.1f} days after the decision")
        return Signal(self.values, np.asarray(decisions, np.int64), _token=_TOKEN)


_TOKEN = object()


@dataclass(frozen=True, eq=False)
class Signal:
    """Values that passed the gate. Only Panel.decide makes one, and only a Signal can be backtested."""
    values: np.ndarray
    decisions: np.ndarray
    _token: object = None

    def __post_init__(self) -> None:
        if self._token is not _TOKEN:
            raise TypeError("a Signal comes from Panel.decide(), which checks it for leaks")


def unchecked(panel: Panel, decisions: np.ndarray) -> Signal:
    """Skip the gate. Only the study uses this, to measure what a leak is worth."""
    return Signal(panel.values, np.asarray(decisions, np.int64), _token=_TOKEN)
