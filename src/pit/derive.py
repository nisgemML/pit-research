"""From reported numbers to usable ones: trailing-twelve-month values, as known.

Companies report Q1, Q2 and Q3 (often year to date) and the full year, but rarely
Q4. A trailing-twelve-month (TTM) value therefore mixes several filings, and any of
them can be restated later. `events` walks each company's filings in the order they
became usable and records every change in what the TTM value *was believed to be*.

Two times are carried through:
  use_at    when the calculation is allowed to use a number
  known_at  when that number really became public
For honest data they are equal. The study sets `use_at` earlier on purpose, and
`known_at` then exposes the leak.
"""
from __future__ import annotations

import numba
import numpy as np
import polars as pl

from pit.concepts import CONCEPTS

NEVER = np.iinfo(np.int64).min      # known_at of a missing value


@numba.njit(cache=True)
def _ttm(v: np.ndarray, k: np.ndarray, m: int, stock: bool) -> tuple[float, int]:
    """Value at month m and the latest known_at among the numbers it needed."""
    if m < 0:
        return np.nan, NEVER
    if stock:
        return v[m, 0], k[m, 0]
    if not np.isnan(v[m, 4]):                                   # full year reported
        return v[m, 4], k[m, 4]
    for q in (3, 2, 1):                                         # last year + this YTD - last YTD
        year_end = m - 3 * q
        if year_end >= 0 and m - 12 >= 0:
            total = v[year_end, 4] + v[m, q] - v[m - 12, q]
            if not np.isnan(total):
                return total, max(k[year_end, 4], k[m, q], k[m - 12, q])
    if m - 9 >= 0:                                              # four single quarters
        total = v[m, 1] + v[m - 3, 1] + v[m - 6, 1] + v[m - 9, 1]
        if not np.isnan(total):
            return total, max(k[m, 1], k[m - 3, 1], k[m - 6, 1], k[m - 9, 1])
    return np.nan, NEVER


@numba.njit(cache=True)
def _walk(group, month, qtrs, value, use_at, known_at, stock, out_group, out_use, out_month, out_v, out_k):
    n, w, i = len(group), 0, 0
    while i < n:
        j = i
        lo = hi = month[i]
        while j < n and group[j] == group[i]:
            lo, hi = min(lo, month[j]), max(hi, month[j])
            j += 1
        span = hi - lo + 1
        v = np.full((span, 5), np.nan)
        k = np.full((span, 5), NEVER)
        last = (-1, np.nan, np.nan)
        a = i
        while a < j:
            b = a
            while b < j and use_at[b] == use_at[a]:             # everything usable at one moment
                v[month[b] - lo, qtrs[b]] = value[b]
                k[month[b] - lo, qtrs[b]] = known_at[b]
                b += 1
            for m in range(span - 1, -1, -1):
                now, now_k = _ttm(v, k, m, stock[i])
                if not np.isnan(now):
                    prior, prior_k = _ttm(v, k, m - 12, stock[i])
                    state = (m, now, prior)
                    same_prior = prior == last[2] or (np.isnan(prior) and np.isnan(last[2]))
                    if m != last[0] or now != last[1] or not same_prior:
                        out_group[w], out_use[w], out_month[w] = i, use_at[a], m + lo
                        out_v[w, 0], out_v[w, 1] = now, prior
                        out_k[w, 0], out_k[w, 1] = now_k, prior_k
                        w += 1
                        last = state
                    break
            a = b
        i = j
    return w


def events(facts: pl.DataFrame) -> pl.DataFrame:
    """Every change in the latest known value of each concept.

    Columns: cik, concept, use_at, period_end, value, prior (same period a year
    earlier, as believed at that moment), value_known, prior_known.
    """
    if "use_at" not in facts.columns:
        facts = facts.with_columns(pl.col("known_at").alias("use_at"))
    f = facts.sort(["cik", "concept", "use_at", "known_at", "adsh"])
    if f.height == 0:
        raise ValueError("no facts")
    group = f.select(pl.struct("cik", "concept").rle_id()).to_series().to_numpy().astype(np.int64)
    month = f.select(pl.col("period_end").dt.year() * 12 + pl.col("period_end").dt.month() - 1).to_series()
    n = f.height
    out_group, out_use, out_month = (np.empty(n, np.int64) for _ in range(3))
    out_v, out_k = np.empty((n, 2)), np.empty((n, 2), np.int64)
    stock = f["concept"].is_in([c for c, (kind, _, _) in CONCEPTS.items() if kind == "stock"])
    w = _walk(group, month.to_numpy().astype(np.int64), f["qtrs"].to_numpy().astype(np.int64),
              f["value"].to_numpy().astype(np.float64), f["use_at"].to_physical().to_numpy().astype(np.int64),
              f["known_at"].to_physical().to_numpy().astype(np.int64), stock.to_numpy(),
              out_group, out_use, out_month, out_v, out_k)
    base = f.select("cik", "concept")[out_group[:w]]
    return base.with_columns(
        pl.Series("use_at", out_use[:w]).cast(pl.Datetime("us")),
        pl.Series("period_end", out_month[:w]).alias("_m"),
        pl.Series("value", out_v[:w, 0]), pl.Series("prior", out_v[:w, 1], nan_to_null=False),
        pl.Series("value_known", out_k[:w, 0]), pl.Series("prior_known", out_k[:w, 1]),
    ).with_columns(
        pl.date(pl.col("_m") // 12, pl.col("_m") % 12 + 1, 1).dt.month_end().alias("period_end")
    ).drop("_m")
