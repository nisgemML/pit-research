"""Lay events out as a panel: on each day, the latest value usable by then."""
from __future__ import annotations

import numba
import numpy as np
import polars as pl

from pit.derive import NEVER
from pit.panel import Panel

DAY_US = 86_400_000_000


@numba.njit(cache=True, parallel=True)
def _fill(start, use_at, expire, value, known, decisions, out, out_known):
    for c in numba.prange(len(start) - 1):
        i, end = start[c], start[c + 1]
        for d in range(len(decisions)):
            while i < end and use_at[i] <= decisions[d]:
                i += 1
            if i > start[c] and decisions[d] <= expire[i - 1]:
                out[d, c], out_known[d, c] = value[i - 1], known[i - 1]


def panel(events: pl.DataFrame, concept: str, ciks: np.ndarray, decisions: np.ndarray,
          column: str = "value", max_age_days: int = 500) -> Panel:
    """decisions: sorted int64 microseconds. A value whose period ended more than
    max_age_days ago is treated as missing: the company has stopped reporting."""
    index = pl.DataFrame({"cik": ciks, "c": np.arange(len(ciks))}, schema={"cik": pl.Int64, "c": pl.Int64})
    e = events.filter(pl.col("concept") == concept).join(index, on="cik").sort(["c", "use_at"], maintain_order=True)
    start = np.searchsorted(e["c"].to_numpy(), np.arange(len(ciks) + 1))
    expire = e["period_end"].cast(pl.Datetime("us")).to_physical().to_numpy().astype(np.int64) + max_age_days * DAY_US
    out = np.full((len(decisions), len(ciks)), np.nan)
    out_known = np.full(out.shape, NEVER)
    _fill(start, e["use_at"].to_physical().to_numpy().astype(np.int64), expire, e[column].to_numpy().astype(np.float64),
          e[f"{column}_known"].to_numpy().astype(np.int64), np.asarray(decisions, np.int64), out, out_known)
    return Panel(out, out_known)
