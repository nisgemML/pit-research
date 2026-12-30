"""Price data as panels, on a shared calendar and company list."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from pit.panel import Panel

CLOSE_US = 16 * 3_600_000_000      # 16:00, when we decide


@dataclass(frozen=True)
class Market:
    dates: np.ndarray           # datetime64[D]
    ciks: np.ndarray
    decisions: np.ndarray       # int64 microseconds: each date at 16:00
    close: Panel                # as traded
    ret: Panel
    dollar_volume: Panel
    splits: Panel               # product of all splits up to and including the day

    def until(self, day: int) -> Market:
        """This market as it stood at the close of `day`."""
        keep = np.arange(day + 1)
        return Market(self.dates[keep], self.ciks, self.decisions[keep], self.close.rows(keep), self.ret.rows(keep),
                      self.dollar_volume.rows(keep), self.splits.rows(keep))


def load(prices: pl.DataFrame, links: pl.DataFrame, start: str, end: str, min_price: float = 0.0) -> Market:
    """Companies that never trade above min_price can never be chosen, so they are left out to save memory."""
    p = (prices.join(links, on="ticker").filter(pl.col("date").is_between(pl.lit(start).str.to_date(),
                                                                          pl.lit(end).str.to_date()))
         .filter((pl.col("close") > min_price).any().over("ticker")))
    # A real trading day has many companies on it. This drops stray holiday rows.
    size = p.group_by("date").len()
    p = p.join(size.filter(pl.col("len") >= 0.2 * pl.col("len").median()).select("date"), on="date").drop("ticker")
    dates, ciks = np.sort(p["date"].unique().to_numpy()), np.sort(p["cik"].unique().to_numpy())
    if len(dates) == 0:
        raise ValueError("no prices match the companies and dates asked for")
    row, col = np.searchsorted(dates, p["date"].to_numpy()), np.searchsorted(ciks, p["cik"].to_numpy())
    decisions = dates.astype("datetime64[us]").astype(np.int64) + CLOSE_US
    known = np.broadcast_to(decisions[:, None], (len(dates), len(ciks)))

    def panel(column: str, default: float = np.nan) -> np.ndarray:
        out = np.full((len(dates), len(ciks)), default)
        out[row, col] = p[column].to_numpy()
        return out
    split = np.where(np.isnan(s := panel("split", 1.0)), 1.0, s)
    return Market(dates, ciks, decisions, Panel(panel("close"), known), Panel(panel("ret"), known),
                  Panel(panel("dollar_volume"), known), Panel(np.cumprod(split, axis=0), known))
