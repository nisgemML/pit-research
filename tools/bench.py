"""Speed of the main steps against plain pandas, on data the size of the real study.

    python tools/bench.py

Every fast result is compared with the pandas one before its time is reported.
"""
from __future__ import annotations

import os
import platform
import time
from datetime import datetime, timedelta

import numba
import numpy as np
import pandas as pd
import polars as pl

from pit import Panel, asof, backtest, derive

COMPANIES, DAYS = 3000, 2500


def best(f, repeat=3):
    times = []
    for _ in range(repeat):
        began = time.perf_counter()
        result = f()
        times.append(time.perf_counter() - began)
    return min(times), result


def row(name, slow, fast):
    print(f"| {name} | {slow:.2f} s | {fast * 1000:.0f} ms | {slow / fast:.0f}x |", flush=True)


def facts(rng, companies=COMPANIES, quarters=44):
    """One number per company and quarter, filed 25 to 60 days later; 5% are restated."""
    c, q = (x.ravel() for x in np.meshgrid(np.arange(companies), np.arange(quarters), indexing="ij"))
    end = np.array([datetime(2010 + (3 * k + 3) // 12, (3 * k + 3) % 12 + 1, 1) - timedelta(days=1)
                    for k in range(quarters)], "datetime64[us]")[q]
    known = end + (rng.integers(25, 60, len(c)) * 86_400_000_000).astype("timedelta64[us]")
    f = pl.DataFrame({"cik": c, "concept": "net_income", "period_end": end, "qtrs": 1,
                      "value": rng.normal(10, 5, len(c)), "known_at": known,
                      "adsh": [f"{i:08d}" for i in range(len(c))]})
    again = f.sample(fraction=0.05, seed=1).with_columns(
        pl.col("value") * 1.1, pl.col("known_at") + pl.duration(days=40), ("z" + pl.col("adsh")).alias("adsh"))
    return pl.concat([f, again]).with_columns(pl.col("period_end").cast(pl.Date), pl.col("qtrs").cast(pl.Int8))


def pandas_ttm(f, decisions, ciks):
    """What most people would write: for each company replay the filings, then merge_asof onto the days."""
    pieces = []
    for cik, g in f.sort_values(["known_at", "adsh"]).groupby("cik"):
        table, out = {}, []
        for end, value, known in zip(g["period_end"], g["value"], g["known_at"], strict=True):
            table[end] = value
            last = sorted(table)[-4:]
            for k in range(len(table) - 3):                         # newest period with four quarters in a row
                last = sorted(table)[len(table) - 4 - k: len(table) - k]
                if (last[-1].year * 12 + last[-1].month) - (last[0].year * 12 + last[0].month) == 9:
                    out.append((known, sum(table[x] for x in last)))
                    break
        pieces.append(pd.DataFrame(out, columns=["known_at", "ttm"]).assign(cik=cik))
    events = pd.concat(pieces).sort_values("known_at", kind="stable")
    events["known_at"] = events["known_at"].astype("datetime64[us]")
    grid = pd.DataFrame({"when": np.repeat(decisions, len(ciks)), "cik": np.tile(ciks, len(decisions))})
    merged = pd.merge_asof(grid, events, left_on="when", right_on="known_at", by="cik")
    return merged["ttm"].to_numpy().reshape(len(decisions), len(ciks))


def main():
    rng = np.random.default_rng(0)
    print(f"{COMPANIES:,} companies x {DAYS:,} days. {platform.processor() or platform.machine()}, "
          f"{os.cpu_count()} CPUs, Python {platform.python_version()}, pandas {pd.__version__}, "
          f"polars {pl.__version__}, numba {numba.__version__}\n")
    print("The panel steps also carry the known-time of every cell, which the pandas versions do not.\n")
    print("| step | pandas | this project | ratio |\n| --- | ---: | ---: | ---: |")

    f = facts(rng)
    ciks = np.arange(COMPANIES)
    when = np.datetime64("2011-01-03T16:00", "us") + np.arange(DAYS) * np.timedelta64(1, "D")

    def engine():
        return asof.panel(derive.events(f), "net_income", ciks, when.astype(np.int64), max_age_days=10**5)
    engine()        # compile first
    fast, ours = best(engine)
    slow, theirs = best(lambda: pandas_ttm(f.to_pandas(), when, ciks), 1)
    np.testing.assert_allclose(ours.values, theirs, rtol=1e-9)
    row("twelve-month values as known on each day", slow, fast)

    values = rng.normal(size=(DAYS, COMPANIES))
    values[rng.random(values.shape) < 0.05] = np.nan
    known = np.broadcast_to(when.astype(np.int64)[:, None], values.shape)
    p, df = Panel(values, known), pd.DataFrame(values)
    p.rolling_mean(60, 40), p.rank()        # compile first
    fast, ours = best(lambda: p.rolling_mean(60, 40))
    slow, theirs = best(lambda: df.rolling(60, min_periods=40).mean())
    np.testing.assert_allclose(ours.values, theirs, atol=1e-10)
    row("60-day rolling mean", slow, fast)
    fast, ours = best(p.rank)
    slow, theirs = best(lambda: df.rank(axis=1))
    n = np.isfinite(values).sum(1, keepdims=True)
    np.testing.assert_allclose(ours.values, (theirs - 1) / (n - 1) - 0.5)
    row("rank every day", slow, fast)

    ret = rng.normal(0, 0.02, values.shape)
    rows = np.arange(0, DAYS, 5)
    signal = p.rows(rows).decide(when.astype(np.int64)[rows])
    backtest.run(signal, rows, ret)
    fast, _ = best(lambda: backtest.run(signal, rows, ret))
    print(f"\nBacktest with drifting weights, tranches and costs: {fast * 1000:.0f} ms "
          f"for {DAYS:,} days x {COMPANIES:,} companies.")


if __name__ == "__main__":
    main()
