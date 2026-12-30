"""Daily prices, and matching tickers to companies.

Stored columns: date, ticker, close (as traded that day), ret (total return since the
previous close), split (new shares per old share, 1 on normal days), dollar_volume.

Sources:
  wiki   the public-domain Quandl WIKI file (ends March 2018; includes some companies
         that later disappeared). No longer offered by Nasdaq; bring your own copy.
  yahoo  fetched with yfinance. Companies that no longer trade are missing, so any
         result has survivorship bias. For your own research use; do not republish it.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import polars as pl

RAW = {"date": pl.Date, "ticker": pl.String, "close": pl.Float64, "adj": pl.Float64, "split": pl.Float64,
       "volume": pl.Float64}
COLUMNS = ["date", "ticker", "close", "ret", "split", "dollar_volume"]
MAX_MOVE = 5.0      # a one-day gain above 500% is treated as a data error


def _finish(df: pl.LazyFrame) -> pl.DataFrame:
    """Input: date, ticker, close (as traded), adj (split- and dividend-adjusted), split, volume."""
    return (
        df.filter((pl.col("close") > 0) & (pl.col("adj") > 0))
        .unique(["ticker", "date"], keep="last").sort(["ticker", "date"])
        .with_columns((pl.col("adj") / pl.col("adj").shift(1).over("ticker") - 1).alias("ret"),
                      pl.col("split").fill_null(1.0).replace(0.0, 1.0),
                      (pl.col("close") * pl.col("volume")).alias("dollar_volume"))
        .with_columns(pl.when(pl.col("ret").is_between(-0.99, MAX_MOVE)).then("ret").alias("ret"))
        .select(COLUMNS).collect()
    )


def read_wiki(path: Path, start: str = "2009-01-01") -> pl.DataFrame:
    return _finish(
        pl.scan_csv(path, try_parse_dates=True, infer_schema_length=10_000)
        .filter(pl.col("date") >= pl.lit(start).str.to_date())
        .select("date", "ticker", pl.col("close").cast(pl.Float64), pl.col("adj_close").cast(pl.Float64).alias("adj"),
                pl.col("split_ratio").cast(pl.Float64).alias("split"), pl.col("volume").cast(pl.Float64)))


def from_yahoo(raw: pl.DataFrame) -> pl.DataFrame:
    """Yahoo's close is already adjusted for later splits. Undo that to get the traded price."""
    later = pl.col("split").cum_prod(reverse=True).over("ticker") / pl.col("split")
    return _finish(
        raw.lazy().with_columns(pl.col("split").fill_null(1.0).replace(0.0, 1.0)).sort(["ticker", "date"])
        .with_columns((pl.col("close") * later).alias("close"), (pl.col("volume") / later).alias("volume")))


# These certainly exist, so if one is missing from an answer Yahoo is refusing us. Several, because
# yfinance asks in random order and a refusal can begin in the middle of a batch.
CANARIES = {"AAPL", "IBM", "KO", "MSFT", "XOM"}


def _download(names: list[str], start: str, end: str) -> pl.DataFrame:
    import yfinance  # optional dependency
    wide = yfinance.download(names, start=start, end=end, auto_adjust=False, actions=True, group_by="ticker",
                             progress=False, threads=True)
    rows = [pl.DataFrame(schema=RAW)]
    for name in names:
        if wide is None or name not in wide.columns.get_level_values(0):
            continue
        one = wide[name].dropna(subset=["Close"])
        if one.empty:               # no data; yfinance then leaves out the "Stock Splits" column too
            continue
        rows.append(pl.DataFrame({
            "date": [d.date() for d in one.index], "ticker": [name] * len(one),
            "close": one["Close"].to_numpy(float), "adj": one["Adj Close"].to_numpy(float),
            "split": one["Stock Splits"].to_numpy(float), "volume": one["Volume"].to_numpy(float)}, schema=RAW))
    return pl.concat(rows)


def fetch_yahoo(tickers: list[str], start: str, end: str, folder: Path, batch: int = 100,
                download: Callable[[list[str], str, str], pl.DataFrame] = _download,
                sleep: Callable[[float], None] = time.sleep) -> None:
    """Download in batches. Finished batches are kept, so a stopped run can be continued.

    When Yahoo refuses, yfinance returns an empty table and no error. We must not record that
    as "no such company", so every request also asks for companies that certainly exist."""
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(tickers), batch):
        names = tickers[i:i + batch]
        part = folder / f"{hashlib.sha256(repr((names, start, end)).encode()).hexdigest()[:16]}.parquet"
        if part.exists():
            continue
        found = pl.DataFrame(schema=RAW)
        missing, answered, wait = names, 0, 30.0
        while missing and answered < 2:                 # ask a second time for what the first answer lacked
            got = download(sorted({*missing, *CANARIES}), start, end)
            if set(got["ticker"]) >= CANARIES:
                answered += 1
            elif wait > 1000:
                raise ConnectionError("Yahoo is refusing requests. Wait an hour and run the same command again; "
                                      "finished batches are kept.")
            else:
                print(f"  Yahoo is not answering; waiting {wait:.0f} s", flush=True)
                sleep(wait)
                wait *= 2
            found = pl.concat([found, got.filter(pl.col("ticker").is_in(missing))])
            missing = sorted(set(missing) - set(found["ticker"]))
        found.write_parquet(part.with_suffix(".tmp"))
        part.with_suffix(".tmp").rename(part)
        print(f"  prices {min(i + batch, len(tickers))}/{len(tickers)}: "
              f"{len(names) - len(missing)} of {len(names)} found", flush=True)


def link_filed(filings: pl.DataFrame) -> pl.DataFrame:
    """ticker -> cik from the ticker in each company's own file names, which was right at the
    time. For price files that use old tickers (wiki). A ticker used by two companies goes to
    the one that filed under it more often."""
    return (
        filings.drop_nulls("ticker").group_by("cik", "ticker").agg(pl.len().alias("n"))
        .sort(["cik", "n", "ticker"], descending=[False, True, False]).unique("cik", keep="first", maintain_order=True)
        .sort(["ticker", "n", "cik"], descending=[False, True, False])
        .unique("ticker", keep="first", maintain_order=True)
        .select("ticker", "cik").sort("ticker"))


def link_current(filings: pl.DataFrame, tickers_json: Path) -> pl.DataFrame:
    """ticker -> cik from the SEC's list of today's tickers. For price sources that use today's
    tickers (yahoo). A dead company's old ticker may belong to somebody else now, so companies
    that are not on the list get no prices rather than wrong ones."""
    listed = json.loads(Path(tickers_json).read_text())
    return (
        pl.DataFrame({"ticker": [r["ticker"].upper() for r in listed.values()],
                      "cik": [int(r["cik_str"]) for r in listed.values()]})
        .unique("cik", keep="first", maintain_order=True)       # the first is the company's main share class
        .join(filings.select("cik").unique(), on="cik").sort("ticker"))
