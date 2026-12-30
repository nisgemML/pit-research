import json
from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pytest

from pit import prices


def test_yahoo_prices_are_unadjusted_for_later_splits():
    """A 4-for-1 split on day 3. Yahoo shows 100 as 25 before it; the traded price was 100."""
    raw = pl.DataFrame({"date": [date(2020, 8, d) for d in (26, 27, 28, 31)], "ticker": "AAPL",
                        "close": [25.0, 26.0, 27.0, 28.0], "adj": [24.0, 24.96, 25.92, 26.88],
                        "split": [0.0, 0.0, 0.0, 4.0], "volume": [400.0, 400.0, 400.0, 400.0]})
    p = prices.from_yahoo(raw)
    assert p["close"].to_list() == [100.0, 104.0, 108.0, 28.0]
    assert p["dollar_volume"].to_list() == [25 * 400.0, 26 * 400.0, 27 * 400.0, 28 * 400.0]
    np.testing.assert_allclose(p["ret"].to_list()[1:], [0.04, 25.92 / 24.96 - 1, 26.88 / 25.92 - 1])
    assert p["ret"][0] is None


def test_two_splits_multiply():
    raw = pl.DataFrame({"date": [date(2020, 1, d) for d in (1, 2, 3)], "ticker": "X", "close": [1.0, 1.0, 1.0],
                        "adj": 1.0, "split": [0.0, 2.0, 3.0], "volume": 1.0})
    assert prices.from_yahoo(raw)["close"].to_list() == [6.0, 3.0, 1.0]


def test_impossible_returns_are_missing():
    raw = pl.DataFrame({"date": [date(2020, 1, d) for d in (1, 2, 3)], "ticker": "X", "close": [1.0, 100.0, 1.0],
                        "adj": [1.0, 100.0, 1.0], "split": 0.0, "volume": 1.0})
    assert prices.from_yahoo(raw)["ret"].to_list() == [None, None, -0.99]


def filings():
    return pl.DataFrame({"cik": [1, 1, 1, 2, 3, 4], "ticker": ["FB", "FB", "META", "FB", None, "XYZ"]})


def test_old_tickers_go_to_whoever_used_them_most():
    assert prices.link_filed(filings()).rows() == [("FB", 1), ("XYZ", 4)]


def test_current_tickers_never_give_a_dead_company_somebody_elses_prices(tmp_path):
    listed = {"0": {"cik_str": 1, "ticker": "META"}, "1": {"cik_str": 99, "ticker": "XYZ"},
              "2": {"cik_str": 1, "ticker": "METB"}}
    (tmp_path / "t.json").write_text(json.dumps(listed))
    # Company 4 filed as XYZ, but XYZ is company 99 today.
    assert prices.link_current(filings(), tmp_path / "t.json").rows() == [("META", 1)]


class FakeYahoo:
    """Answers like yfinance: when it refuses, it returns nothing and says nothing."""
    def __init__(self, refuse=(), dead=()):
        self.calls, self.refuse, self.dead = [], set(refuse), set(dead)

    def __call__(self, names, start, end):
        self.calls.append(names)
        if len(self.calls) in self.refuse:
            return pl.DataFrame(schema=prices.RAW)
        have = [n for n in names if n not in self.dead]
        return pl.DataFrame({"date": [date(2020, 1, 1)] * len(have), "ticker": have, "close": 1.0, "adj": 1.0,
                             "split": 0.0, "volume": 1.0}, schema=prices.RAW)


def fetched(folder):
    return sorted(pl.read_parquet(folder / "*.parquet")["ticker"])


def test_a_silent_refusal_is_not_recorded_as_no_such_company(tmp_path):
    yahoo, naps = FakeYahoo(refuse=[1, 2]), []
    prices.fetch_yahoo(["A", "B", "C"], "2020-01-01", "2020-02-01", tmp_path, 2, yahoo, naps.append)
    assert fetched(tmp_path) == ["A", "B", "C"] and naps == [30, 60]


def test_a_company_yahoo_does_not_have_is_asked_for_twice_then_skipped(tmp_path):
    yahoo = FakeYahoo(dead=["B"])
    prices.fetch_yahoo(["A", "B"], "2020-01-01", "2020-02-01", tmp_path, 2, yahoo, None)
    assert fetched(tmp_path) == ["A"] and [sorted({*c} - prices.CANARIES) for c in yahoo.calls] == [["A", "B"], ["B"]]


def test_a_long_refusal_stops_and_a_second_run_continues(tmp_path):
    with pytest.raises(ConnectionError, match="again"):
        prices.fetch_yahoo(["A", "B"], "2020-01-01", "2020-02-01", tmp_path, 1, FakeYahoo(refuse=range(2, 99)),
                           lambda _: 0)
    assert fetched(tmp_path) == ["A"]
    yahoo = FakeYahoo()
    prices.fetch_yahoo(["A", "B"], "2020-01-01", "2020-02-01", tmp_path, 1, yahoo, None)
    assert fetched(tmp_path) == ["A", "B"] and len(yahoo.calls) == 1


def test_a_refusal_in_the_middle_of_a_batch_is_noticed(tmp_path):
    """Some companies answered, then Yahoo stopped: B looks as if it did not exist."""
    yahoo, naps = FakeYahoo(), []
    whole = yahoo.__call__

    def cut_off(names, start, end):
        got = whole(names, start, end)
        return got.filter(~pl.col("ticker").is_in(["B", "MSFT"])) if len(yahoo.calls) == 1 else got
    prices.fetch_yahoo(["A", "B"], "2020-01-01", "2020-02-01", tmp_path, 2, cut_off, naps.append)
    assert fetched(tmp_path) == ["A", "B"] and naps == [30]


def test_a_batch_with_missing_companies_through_the_real_yfinance(monkeypatch):
    """Only the network call is replaced. For a company without data yfinance builds a table of its
    own, with fewer columns; this stopped the first real download."""
    yfinance = pytest.importorskip("yfinance")

    def history(self, **options):
        if self.ticker == "GONE":
            raise ValueError("possibly delisted; no price data found")
        assert options["auto_adjust"] is False and options["actions"] is True
        days = pd.DatetimeIndex(["2020-01-02", "2020-01-03"], tz="America/New_York", name="Date")
        return pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 2.0, "Adj Close": 3.0, "Volume": 4,
                             "Dividends": 0.0, "Stock Splits": 0.0}, index=days)
    monkeypatch.setattr(yfinance.Ticker, "history", history)
    got = prices._download(["AAPL", "GONE", "MSFT"], "2020-01-01", "2020-02-01")
    assert got["ticker"].to_list() == ["AAPL", "AAPL", "MSFT", "MSFT"]
    assert got.row(0) == (date(2020, 1, 2), "AAPL", 2.0, 3.0, 0.0, 4.0)
    assert prices._download(["GONE"], "2020-01-01", "2020-02-01").is_empty()
