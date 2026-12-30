"""The commands of the README in order, with stand-ins for the SEC and Yahoo websites."""
import json

import numpy as np
import pandas as pd
import polars as pl
import pytest

from pit import cli, sec, study, synthetic

yfinance = pytest.importorskip("yfinance")


@pytest.fixture
def websites(tmp_path, monkeypatch):
    synthetic.make(tmp_path / "web", companies=60, years=3, seed=3)
    table = pl.read_csv(tmp_path / "web" / "wiki_prices.csv", try_parse_dates=True)
    tickers = sorted(table["ticker"].unique())
    listed = {str(i): {"cik_str": 1000 + int(c), "ticker": t} for i, (c, t) in enumerate(
        (sum((ord(ch) - 65) * 26**k for k, ch in enumerate(t[1:])), t) for t in tickers)}

    def get(url, contact):
        assert contact == "me@example.com"
        if url == sec.TICKERS_URL:
            return json.dumps(listed).encode()
        return (tmp_path / "web" / "sec" / url.rsplit("/", 1)[1]).read_bytes()

    def download(names, start, end, **options):
        assert options["auto_adjust"] is False and options["group_by"] == "ticker"
        out = {}
        for name in names:
            t = table.filter(pl.col("ticker") == ("TAAA" if name == "AAPL" else name)).sort("date")
            split = t["split_ratio"].to_numpy()
            later = np.cumprod(split[::-1])[::-1] / split
            frame = pd.DataFrame({"Close": t["close"].to_numpy() / later, "Adj Close": t["adj_close"].to_numpy(),
                                  "Volume": t["volume"].to_numpy() * later,
                                  "Stock Splits": np.where(split == 1, 0.0, split)},
                                 index=pd.to_datetime(t["date"].to_list()))
            out[name] = frame
        return pd.concat(out, axis=1)
    monkeypatch.setattr(sec, "_get", get)
    monkeypatch.setattr(sec.time, "sleep", lambda s: None)
    monkeypatch.setattr(yfinance, "download", download)
    monkeypatch.chdir(tmp_path)
    config = {**study.CONFIG, "first_quarter": "2011q1", "last_quarter": "2015q3", "start": "2012-01-01",
              "end": "2015-12-31", "prices": "yahoo"}
    (tmp_path / "study.toml").write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in config.items()))
    return tmp_path


def test_every_command_in_order(websites, capsys):
    run = lambda *a: cli.main(["--workers", "1", *a])  # noqa: E731
    with pytest.raises(FileNotFoundError, match="fetch-sec"):
        run("build")
    run("fetch-sec", "--contact", "me@example.com")
    run("build")
    assert "later_than_90_days" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError, match="prices"):
        run("study")
    run("fetch-prices")
    run("study")
    text = (websites / "docs" / "results.md").read_text()
    assert "Prices: yahoo" in text and "60 companies" in text
    assert len(json.loads((websites / "docs" / "data-manifest.json").read_text())) == 19
    capsys.readouterr()
    run("sql", "SELECT count(*) AS n FROM facts_asof(TIMESTAMP '2014-01-31 16:00')")
    assert "n" in capsys.readouterr().out


def test_yahoo_and_wiki_give_the_same_prices(websites):
    from pit import prices
    run = lambda *a: cli.main(["--workers", "1", *a])  # noqa: E731
    run("fetch-sec", "--contact", "me@example.com")
    run("fetch-prices")
    yahoo = prices.from_yahoo(pl.read_parquet(websites / "data" / "yahoo" / "*.parquet"))
    wiki = prices.read_wiki(websites / "web" / "wiki_prices.csv")
    assert yahoo.select("date", "ticker").rows() == wiki.select("date", "ticker").rows()
    for c in ("close", "ret", "split", "dollar_volume"):
        np.testing.assert_allclose(yahoo[c].to_numpy(), wiki[c].to_numpy(), rtol=1e-9)
