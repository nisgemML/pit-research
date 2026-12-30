"""A made-up market whose truth we know, written in the SEC's own file format.

Prices react to each filing at the first close after it is accepted. So by
construction, nobody trading after that close can profit from accounting data, and
an honest backtest must find nothing. Someone who sees the numbers at the end of
the quarter can. `drift` adds real, slow profit after each filing, to check that the
honest backtest can also find something when there is something to find.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

SUB = "adsh\tcik\tname\tsic\tform\tperiod\tfiled\taccepted\tinstance"
NUM = "adsh\ttag\tversion\tddate\tqtrs\tuom\tsegments\tcoreg\tvalue\tfootnote"
FLOWS = ("revenue", "GrossProfit", "NetIncomeLoss", "NetCashProvidedByUsedInOperatingActivities")


@dataclass
class Quarter:
    end: datetime
    in_year: int                # 1 to 4
    flows: dict[str, float]     # this quarter alone
    assets: float
    shares: float


@dataclass
class Company:
    cik: int
    ticker: str
    sic: int
    old_tag_until: int          # year in which it moves to the newer revenue tag
    quarters: list[Quarter] = field(default_factory=list)
    filed: int = 0


@dataclass
class Files:
    """Rows for sub.txt and num.txt, by quarterly file."""
    sub: dict[str, list[tuple]] = field(default_factory=dict)
    num: dict[str, list[tuple]] = field(default_factory=dict)

    def add(self, who: Company, form: str, when: datetime, income_error: float = 0.0) -> None:
        """One filing: year to date, the same period last year, the single quarter for Q2 and Q3 (as
        companies do), the balance sheet, and two rows that a loader must ignore."""
        who.filed += 1
        now = who.quarters[-1]
        adsh = f"{who.cik:010d}-{when.year % 100:02d}-{who.filed:06d}"
        name = f"{when.year}q{(when.month - 1) // 3 + 1}"
        num = self.num.setdefault(name, [])
        self.sub.setdefault(name, []).append((
            adsh, who.cik, f"COMPANY {who.cik}", who.sic, form, f"{now.end:%Y%m%d}", f"{when:%Y%m%d}",
            f"{when:%Y-%m-%d %H:%M:%S}.0", f"{who.ticker.lower()}-{now.end:%Y%m%d}.xml"))

        def row(tag: str, at: datetime, length: int, value: float, unit: str = "USD", segment: str = "") -> None:
            num.append((adsh, tag, "us-gaap/2015", f"{at:%Y%m%d}", length, unit, segment, "", f"{value:.4f}", ""))
        for flow in FLOWS:
            tag = flow if flow != "revenue" else "SalesRevenueNet" if when.year < who.old_tag_until else "Revenues"
            error = income_error * now.flows[flow] if flow == "NetIncomeLoss" else 0.0
            for back in (0, 4):
                part = who.quarters[: len(who.quarters) - back][-now.in_year:]
                if len(part) == now.in_year:
                    total = sum(q.flows[flow] for q in part)
                    row(tag, part[-1].end, now.in_year, total + (error if back == 0 else 0.0))
            if now.in_year in (2, 3) and flow != FLOWS[3]:
                row(tag, now.end, 1, now.flows[flow] + error)
        row("Revenues", now.end, now.in_year, 1.0, segment="Segment=Europe;")
        row("Revenues", now.end, now.in_year, 2.0, unit="EUR")
        row("Assets", now.end, 0, now.assets)
        row("StockholdersEquity", now.end, 0, 0.5 * now.assets)
        row("CommonStockSharesOutstanding", now.end, 0, now.shares, "shares")

    def write(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name in self.sub:
            with zipfile.ZipFile(folder / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
                for file, header, rows in (("sub.txt", SUB, self.sub[name]), ("num.txt", NUM, self.num[name])):
                    info = zipfile.ZipInfo(file, (2020, 1, 1, 0, 0, 0))      # same input, same bytes
                    z.writestr(info, "\n".join([header, *("\t".join(map(str, r)) for r in rows)]) + "\n")


def _month_end(index: int) -> datetime:
    year, month = divmod(index + 1, 12)
    return datetime(year, month + 1, 1) - timedelta(days=1)


def make(folder: Path, companies: int = 200, first_year: int = 2012, years: int = 5, seed: int = 0,
         drift: float = 0.0, reaction: float = 0.04, restate: float = 0.08) -> None:
    """Writes sec/<quarter>.zip and wiki_prices.csv for first_year and the `years` after it."""
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    days = np.arange(np.datetime64(f"{first_year}-01-01"), np.datetime64(f"{first_year + years + 1}-01-01"))
    days = days[np.is_busday(days)]
    closes = days.astype("datetime64[us]") + np.timedelta64(16, "h")
    ret = rng.normal(0, 0.008, (len(days), 1)) + rng.normal(0, 0.015, (len(days), companies))
    files, prices = Files(), []

    def react(when: datetime, company: int, surprise: float) -> None:
        d = int(np.searchsorted(closes, np.datetime64(when, "us")))         # first close at or after it
        if d < len(days):
            ret[d, company] += reaction * surprise
            ret[d + 2: d + 42, company] += drift * surprise / 40            # starts after an honest trader is in

    for c in range(companies):
        who = Company(1000 + c, "T" + "".join(chr(65 + (c // 26 ** i) % 26) for i in range(3)),
                      int(rng.choice([2834, 3571, 6021, 5411])),
                      first_year + 3 if rng.random() < 0.5 else 0)
        year_end = int(rng.choice([11, 11, 11, 5, 8]))                      # month the fiscal year ends in
        split_day = int(rng.integers(300, len(days) - 100)) if rng.random() < 0.15 else len(days)
        split = np.where(np.arange(len(days)) == split_day, 2.0, 1.0)
        assets, base_shares = float(rng.lognormal(20, 1)), float(rng.integers(10, 200)) * 1e6
        sales, margin = assets * rng.uniform(0.1, 0.3), rng.uniform(0.03, 0.12)
        for q in range(-8, years * 4 + 2):
            month = first_year * 12 + year_end + 3 * q - 9
            end, surprise = _month_end(month), float(rng.normal())
            sales *= 1.01 + 0.02 * surprise
            assets *= 1.01 + 0.01 * rng.normal()
            income = sales * (margin + 0.03 * surprise)
            shares = base_shares * float(np.prod(split[days <= np.datetime64(end, "D")]))
            flows = (sales, 0.4 * sales, income, income + 0.02 * sales * rng.normal())
            who.quarters.append(Quarter(end, (month - year_end) % 12 // 3 or 4, dict(zip(FLOWS, flows, strict=True)),
                                        assets, shares))
            annual = who.quarters[-1].in_year == 4
            form, wait = ("10-K", rng.integers(45, 88)) if annual else ("10-Q", rng.integers(25, 44))
            accepted = end + timedelta(days=int(wait), minutes=int(rng.integers(6 * 60, 22 * 60)))
            if len(who.quarters) < 5 or accepted.year < first_year - 1:
                continue
            files.add(who, form, accepted)
            react(accepted, c, surprise)
            if rng.random() < restate:                                      # a correction, and prices react to it
                error = float(rng.normal())
                later = accepted + timedelta(days=int(rng.integers(30, 80)), hours=1)
                files.add(who, form + "/A", later, 0.5 * error)
                react(later, c, error * np.sign(income))
        adjusted = 40 * np.cumprod(1 + np.clip(ret[:, c], -0.9, 1))
        prices.append(pl.DataFrame({
            "ticker": who.ticker, "date": days, "close": adjusted / np.cumprod(split),
            "volume": base_shares * 0.01 * np.cumprod(split), "ex-dividend": 0.0, "split_ratio": split,
            "adj_close": adjusted}))
    files.write(folder / "sec")
    pl.concat(prices).write_csv(folder / "wiki_prices.csv")
