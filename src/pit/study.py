"""How much of a strategy's profit comes only from seeing data too early?

The same factors, companies, prices and trading rules are run on five versions of
the accounting data. They differ in one or two switches:

                when a number is used          which value is used
  honest        when it was filed              the one known then
  early         at the end of its period       the first one reported
  restated      when it was first filed        the last one ever reported
  naive         at the end of its period       the last one ever reported
  lagged        90 days after the period       the last one ever reported

`early` minus `honest` is the price of ignoring filing dates, `restated` minus
`honest` the price of ignoring later corrections. `naive` has both faults, and is
what a table without filing dates gives you. `lagged` is the usual repair for it.
Share counts always stay honest, so market values are the same in every version.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import polars as pl

from pit import asof, backtest, derive, risk
from pit.market import CLOSE_US, Market
from pit.panel import Panel, Signal, unchecked
from pit.store import KEY

VERSIONS = ("honest", "early", "restated", "naive", "lagged")
PRIMARY = "composite"
CONFIG = {"every": 5, "tranches": 4, "fraction": 0.2, "cost_bps": 10.0, "delay": 1, "top": 1500, "min_price": 5.0}


def version(facts: pl.DataFrame, name: str) -> pl.DataFrame:
    """facts plus `use_at`. `known_at` keeps the truth: when that value really became public."""
    if name not in VERSIONS:
        raise ValueError(f"unknown version {name!r}")
    honest = facts.with_columns(pl.col("known_at").alias("use_at"))
    if name == "honest":
        return honest
    shares = honest.filter(pl.col("concept") == "shares")
    by_time = honest.filter(pl.col("concept") != "shares").sort(["known_at", "adsh"])
    first = by_time.unique(KEY, keep="first", maintain_order=True)
    if name == "early":
        chosen = first
    else:
        last = by_time.unique(KEY, keep="last", maintain_order=True).select(*KEY, pl.col("value").alias("v"),
                                                                            pl.col("known_at").alias("k"))
        chosen = first.join(last, on=KEY).with_columns(
            pl.when(pl.col("v") == pl.col("value")).then("known_at").otherwise("k").alias("known_at"),
            pl.col("v").alias("value"))
    end = pl.col("period_end").cast(pl.Datetime("us")) + pl.duration(microseconds=CLOSE_US)
    use = {"early": end, "naive": end, "lagged": end + pl.duration(days=90), "restated": pl.col("use_at")}[name]
    return pl.concat([chosen.with_columns(use.alias("use_at")).select(honest.columns), shares])


def _per_share_base(events: pl.DataFrame, market: Market) -> pl.DataFrame:
    """Share counts divided by all splits up to their date, so later splits can be applied exactly once."""
    s = events.filter(pl.col("concept") == "shares")
    row = np.searchsorted(market.dates, s["period_end"].to_numpy(), side="right") - 1
    col = np.searchsorted(market.ciks, s["cik"].to_numpy())
    ok = (col < len(market.ciks)) & (row >= 0)
    ok[ok] &= market.ciks[col[ok]] == s["cik"].to_numpy()[ok]
    factor = np.ones(s.height)
    factor[ok] = market.splits.values[row[ok], col[ok]]
    return s.with_columns((pl.col("value") / pl.Series(factor)).alias("value"))


def decision_rows(market: Market, every: int) -> np.ndarray:
    return np.arange(0, len(market.dates), every)


def inputs(facts: pl.DataFrame, market: Market, rows: np.ndarray) -> dict[str, Panel]:
    """facts with `use_at` -> one panel per accounting line, plus prices, on the decision days."""
    e = derive.events(facts)
    decisions = market.decisions[rows]

    def get(concept: str, column: str = "value") -> Panel:
        return asof.panel(e, concept, market.ciks, decisions, column)
    p = {c: get(c) for c in ("revenue", "gross_profit", "net_income", "cash_flow", "assets", "equity")}
    p |= {f"{c}_prior": get(c, "prior") for c in ("revenue", "net_income", "assets")}
    p["shares_base"] = asof.panel(_per_share_base(e, market), "shares", market.ciks, decisions)
    p |= {"close": market.close.rows(rows), "splits": market.splits.rows(rows),
          "volume_60d": market.dollar_volume.rolling_mean(60, 40).rows(rows)}
    return p


def market_cap(p: Mapping[str, Panel]) -> Panel:
    cap = p["close"] * p["shares_base"] * p["splits"]
    return cap.where(cap)


def universe(p: Mapping[str, Panel], top: int, min_price: float) -> Panel:
    """1 for the `top` most traded companies over the last 60 days with a price above the minimum."""
    volume = p["volume_60d"].where(p["close"] - min_price)

    def largest(x: np.ndarray) -> np.ndarray:
        out = np.zeros(x.shape)
        for d in range(len(x)):
            ok = np.flatnonzero(np.isfinite(x[d]))
            out[d, ok[np.argsort(-x[d, ok], kind="stable")[:top]]] = 1.0
        return out
    return volume.apply(largest, reads="row")


def raw_factors(p: Mapping[str, Panel], top: int, min_price: float) -> dict[str, Panel]:
    """Seven textbook factors for the companies in the universe, each oriented so that high should be good."""
    cap, assets = market_cap(p), p["assets"].where(p["assets"])
    earlier = p["assets_prior"].where(p["assets_prior"])
    sales_earlier = p["revenue_prior"].where(p["revenue_prior"])
    raw = {
        "earnings_yield": p["net_income"] / cap,
        "book_to_price": p["equity"] / cap,
        "profitability": p["gross_profit"] / assets,
        "cash_earnings": (p["cash_flow"] - p["net_income"]) / assets,
        "low_investment": -(assets / earlier - 1.0),
        "sales_growth": p["revenue"] / sales_earlier - 1.0,
        "earnings_growth": (p["net_income"] - p["net_income_prior"]) / earlier,
    }
    member = universe(p, top, min_price)
    return {name: x.where(member) for name, x in raw.items()}


def factors(p: Mapping[str, Panel], top: int, min_price: float) -> dict[str, Panel]:
    """The factors as ranks, and the rank of their average."""
    return _rank_and_combine(raw_factors(p, top, min_price))


def _rank_and_combine(raw: Mapping[str, Panel]) -> dict[str, Panel]:
    out = {name: x.rank() for name, x in raw.items()}
    ranks = list(out.values())
    total, present = ranks[0].fill(0.0), (ranks[0] * 0.0 + 1.0).fill(0.0)
    for r in ranks[1:]:
        total, present = total + r.fill(0.0), present + (r * 0.0 + 1.0).fill(0.0)
    out[PRIMARY] = (total / present).where(present - 3.0).rank()
    return out


def risk_exposures(p: Mapping[str, Panel], market: Market, rows: np.ndarray, top: int,
                   min_price: float) -> dict[str, Signal]:
    member = universe(p, top, min_price)
    raw = {"size": market_cap(p).log(), "momentum": market.ret.rolling_mean(230, 180).lag(21).rows(rows),
           "volatility": market.ret.rolling_std(60, 40).rows(rows), "value": p["equity"] / market_cap(p)}
    return {k: x.where(member).rank().decide(market.decisions[rows]) for k, x in raw.items()}


def _run(signal: Signal, rows: np.ndarray, market: Market, config: dict, cost_bps: float) -> backtest.Result:
    return backtest.run(signal, rows, market.ret.values, config["tranches"], config["fraction"], cost_bps,
                        config["delay"])


def evaluate(name: str, facts: pl.DataFrame, market: Market, config: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Run every factor on one version. Returns (summary rows, daily returns)."""
    rows = decision_rows(market, config["every"])
    decisions = market.decisions[rows]
    raw = raw_factors(inputs(version(facts, name), market, rows), config["top"], config["min_price"])
    f = _rank_and_combine(raw)
    # One late company makes a whole ranking late, which is right for the gate but says little as a
    # number. For the report, count the companies whose own accounting data was not public yet.
    late = {k: x.leaks(decisions) & np.isfinite(x.values) for k, x in raw.items()}
    late[PRIMARY] = np.any(list(late.values()), axis=0)
    table, daily = [], {"date": market.dates}
    for factor, panel in f.items():
        used = ~np.isnan(panel.values)
        leaking = late[factor] & used
        if name == "honest":
            signal = panel.decide(decisions)         # raises if anything is wrong
        else:
            signal = unchecked(panel, decisions)
        r = _run(signal, rows, market, config, config["cost_bps"])
        ic = backtest.information_coefficient(signal, rows, market.ret.values, config["every"] * config["tranches"],
                                              config["delay"])
        table.append({"version": name, "factor": factor, **r.summary(), "ic": float(ic.mean()) if len(ic) else np.nan,
                     "ic_t": float(ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))) if len(ic) > 2 else np.nan,
                     "leaking_values": float(leaking.sum() / max(used.sum(), 1)), "values": int(used.sum())})
        daily[factor] = r.returns
    return pl.DataFrame(table), pl.DataFrame(daily)


def compare(daily: Mapping[str, pl.DataFrame], start: int = 0) -> pl.DataFrame:
    """Each version minus the honest one, day by day, with block-bootstrap intervals."""
    rows = []
    factor_names = [c for c in daily["honest"].columns if c != "date"]
    others = [v for v in VERSIONS if v != "honest"]
    for factor in factor_names:
        base = daily["honest"][factor].to_numpy()[start:]
        for v in others:
            x = daily[v][factor].to_numpy()[start:] - base
            mean, lo, hi = backtest.bootstrap_mean(x)
            # For looking at all of them at once, a stricter interval (Bonferroni).
            _, blo, bhi = backtest.bootstrap_mean(x, level=1 - 0.05 / (len(factor_names) * len(others)), draws=20000)
            rows.append({"factor": factor, "version": v, "extra_return": mean, "low": lo, "high": hi,
                         "low_strict": blo, "high_strict": bhi})
    return pl.DataFrame(rows)


def data_audit(facts: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """What the filings alone say about delay and restatement. Needs no prices."""
    first = facts.sort(["known_at", "adsh"]).unique(KEY, keep="first", maintain_order=True)
    # A number first seen as last year's comparison is old news. Delay only makes sense for the current period.
    # The share count on the cover is dated weeks after the period, so it says nothing about the delay.
    dated = first.filter(pl.col("concept") != "shares")
    current = dated.filter(pl.col("period_end") == pl.col("period_end").max().over("adsh")).with_columns(
        ((pl.col("known_at") - pl.col("period_end").cast(pl.Datetime("us"))).dt.total_seconds() / 86400).alias("days"))
    delay = (current.unique("adsh").select(
        pl.len().alias("filings"),
        *[pl.col("days").quantile(q).round(1).alias(f"p{int(q * 100)}") for q in (.05, .25, .5, .75, .95)],
        (pl.col("days") > 90).mean().alias("later_than_90_days")))
    versions = facts.sort(["known_at", "adsh"]).group_by(KEY, maintain_order=True).agg(
        pl.col("value").first().alias("first"), pl.col("value").last().alias("last"), pl.len().alias("reports"))
    again = versions.filter(pl.col("reports") > 1).with_columns(
        ((pl.col("last") - pl.col("first")).abs() / pl.col("first").abs()).alias("change"))
    restated = again.group_by("concept").agg(
        pl.len().alias("reported_again"), (pl.col("first") != pl.col("last")).mean().alias("changed"),
        (pl.col("change") > 0.01).mean().alias("changed_over_1pct"),
        (pl.col("change") > 0.10).mean().alias("changed_over_10pct")).sort("concept")
    return {"delay": delay, "restated": restated}


def attribution(facts: pl.DataFrame, market: Market, config: dict) -> pl.DataFrame:
    """Where the honest composite's return comes from: known risk factors, or the stocks themselves."""
    rows = decision_rows(market, config["every"])
    p = inputs(version(facts, "honest"), market, rows)
    signal = factors(p, config["top"], config["min_price"])[PRIMARY].decide(market.decisions[rows])
    r = _run(signal, rows, market, config, cost_bps=0.0)
    model = risk.fit(risk_exposures(p, market, rows, config["top"], config["min_price"]), rows, market.ret.values)
    parts, rest = risk.attribute(model, r.holdings, market.ret.values)
    table = [(n, parts[:, j]) for j, n in enumerate(model.names)] + [("stock-specific", rest), ("total", r.returns)]
    return pl.DataFrame({"source": [n for n, _ in table],
                         "annual_return": [float(x.mean() * backtest.YEAR) for _, x in table],
                         "annual_vol": [float(x.std(ddof=1) * np.sqrt(backtest.YEAR)) for _, x in table]})


def replay(facts: pl.DataFrame, market: Market, config: dict, checks: int = 5, name: str = "honest") -> list[dict]:
    """The strongest check, and the simplest to explain: throw the future away and look for a difference.

    For several decision days, delete every fact and price published later, rebuild all factors
    from the raw tables, and compare that day's values with the ones from the full data.
    """
    rows = decision_rows(market, config["every"])
    full = factors(inputs(version(facts, name), market, rows), config["top"], config["min_price"])
    out = []
    for i in np.unique(np.linspace(len(rows) // 5, 9 * len(rows) // 10, checks).astype(int)):
        d = int(rows[i])
        past = facts.filter(pl.col("known_at") <= pl.lit(int(market.decisions[d])).cast(pl.Datetime("us")))
        then = market.until(d)
        again = factors(inputs(version(past, name), then, rows[: i + 1]), config["top"], config["min_price"])
        pairs = [(full[k].values[i], again[k].values[i]) for k in full]
        different = sum(int((~np.isclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True)).sum()) for a, b in pairs)
        compared = sum(int((np.isfinite(a) | np.isfinite(b)).sum()) for a, b in pairs)
        out.append({"date": str(market.dates[d]), "facts": past.height, "values": compared, "different": different})
    return out
