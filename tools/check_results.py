"""Questions to ask of the results before believing them. Run after `pit study`.

    python tools/check_results.py

1. Do the loaded numbers match what the companies really reported?
2. Is a market value right, across a stock split?
3. Does the main number come from a few wild price moves, or from one or two years?
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl

from pit import Panel, backtest, pipeline, study

MICROSOFT, APPLE = 789019, 320193


def main() -> None:
    config = pipeline.settings(Path("study.toml"))
    graph = pipeline.build(Path("data"), config)
    facts, market = pipeline._load(graph.path("facts"), graph.path("prices"), config)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    pl.Config.set_tbl_rows(40)

    print("1. Every version of Microsoft's revenue and income for the year to June 2017, $ million")
    print(facts.filter(pl.col("cik") == MICROSOFT, pl.col("period_end") == date(2017, 6, 30), pl.col("qtrs") == 4,
                       pl.col("concept").is_in(["revenue", "net_income"]))
          .select(pl.col("concept").cast(pl.String), pl.col("value") / 1e6, "known_at").sort("concept", "known_at"))

    print("\n2. Apple's market value around its 4-for-1 split of 31 August 2020, $ billion")
    days = [date(2020, 8, 27), date(2020, 8, 28), date(2020, 8, 31), date(2020, 9, 1), date(2020, 11, 2)]
    rows = np.searchsorted(market.dates, np.array(days, "datetime64[D]"))
    column = np.searchsorted(market.ciks, APPLE)
    p = study.inputs(study.version(facts, "honest"), market, rows)
    print(pl.DataFrame({"date": days, "price": p["close"].values[:, column],
                        "value": study.market_cap(p).values[:, column] / 1e9}))

    print("\n3a. Naive minus honest by year, combined strategy")
    daily = {v: pl.read_parquet(graph.path(f"run-{v}") / "daily.parquet") for v in ("honest", "naive")}
    table = pl.DataFrame({"year": daily["honest"]["date"].dt.year(), "honest": daily["honest"][study.PRIMARY],
                          "naive": daily["naive"][study.PRIMARY]})
    print(table.group_by("year").agg((pl.col("honest", "naive").sum() * 100).round(1)).sort("year").with_columns(
        (pl.col("naive") - pl.col("honest")).round(1).alias("difference")))

    print("\n3b. The largest one-day moves of companies in the universe")
    every = study.decision_rows(market, config["every"])
    member = study.universe(study.inputs(study.version(facts, "honest"), market, every), config["top"],
                            config["min_price"]).values == 1
    inside = member[np.maximum(np.searchsorted(every, np.arange(len(market.dates)), side="left") - 1, 0)]
    moves = np.where(inside, np.nan_to_num(market.ret.values), 0.0)
    links = dict(pl.read_parquet(graph.path("prices") / "links.parquet").select("cik", "ticker").iter_rows())
    order = np.argsort(-np.abs(moves), axis=None)[:12]
    d, c = np.unravel_index(order, moves.shape)
    print(pl.DataFrame({"date": market.dates[d], "ticker": [links[int(k)] for k in market.ciks[c]],
                        "move": [f"{x:+.0%}" for x in moves[d, c]]}))

    print("\n3c. The main number when every one-day move is capped")
    del moves, inside, p
    for cap in (None, 0.5, 0.2):
        limit = np.inf if cap is None else cap
        m = replace(market, ret=Panel(np.clip(market.ret.values, -limit, limit), market.ret.known))
        got = {v: study.evaluate(v, facts, m, config)[1][study.PRIMARY].to_numpy() for v in ("honest", "naive")}
        mean, lo, hi = backtest.bootstrap_mean(got["naive"] - got["honest"])
        print(f"   {'no cap' if cap is None else f'{cap:.0%}':>7}: {mean:+.1%} ({lo:+.1%} to {hi:+.1%})")

    print("\n4. Companies in the combined strategy, by year")
    counted = np.isfinite(study.factors(study.inputs(study.version(facts, "honest"), market, every), config["top"],
                                        config["min_price"])[study.PRIMARY].values).sum(1)
    years = market.dates[every].astype("datetime64[Y]").astype(int) + 1970
    print("   " + ", ".join(f"{y}: {counted[years == y].mean():.0f}" for y in np.unique(years)))
    print(f"\nChecked at {datetime.now():%Y-%m-%d %H:%M}")


if __name__ == "__main__":
    main()
