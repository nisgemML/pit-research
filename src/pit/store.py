"""A two-time store of reported numbers.

Each fact has two times: the period it describes (`period_end`, `qtrs`) and the
moment it became public (`known_at`). Nothing is overwritten. A restatement is a
second row for the same period with a later `known_at`, so any past state can be
rebuilt exactly.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb
import polars as pl

KEY = ["cik", "concept", "period_end", "qtrs"]


def as_of(facts: pl.DataFrame, when: datetime) -> pl.DataFrame:
    """What was known at `when`: the newest version of each number public by then.

    This is the definition everything else is tested against, so it is kept as
    simple as possible.
    """
    return (facts.filter(pl.col("known_at") <= when)
            .sort(["known_at", "adsh"]).unique(KEY, keep="last", maintain_order=True).sort(KEY))


def revisions(facts: pl.DataFrame) -> pl.DataFrame:
    """Numbers whose value changed after it was first reported."""
    return (facts.sort(["known_at", "adsh"]).group_by(KEY, maintain_order=True)
            .agg(pl.col("value").first().alias("first"), pl.col("value").last().alias("last"),
                 pl.col("known_at").first().alias("first_known"), pl.col("known_at").last().alias("last_known"),
                 pl.len().alias("reports"))
            .filter(pl.col("first") != pl.col("last")))


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)

    def facts(self) -> pl.DataFrame:
        return pl.read_parquet(self.root / "facts" / "*.parquet")

    def filings(self) -> pl.DataFrame:
        return pl.read_parquet(self.root / "filings" / "*.parquet")

    def sql(self, query: str) -> pl.DataFrame:
        """Run SQL. Tables: facts, filings, prices. Macro: facts_asof(TIMESTAMP '2018-01-31 16:00')."""
        con = duckdb.connect()
        for table in ("facts", "filings"):
            con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{self.root / table}/*.parquet')")
        if (self.root / "prices.parquet").exists():
            con.execute(f"CREATE VIEW prices AS SELECT * FROM read_parquet('{self.root / 'prices.parquet'}')")
        con.execute("""CREATE MACRO facts_asof(t) AS TABLE
            SELECT * FROM facts WHERE known_at <= t
            QUALIFY row_number() OVER (PARTITION BY cik, concept, period_end, qtrs
                                       ORDER BY known_at DESC, adsh DESC) = 1""")
        return pl.DataFrame(con.sql(query).to_arrow_table())
