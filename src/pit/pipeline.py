"""The whole study as a task graph.

    parse:<quarter>  ->  facts  ->  links  ->  market  ->  run:<version>  ->  results
                                   prices  ->

Every task writes files into its own folder; see dag.py for how results are reused.
"""
from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl

from pit import market, prices, sec, store, study
from pit.concepts import CONCEPTS
from pit.dag import Graph, Task

SETTINGS = {*study.CONFIG, "first_quarter", "last_quarter", "start", "end", "prices"}


def settings(path: Path) -> dict[str, Any]:
    with Path(path).open("rb") as f:
        given = tomllib.load(f)
    if wrong := set(given) ^ SETTINGS:
        raise ValueError(f"{path}: missing or unknown settings {sorted(wrong)}")
    if given["prices"] not in ("yahoo", "wiki"):
        raise ValueError("prices must be 'yahoo' or 'wiki'")
    return given


# -- tasks -------------------------------------------------------------------
def merge(out: Path, *parsed: Path) -> None:
    """All quarters together. The layout is the one pit.store.Store reads."""
    for table in ("facts", "filings"):
        (out / table).mkdir()
        pl.scan_parquet([p / f"{table}.parquet" for p in parsed]).sink_parquet(out / table / "all.parquet")
    total: dict[str, int] = {}
    for p in parsed:
        for k, v in json.loads((p / "counts.json").read_text()).items():
            total[k] = total.get(k, 0) + v
    (out / "counts.json").write_text(json.dumps(total, indent=1))


def audit(out: Path, facts: Path) -> None:
    for name, table in study.data_audit(store.Store(facts).facts()).items():
        table.write_parquet(out / f"{name}.parquet")


def load_prices(out: Path, facts: Path, source: str, files: list[str]) -> None:
    filings = store.Store(facts).filings()
    if source == "wiki":
        table, links = prices.read_wiki(Path(files[0])), prices.link_filed(filings)
    else:
        table = prices.from_yahoo(pl.read_parquet(files[1:]))
        links = prices.link_current(filings, Path(files[0]))
    table.write_parquet(out / "prices.parquet")
    links.write_parquet(out / "links.parquet")


def _load(facts: Path, price: Path, config: Mapping[str, Any]) -> tuple[pl.DataFrame, market.Market]:
    m = market.load(pl.read_parquet(price / "prices.parquet"), pl.read_parquet(price / "links.parquet"),
                    config["start"], config["end"], config["min_price"])
    f = (pl.scan_parquet(facts / "facts" / "*.parquet").filter(pl.col("cik").is_in(m.ciks.tolist()))
         # Filing ids only break ties, so their order is enough. Numbers sort faster and take less room.
         .with_columns(pl.col("concept").cast(pl.Enum(list(CONCEPTS))), pl.col("adsh").rank("dense")).collect())
    return f, m


def run_version(out: Path, facts: Path, price: Path, name: str, config: dict) -> None:
    table, daily = study.evaluate(name, *_load(facts, price, config), config)
    table.write_parquet(out / "summary.parquet")
    daily.write_parquet(out / "daily.parquet")


def check(out: Path, facts: Path, price: Path, config: dict) -> None:
    """Replay audit of the honest version, and of the naive one to show the audit can fail."""
    f, m = _load(facts, price, config)
    result = {name: study.replay(f, m, config, name=name) for name in ("honest", "naive")}
    (out / "replay.json").write_text(json.dumps(result, indent=1))
    if any(r["different"] for r in result["honest"]):
        raise AssertionError(f"the honest version changed when its future was removed: {result['honest']}")


def attribute(out: Path, facts: Path, price: Path, config: dict) -> None:
    f, m = _load(facts, price, config)
    study.attribution(f, m, config).write_parquet(out / "attribution.parquet")
    (out / "market.json").write_text(json.dumps({
        "companies": len(m.ciks), "days": len(m.dates), "first": str(m.dates[0]), "last": str(m.dates[-1])}))


def manifest(out: Path, files: list[str]) -> None:
    """Which files the results were made from. The SEC has replaced old files before (December 2024)."""
    (out / "manifest.json").write_text(json.dumps({Path(f).name: sec.digest(Path(f)) for f in files}, indent=1))


def compare(out: Path, *runs: Path) -> None:
    daily = {v: pl.read_parquet(r / "daily.parquet") for v, r in zip(study.VERSIONS, runs, strict=True)}
    study.compare(daily).write_parquet(out / "compare.parquet")


# -- the graph ---------------------------------------------------------------
def build(data: Path, config: dict[str, Any], stage: str = "study") -> Graph:
    """stage "facts" needs only the SEC files; "study" needs prices as well."""
    data = Path(data).resolve()
    quarters = sec.quarters(config["first_quarter"], config["last_quarter"])
    zips = {q: data / "sec" / f"{q}.zip" for q in quarters}
    if missing := [q for q, p in zips.items() if not p.exists()]:
        raise FileNotFoundError(f"{len(missing)} SEC files are missing, from {missing[0]} to {missing[-1]}; "
                                "run `pit fetch-sec` first")
    tasks = [Task(f"parse-{q}", sec.parse_task, params={"path": str(p)}, files=[p]) for q, p in zips.items()]
    tasks += [Task("facts", merge, needs=[t.name for t in tasks]), Task("audit", audit, needs=["facts"], heavy=True),
              Task("manifest", manifest, params={"files": [str(p) for p in zips.values()]}, files=list(zips.values()))]
    if stage == "facts":
        return Graph(tasks, data / "cache")

    if config["prices"] == "wiki":
        files = [data / "wiki_prices.csv"]
    else:
        files = [data / "sec" / "company_tickers.json", *sorted((data / "yahoo").glob("*.parquet"))]
    if len(files) < (1 if config["prices"] == "wiki" else 2) or not all(f.exists() for f in files):
        raise FileNotFoundError(f"no {config['prices']} prices in {data}; see `pit fetch-prices --help`")
    both = ["facts", "prices"]
    tasks.append(Task("prices", load_prices, needs=["facts"], files=files, heavy=True,
                      params={"source": config["prices"], "files": [str(f) for f in files]}))
    tasks += [Task(f"run-{v}", run_version, needs=both, params={"name": v, "config": config}, heavy=True)
              for v in study.VERSIONS]
    tasks += [Task("compare", compare, needs=[f"run-{v}" for v in study.VERSIONS]),
              Task("replay", check, needs=both, params={"config": config}, heavy=True),
              Task("attribution", attribute, needs=both, params={"config": config}, heavy=True)]
    return Graph(tasks, data / "cache")
