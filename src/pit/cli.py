"""pit: fetch data, build the store, run the study."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import polars as pl

from pit import pipeline, prices, report, sec, store, study, synthetic
from pit.dag import TaskFailed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pit", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="data folder (default: data)")
    parser.add_argument("--config", type=Path, default=Path("study.toml"), help="settings (default: study.toml)")
    parser.add_argument("--workers", type=int, default=2, help="processes; each may need 2-3 GB on the full data")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-sec", help="download the SEC quarterly files (several GB)")
    fetch.add_argument("--contact", required=True, help="your email; the SEC asks for one in every request")
    commands.add_parser("build", help="parse the SEC files into the store and report on delays and restatements")
    commands.add_parser("fetch-prices", help="download daily prices from Yahoo for every listed company in the store")
    commands.add_parser("study", help="run the five versions, the audits and the report")
    commands.add_parser("sql", help="query the store").add_argument("query")
    demo = commands.add_parser("demo", help="make a synthetic market and run the whole study on it")
    demo.add_argument("--companies", type=int, default=200)
    args = parser.parse_args(argv)

    if args.command == "demo":
        folder = args.data / "demo"
        print(f"making {args.companies} companies in {folder}")
        synthetic.make(folder, companies=args.companies)
        config: dict[str, Any] = {**study.CONFIG, "first_quarter": "2011q1", "last_quarter": "2017q3",
                  "start": "2012-01-01", "end": "2017-12-31", "prices": "wiki"}
        graph = pipeline.build(folder, config)
        graph.run(workers=args.workers)
        print(f"wrote {report.write(graph, config, folder / 'docs', 'synthetic market')}")
        return 0

    config = pipeline.settings(args.config)
    if args.command == "fetch-sec":
        quarters = sec.quarters(config["first_quarter"], config["last_quarter"])
        for i, q in enumerate(quarters, 1):
            path, = sec.download([q], args.data / "sec", args.contact)
            print(f"  {i}/{len(quarters)} {path.name} {path.stat().st_size / 1e6:.0f} MB", flush=True)
    elif args.command == "build":
        graph = pipeline.build(args.data, config, stage="facts")
        graph.run(workers=args.workers)
        for name in ("delay", "restated"):
            print(pl.read_parquet(graph.path("audit") / f"{name}.parquet"))
    elif args.command == "fetch-prices":
        graph = pipeline.build(args.data, config, stage="facts")
        graph.run(["facts"], workers=args.workers)
        links = prices.link_current(store.Store(graph.path("facts")).filings(),
                                    args.data / "sec" / "company_tickers.json")
        prices.fetch_yahoo(links["ticker"].to_list(), config["start"], config["end"], args.data / "yahoo")
    elif args.command == "study":
        graph = pipeline.build(args.data, config)
        graph.run(workers=args.workers)
        print(f"wrote {report.write(graph, config, Path('docs'))}")
    elif args.command == "sql":
        graph = pipeline.build(args.data, config, stage="facts")
        graph.run(["facts"], workers=args.workers)
        print(store.Store(graph.path("facts")).sql(args.query))
    return 0


def entry() -> int:
    """The `pit` command: expected problems as one line, not a stack trace."""
    try:
        return main()
    except (FileNotFoundError, ValueError, ConnectionError, TaskFailed) as problem:
        print(f"pit: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(entry())
