"""Turn the finished task graph into docs/results.md and two figures."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl

from pit import study
from pit.dag import Graph

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#e8702a", "#191919", "#666666", "#e7e7e7"
LABEL = {"honest": "honest", "early": "early", "restated": "restated", "naive": "naive", "lagged": "lagged"}


def _pct(x: float, digits: int = 1) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:+.{digits}f}%"


def _table(header: list[str], rows: list[list[str]]) -> str:
    line = lambda cells: "| " + " | ".join(cells) + " |"  # noqa: E731
    return "\n".join([line(header), line(["---"] + ["---:"] * (len(header) - 1)), *map(line, rows)]) + "\n"


def write(graph: Graph, config: dict, docs: Path, note: str = "") -> Path:
    run = {v: pl.read_parquet(graph.path(f"run-{v}") / "summary.parquet") for v in study.VERSIONS}
    daily = {v: pl.read_parquet(graph.path(f"run-{v}") / "daily.parquet") for v in study.VERSIONS}
    diff = pl.read_parquet(graph.path("compare") / "compare.parquet")
    delay = pl.read_parquet(graph.path("audit") / "delay.parquet").row(0, named=True)
    restated = pl.read_parquet(graph.path("audit") / "restated.parquet")
    replay = json.loads((graph.path("replay") / "replay.json").read_text())
    risk = pl.read_parquet(graph.path("attribution") / "attribution.parquet")
    counts = json.loads((graph.path("facts") / "counts.json").read_text())
    size = json.loads((graph.path("attribution") / "market.json").read_text())

    main = diff.filter((pl.col("factor") == study.PRIMARY) & (pl.col("version") == "naive")).row(0, named=True)
    pick = {v: t.filter(pl.col("factor") == study.PRIMARY).row(0, named=True) for v, t in run.items()}
    excludes_zero = main["low"] > 0 or main["high"] < 0
    out = [
        "# Results\n",
        "Written by `pit study`; do not edit by hand. The question, method and predictions are in "
        "[study.md](study.md).\n",
        f"Prices: {config['prices']}, {size['first']} to {size['last']}, {size['days']:,} trading days, "
        f"{size['companies']:,} companies with both filings and prices. Costs {config['cost_bps']:.0f} bps per dollar "
        "traded.\n",
        "## The main number\n",
        f"Seeing the accounting data too early adds **{_pct(main['extra_return'])} a year** to the combined strategy "
        f"(95% interval {_pct(main['low'])} to {_pct(main['high'])}; the interval "
        f"{'does not include' if excludes_zero else 'includes'} zero).\n",
        _table(["combined strategy", "return a year", "volatility", "Sharpe", "rank IC", "worst loss",
                "turnover a year", "companies using data from the future"],
               [[LABEL[v], _pct(r["annual_return"]), f"{100 * r['annual_vol']:.1f}%", f"{r['sharpe']:.2f}",
                 f"{r['ic']:.4f}", f"{100 * r['max_drawdown']:.1f}%", f"{r['annual_turnover']:.1f}x",
                 f"{100 * r['leaking_values']:.1f}%"] for v, r in pick.items()]),
        "![Growth of the combined strategy for each version of the data](growth.png)\n",
        "## Extra return over the honest version, by factor\n",
        "Per year, with 95% block-bootstrap intervals. **Bold** means the interval still excludes zero after "
        "correcting for looking at 32 comparisons.\n",
        _table(["factor", "honest return", *(LABEL[v] for v in study.VERSIONS[1:])],
               [[f, _pct(run["honest"].filter(pl.col("factor") == f)["annual_return"][0]), *(_cell(diff, f, v)
                 for v in study.VERSIONS[1:])] for f in run["honest"]["factor"]]),
        "![Extra return of the naive version, by factor](extra.png)\n",
        "## Where the honest return comes from\n",
        "Before costs. Factor parts use exposures known the day before.\n",
        _table(["source", "return a year", "volatility"],
               [[r["source"], _pct(r["annual_return"]), f"{100 * r['annual_vol']:.1f}%"] for r in risk.to_dicts()]),
        "## The data\n",
        f"{counts['filings'] - counts['not_10k_10q']:,} annual and quarterly reports, {counts['facts']:,} numbers. "
        f"Reports arrive a median of {delay['p50']:.0f} days after the period ends "
        f"(5th to 95th percentile: {delay['p5']:.0f} to {delay['p95']:.0f} days); "
        f"{100 * delay['later_than_90_days']:.1f}% arrive after more than 90 days.\n",
        "Of the numbers that appear in more than one filing:\n",
        _table(["line", "reported again", "changed", "by more than 1%", "by more than 10%"],
               [[r["concept"], f"{r['reported_again']:,}", *(f"{100 * r[k]:.1f}%" for k in (
                   "changed", "changed_over_1pct", "changed_over_10pct"))] for r in restated.to_dicts()]),
        "SHA-256 of every SEC file used: [data-manifest.json](data-manifest.json).\n",
        "Dropped while loading: " + ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in counts.items()
                                              if k not in ("filings", "facts", "rows_used_concepts")) + ".\n",
        "## Replay audit\n",
        "Everything published after the date was deleted, all factors were rebuilt from the raw tables, and that "
        "day's values were compared with the ones from the full data. Values are ranks, so one changed company "
        "moves many others.\n",
        _table(["date", "honest: compared", "different", "naive: compared", "different"],
               [[h["date"], f"{h['values']:,}", f"{h['different']:,}", f"{n['values']:,}", f"{n['different']:,}"]
                for h, n in zip(replay["honest"], replay["naive"], strict=True)]),
    ]
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "results.md").write_text("\n".join(out))
    shutil.copy(graph.path("manifest") / "manifest.json", docs / "data-manifest.json")
    _figures(daily, diff, docs, f" ({note})" if note else "")
    return docs / "results.md"


def _cell(diff: pl.DataFrame, factor: str, version: str) -> str:
    r = diff.filter((pl.col("factor") == factor) & (pl.col("version") == version)).row(0, named=True)
    text = f"{_pct(r['extra_return'])} ({_pct(r['low'])} to {_pct(r['high'])})"
    return f"**{text}**" if r["low_strict"] > 0 or r["high_strict"] < 0 else text


def _figures(daily: dict[str, pl.DataFrame], diff: pl.DataFrame, docs: Path, note: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "axes.titlelocation": "left"})
    # Two colours carry the message; the other versions are context, named at their ends.
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ends: list[tuple[float, str]] = []
    for v in ("early", "restated", "lagged", "naive", "honest"):
        y = 100 * np.cumsum(daily[v][study.PRIMARY].to_numpy())
        color = {"honest": BLUE, "naive": ORANGE}.get(v, "#b4b4b4")
        ax.plot(daily[v]["date"].to_numpy(), y, color=color, lw=2 if v in ("honest", "naive") else 1.2)
        ends.append((float(y[-1]), v))
    low, high = ax.get_ylim()
    ends.sort()
    at, gap = [value for value, _ in ends], 0.06 * (high - low)
    for _ in range(200):                                        # push overlapping labels apart
        for k in range(len(at) - 1):
            push = max(0.0, gap - (at[k + 1] - at[k])) / 2
            at[k], at[k + 1] = at[k] - push, at[k + 1] + push
    for y_label, (_, v) in zip(at, ends, strict=True):
        ax.annotate(LABEL[v], (1.0, y_label), xycoords=("axes fraction", "data"), va="center",
                    color=INK if v in ("honest", "naive") else MUTED, annotation_clip=False)
    ax.set_ylabel("cumulative return, % of capital per side")
    ax.set_title("One strategy, five versions of the accounting data" + note, pad=14)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(docs / "growth.png", dpi=150)

    d = diff.filter(pl.col("version") == "naive").sort("extra_return")
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    y = np.arange(d.height)
    x, lo, hi = (100 * d[c].to_numpy() for c in ("extra_return", "low", "high"))
    ax.hlines(y, lo, hi, color=ORANGE, lw=2)
    ax.plot(x, y, "o", color=ORANGE, ms=8, mec="white", mew=1.5)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, [f.replace("_", " ") for f in d["factor"]])
    ax.set_xlabel("extra return, percentage points a year (line: 95% interval)")
    ax.set_title("What seeing the future adds to each factor, naive minus honest" + note)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(docs / "extra.png", dpi=150)
    plt.close("all")
