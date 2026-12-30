"""SEC Financial Statement Data Sets: download, parse, and load as facts.

https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets
One zip per quarter. SUB has one row per filing, NUM one row per reported number.
The numbers are as filed and are never corrected later, which is what makes them
usable for point-in-time work: a correction arrives as a new filing.

`accepted` is the time EDGAR accepted the filing. The SEC's documentation does not
name its time zone. We read it as US Eastern, where EDGAR operates, and compare it
with a 16:00 Eastern market close.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import polars as pl

from pit.concepts import CONCEPTS, TAG_RANK

URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{q}.zip"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-QT", "10-KT/A", "10-QT/A")

FACT_COLUMNS = ["cik", "concept", "period_end", "qtrs", "value", "known_at", "adsh"]


def quarters(first: str, last: str) -> list[str]:
    """quarters("2017q3", "2018q1") -> ["2017q3", "2017q4", "2018q1"]"""
    def index(q: str) -> int:
        m = re.fullmatch(r"(\d{4})q([1-4])", q)
        if not m:
            raise ValueError(f"not a quarter: {q!r}, expected e.g. 2018q1")
        return int(m[1]) * 4 + int(m[2]) - 1
    return [f"{i // 4}q{i % 4 + 1}" for i in range(index(first), index(last) + 1)]


def _get(url: str, contact: str) -> bytes:
    # The SEC asks automated users to name a contact and stay under 10 requests a second.
    request = urllib.request.Request(url, headers={"User-Agent": f"pit-research {contact}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def download(qs: list[str], out: Path, contact: str) -> list[Path]:
    if "@" not in contact:
        raise ValueError("the SEC requires a contact email in the User-Agent")
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for q in qs:
        path = out / f"{q}.zip"
        if not path.exists():
            data = _get(URL.format(q=q), contact)
            if (broken := zipfile.ZipFile(io.BytesIO(data)).testzip()) is not None:
                raise OSError(f"{q}.zip is damaged at {broken}; run again")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(path)
            time.sleep(0.5)
        paths.append(path)
    tickers = out / "company_tickers.json"
    if not tickers.exists():
        tickers.write_bytes(_get(TICKERS_URL, contact))
    return paths


def _scan(z: zipfile.ZipFile, name: str, columns: list[str], folder: Path) -> pl.LazyFrame:
    """Read lazily from disk: num.txt can be several hundred MB and we keep a few percent of it."""
    path = Path(z.extract(name, folder))
    with path.open("rb") as f:
        header = f.readline().decode().strip().split("\t")
    if missing := {"adsh"} - set(header):
        raise ValueError(f"{z.filename}: {name} has no column {missing}")
    frame = pl.scan_csv(path, separator="\t", quote_char=None, encoding="utf8-lossy", infer_schema=False,
                        truncate_ragged_lines=True)
    # Older files have no `segments` column: every row there is unsegmented.
    return frame.select([c for c in columns if c in header]).with_columns(
        [pl.lit(None, dtype=pl.String).alias(c) for c in columns if c not in header])


def _blank(column: str) -> pl.Expr:
    return pl.col(column).is_null() | (pl.col(column).str.strip_chars() == "")


def parse(path: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, int]]:
    """One quarterly zip -> (filings, facts, counts of what was dropped and why)."""
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory() as folder:
        sub = _scan(z, "sub.txt", ["adsh", "cik", "name", "sic", "form", "period", "filed", "accepted", "instance"],
                    Path(folder)).collect()
        num = (_scan(z, "num.txt", ["adsh", "tag", "ddate", "qtrs", "uom", "segments", "coreg", "value"], Path(folder))
               .filter(pl.col("tag").is_in(list(TAG_RANK))).collect(engine="streaming"))

    filings = (
        sub.filter(pl.col("form").is_in(FORMS))
        .select(
            "adsh", pl.col("cik").cast(pl.Int64), "name", pl.col("sic").cast(pl.Int32, strict=False), "form",
            pl.col("period").str.to_date("%Y%m%d", strict=False),
            pl.col("filed").str.to_date("%Y%m%d", strict=False),
            pl.col("accepted").str.slice(0, 19).str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="us", strict=False)
            .alias("known_at"),
            # "aapl-20180331.xml" and "aapl-20230930_htm.xml" -> "AAPL". Other names give no ticker.
            pl.col("instance").str.extract(r"^([A-Za-z]{1,5})-\d{8}(?:\D|$)", 1).str.to_uppercase().alias("ticker"),
        )
    )
    counts = {"filings": sub.height, "not_10k_10q": sub.height - filings.height,
              "no_acceptance_time": filings["known_at"].null_count()}
    filings = filings.drop_nulls("known_at").unique("adsh", keep="first", maintain_order=True)

    tags = pl.DataFrame([(t, c, r, CONCEPTS[c][1]) for t, (c, r) in TAG_RANK.items()],
                        schema=["tag", "concept", "rank", "unit"], orient="row")
    num = num.join(filings.select("adsh", "cik", "known_at", "filed"), on="adsh").join(tags, on="tag")
    whole = num.filter(_blank("segments") & _blank("coreg"))
    counts["part_of_a_company"] = num.height - whole.height
    right_unit = whole.filter(pl.col("uom") == pl.col("unit"))
    counts["other_unit"] = whole.height - right_unit.height
    facts = (
        right_unit.lazy()
        .select("cik", "concept", pl.col("ddate").str.to_date("%Y%m%d", strict=False).alias("period_end"),
                pl.col("qtrs").cast(pl.Int8, strict=False), pl.col("value").cast(pl.Float64, strict=False),
                "known_at", "adsh", "rank", "filed")
        .collect()
    )
    counts["rows_used_concepts"] = facts.height
    counts["no_value"] = facts["value"].null_count()
    facts = facts.drop_nulls(["value", "period_end", "qtrs"])
    kind = pl.col("concept").is_in([c for c, (k, _, _) in CONCEPTS.items() if k == "flow"])
    good_length = pl.when(kind).then(pl.col("qtrs").is_between(1, 4)).otherwise(pl.col("qtrs") == 0)
    counts["odd_period_length"] = facts.height - facts.filter(good_length).height
    facts = facts.filter(good_length)
    # A period that ends well after the filing is a typing error in the filing.
    # Dates are rounded to a month end, so allow that much.
    future = pl.col("period_end") > pl.col("filed").dt.offset_by("16d")
    counts["period_after_filing"] = facts.filter(future).height
    key = ["adsh", "concept", "period_end", "qtrs"]
    facts = facts.filter(~future).sort([*key, "rank", "value"])
    counts["duplicate_tags"] = facts.height - facts.unique(key).height
    facts = facts.unique(key, keep="first", maintain_order=True).select(FACT_COLUMNS)
    counts["facts"] = facts.height
    return filings, facts, counts


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def parse_task(out: Path, path: str) -> None:
    filings, facts, counts = parse(Path(path))
    filings.write_parquet(out / "filings.parquet")
    facts.write_parquet(out / "facts.parquet")
    (out / "counts.json").write_text(json.dumps(counts))
