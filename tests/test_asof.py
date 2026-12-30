"""The fast engine against the slow definition: at any moment, look only at rows public
by then, take the newest version of each number, and add up twelve months by hand."""
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pit import asof, derive
from pit.store import KEY, Store, as_of, revisions

BASE = 2014 * 12
FAR = 10_000


def month_end(m):
    y, k = divmod(m + 1, 12)
    return (datetime(y, k + 1, 1) - timedelta(days=1)).date()


def random_facts(seed, n=60):
    """Messy on purpose: missing quarters, restatements, repeated times, two companies."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        concept = str(rng.choice(["net_income", "assets"], p=[0.8, 0.2]))
        m = BASE + 3 * int(rng.integers(0, 9)) + 2
        length = 0 if concept == "assets" else int(rng.integers(1, 5))
        known = datetime(2014, 1, 1) + timedelta(days=int(rng.integers(60, 900)), hours=int(rng.integers(0, 3)))
        rows.append((int(rng.integers(1, 3)), concept, month_end(m), length, float(rng.integers(1, 40)), known,
                     f"a{i:04d}"))
    return pl.DataFrame(rows, orient="row", schema={
        "cik": pl.Int64, "concept": pl.String, "period_end": pl.Date, "qtrs": pl.Int8, "value": pl.Float64,
        "known_at": pl.Datetime("us"), "adsh": pl.String})


def slow_ttm(known, m, stock):
    get = lambda a, q: known.get((a, q))  # noqa: E731
    if stock:
        return get(m, 0)
    if get(m, 4) is not None:
        return get(m, 4)
    for q in (3, 2, 1):
        parts = get(m - 3 * q, 4), get(m, q), get(m - 12, q)
        if None not in parts:
            return parts[0] + parts[1] - parts[2]
    parts = [get(m - k, 1) for k in (0, 3, 6, 9)]
    return None if None in parts else sum(parts)


def slow(facts, cik, concept, when):
    now = as_of(facts.filter((pl.col("cik") == cik) & (pl.col("concept") == concept)), when)
    known = {(r["period_end"].year * 12 + r["period_end"].month - 1, r["qtrs"]): r["value"] for r in now.to_dicts()}
    for m in sorted({m for m, _ in known}, reverse=True):
        value = slow_ttm(known, m, concept == "assets")
        if value is not None:
            return value, slow_ttm(known, m - 12, concept == "assets")
    return None, None


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 10**6))
def test_matches_the_definition(seed):
    facts = random_facts(seed)
    events = derive.events(facts)
    times = [datetime(2014, 3, 1) + timedelta(days=17 * k, hours=1) for k in range(55)]
    decisions = pl.Series(times).cast(pl.Datetime("us")).to_physical().to_numpy()
    for concept in ("net_income", "assets"):
        now = asof.panel(events, concept, np.array([1, 2]), decisions, max_age_days=FAR)
        before = asof.panel(events, concept, np.array([1, 2]), decisions, "prior", max_age_days=FAR)
        assert not now.leaks(decisions).any() and not before.leaks(decisions).any()
        for d, when in enumerate(times):
            for c in (0, 1):
                value, prior = slow(facts, c + 1, concept, when)
                np.testing.assert_equal(now.values[d, c], np.nan if value is None else value)
                np.testing.assert_equal(before.values[d, c], np.nan if prior is None else prior)


def test_fourth_quarter_comes_from_the_annual_report():
    rows = [("2014-12-31", 4, 100.0, "2015-02-20"), ("2014-03-31", 1, 20.0, "2014-05-01"),
            ("2015-03-31", 1, 30.0, "2015-05-01")]
    facts = pl.DataFrame({"cik": 1, "concept": "net_income", "period_end": [r[0] for r in rows],
                          "qtrs": [r[1] for r in rows], "value": [r[2] for r in rows], "known_at": [r[3] for r in rows],
                          "adsh": ["a", "b", "c"]}).with_columns(
        pl.col("period_end").str.to_date(), pl.col("known_at").str.to_datetime(time_unit="us"))
    e = derive.events(facts)
    assert e["value"].to_list() == [100.0, 110.0]       # 100 + 30 - 20


@pytest.mark.parametrize("late", [0, 1, 2])
def test_a_sum_is_as_late_as_its_latest_part(late):
    known = [datetime(2015, 6, 1)] * 3
    known[late] = datetime(2016, 1, 1)
    facts = pl.DataFrame({
        "cik": 1, "concept": "net_income", "period_end": [month_end(2014 * 12 + 11), month_end(2014 * 12 + 2),
                                                          month_end(2015 * 12 + 2)],
        "qtrs": [4, 1, 1], "value": [100.0, 20.0, 30.0], "known_at": known, "adsh": ["a", "b", "c"]}).with_columns(
        pl.lit(datetime(2015, 4, 1)).cast(pl.Datetime("us")).alias("use_at"),
        pl.col("known_at").cast(pl.Datetime("us")))
    e = derive.events(facts)
    assert e["value"].to_list() == [110.0]
    assert e["value_known"].cast(pl.Datetime("us")).to_list() == [datetime(2016, 1, 1)]


def test_a_number_that_only_seems_older_keeps_its_true_time():
    """use_at says when we use it; known_at must still say when it was public."""
    facts = random_facts(5).with_columns((pl.col("known_at") - pl.duration(days=30)).alias("use_at"))
    e = derive.events(facts)
    newest = e.select(pl.max_horizontal("value_known", "prior_known")).to_series()
    assert (newest > e["use_at"].to_physical()).all()


def test_old_numbers_expire():
    facts = random_facts(1)
    late = np.array([pl.Series([datetime(2030, 1, 1)]).cast(pl.Datetime("us")).to_physical()[0]])
    assert np.isnan(asof.panel(derive.events(facts), "assets", np.array([1, 2]), late).values).all()


def test_sql_and_polars_agree(tmp_path):
    facts = random_facts(9, 200)
    for name in ("facts", "filings"):
        (tmp_path / name).mkdir()
        facts.write_parquet(tmp_path / name / "all.parquet")
    exactly = str(facts["known_at"][50])        # published at that very moment: already visible
    for when in ("2014-06-01 01:00", "2015-06-01 02:00", "2017-01-01 00:00", exactly):
        got = Store(tmp_path).sql(f"SELECT * FROM facts_asof(TIMESTAMP '{when}')").sort(KEY)
        want = as_of(facts, datetime.fromisoformat(when))
        assert got.select(want.columns).rows() == want.rows()


def test_revisions_lists_only_changed_numbers():
    facts = random_facts(9, 200)
    r = revisions(facts)
    assert r.height > 0 and (r["first"] != r["last"]).all() and (r["first_known"] <= r["last_known"]).all()


def test_no_facts_is_an_error():
    with pytest.raises(ValueError, match="no facts"):
        derive.events(random_facts(0).head(0))
