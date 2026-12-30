"""The whole system on a market whose truth is known."""
from datetime import date, datetime

import numpy as np
import polars as pl
import pytest

from pit import LeakError, cli, pipeline, study, synthetic
from pit.backtest import YEAR


@pytest.fixture(scope="module")
def many(tmp_path_factory):
    """Composite return before costs over several markets, without and with something to find."""
    out = {}
    for drift in (0.0, 0.06):
        rows = []
        for seed in range(6):
            root = tmp_path_factory.mktemp("m")
            synthetic.make(root, companies=120, years=4, seed=100 + seed, drift=drift)
            config = {**study.CONFIG, "first_quarter": "2011q1", "last_quarter": "2016q3", "start": "2012-01-01",
                      "end": "2016-12-31", "prices": "wiki"}
            graph = pipeline.build(root, config)
            graph.run(["prices"], log=lambda _: None)
            data = pipeline._load(graph.path("facts"), graph.path("prices"), config)
            rows.append([sum(study.evaluate(v, *data, config)[0].filter(pl.col("factor") == "composite")
                             .select("annual_return", "annual_cost").row(0)) for v in ("honest", "naive")])
        out[drift] = np.array(rows)
    return out


def t(x):
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def test_honest_finds_nothing_where_there_is_nothing(many):
    honest = many[0.0][:, 0]
    assert abs(honest.mean()) < 0.03 and abs(t(honest)) < 3


def test_naive_finds_a_profit_that_does_not_exist(many):
    extra = many[0.0][:, 1] - many[0.0][:, 0]
    assert extra.mean() > 0.05 and t(extra) > 5


def test_honest_finds_a_profit_that_does_exist(many):
    assert many[0.06][:, 0].mean() > 0.04 and t(many[0.06][:, 0]) > 3


def test_only_the_honest_version_passes_the_gate(demo):
    _, config, _, facts, market = demo
    rows = study.decision_rows(market, config["every"])
    for name in study.VERSIONS:
        f = study.factors(study.inputs(study.version(facts, name), market, rows), config["top"], config["min_price"])
        if name == "honest":
            for panel in f.values():
                panel.decide(market.decisions[rows])
        else:
            with pytest.raises(LeakError):
                f["composite"].decide(market.decisions[rows])


def test_replay(demo):
    _, config, _, facts, market = demo
    assert all(r["different"] == 0 and r["values"] > 0 for r in study.replay(facts, market, config, checks=12))
    assert any(r["different"] > 0 for r in study.replay(facts, market, config, name="naive"))


def test_share_of_companies_using_the_future(demo):
    """Counted company by company: a single late one must not make it 100%."""
    _, config, _, facts, market = demo
    share = {v: study.evaluate(v, facts, market, config)[0].filter(pl.col("factor") == "composite")["leaking_values"][0]
             for v in ("honest", "restated", "naive")}
    assert share["honest"] == 0 and 0 < share["restated"] < 0.2 and 0.2 < share["naive"] < 0.8


def test_a_restated_number_is_not_visible_before_its_restatement(demo):
    _, _, _, facts, _ = demo
    restated = study.version(facts, "restated")
    late = restated.filter(pl.col("known_at") > pl.col("use_at"))
    assert late.height > 0 and set(late["concept"]) == {"net_income"}       # the only line the generator corrects
    honest = study.version(facts, "honest")
    assert honest.filter(pl.col("known_at") != pl.col("use_at")).height == 0


def test_market_value_does_not_jump_on_a_split(demo):
    """Shares times price moves with the stock's return, before, on and after a split."""
    _, config, _, facts, market = demo
    rows = np.arange(len(market.dates))
    cap = study.market_cap(study.inputs(study.version(facts, "honest"), market, rows)).values
    split = np.flatnonzero((np.diff(market.splits.values, axis=0) > 0).any(0))
    assert len(split) >= 3
    change = cap[1:, split] / cap[:-1, split] - 1
    ok = np.isfinite(change)
    np.testing.assert_allclose(change[ok], market.ret.values[1:, split][ok], atol=1e-9)


def test_delay_is_not_confused_by_the_share_count_on_the_cover():
    """Quarter to 31 March, filed on 10 May, with a cover share count dated 30 April."""
    facts = pl.DataFrame({"cik": 1, "concept": ["net_income", "net_income", "shares"], "qtrs": [1, 1, 0], "value": 1.0,
                          "period_end": [date(2020, 3, 31), date(2019, 3, 31), date(2020, 4, 30)],
                          "known_at": datetime(2020, 5, 10), "adsh": "a"}).with_columns(
        pl.col("known_at").cast(pl.Datetime("us")))
    delay = study.data_audit(facts)["delay"]
    assert delay["filings"].to_list() == [1] and delay["p50"].to_list() == [40.0]


def test_compare_measures_a_known_difference():
    dates = np.arange(500)
    noise = np.random.default_rng(0).normal(0, .001, 500)
    daily = {v: pl.DataFrame({"date": dates, "f": noise + (.0004 if v == "naive" else 0)}) for v in study.VERSIONS}
    c = study.compare(daily)
    naive = c.filter(pl.col("version") == "naive").row(0, named=True)
    assert naive["extra_return"] == pytest.approx(.0004 * YEAR) and naive["low"] == pytest.approx(naive["high"])


def test_same_input_same_bytes(tmp_path):
    for name in ("a", "b"):
        synthetic.make(tmp_path / name, companies=8, years=2, seed=5)
    files = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*.*"))
    assert len(files) > 5
    assert all((tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes() for f in files)


def test_demo_command_writes_a_report(tmp_path, capsys):
    assert cli.main(["--data", str(tmp_path), "--workers", "1", "demo", "--companies", "60"]) == 0
    text = (tmp_path / "demo" / "docs" / "results.md").read_text()
    assert "## The main number" in text and "nan" not in text
    assert (tmp_path / "demo" / "docs" / "growth.png").stat().st_size > 10_000
    capsys.readouterr()
    cli.main(["--data", str(tmp_path), "demo", "--companies", "60"])
    assert "run-honest" not in capsys.readouterr().out          # nothing changed, so nothing ran again


def test_settings_are_checked(tmp_path):
    (tmp_path / "s.toml").write_text('evry = 5\n')
    with pytest.raises(ValueError, match="evry"):
        pipeline.settings(tmp_path / "s.toml")
