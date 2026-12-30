import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pit import Panel, backtest


def signal(values):
    values = np.asarray(values, float)
    return Panel(values, np.zeros(values.shape, np.int64)).decide(np.zeros(len(values), np.int64))


def test_a_trade_worked_out_by_hand():
    """Decide on day 0, trade at the close of day 1, earn from day 2."""
    ret = np.array([[.5, .5], [.5, .5], [.10, -.10], [.0, .10]])
    r = backtest.run(signal([[1.0, 0.0]]), np.array([0]), ret, tranches=1, fraction=0.5, cost_bps=100)
    # Day 1: buy $1 and short $1, cost 2 x 1%. Day 2: +10% and +10%. Day 3: short is now $0.90, loses 10% of it.
    np.testing.assert_allclose(r.returns, [0, -.02, .20, -.09])
    np.testing.assert_allclose(r.holdings[2], [1.1, -0.9])


def test_todays_close_cannot_be_traded_on():
    with pytest.raises(ValueError, match="delay"):
        backtest.run(signal([[1.0, 0.0]]), np.array([0]), np.zeros((3, 2)), delay=0)


def test_only_a_checked_signal_is_accepted():
    with pytest.raises(TypeError, match="decide"):
        backtest.run(Panel(np.zeros((1, 2)), np.zeros((1, 2), np.int64)), np.array([0]), np.zeros((3, 2)))


def test_a_company_that_stops_trading_is_closed_at_its_last_price():
    ret = np.array([[0, 0], [0, 0], [.1, 0], [np.nan, 0], [.5, 0]])
    r = backtest.run(signal([[1.0, 0.0]]), np.array([0]), ret, tranches=1, fraction=0.5, cost_bps=0)
    np.testing.assert_allclose(r.returns, [0, 0, .1, 0, 0])


def slow_run(values, rows, ret, tranches, fraction, cost, delay):
    """The same rules, written the obvious way."""
    names, held, out, picks = range(ret.shape[1]), {}, [], []
    plan = {}
    for i, d in enumerate(rows):
        ok = sorted((values[i][c], c) for c in names if not np.isnan(values[i][c]))
        n = int(len(ok) * fraction)
        w = {c: 0.0 for c in names}
        for k in range(n):
            w[ok[k][1]] -= 1 / n
            w[ok[-1 - k][1]] += 1 / n
        picks.append(w if n else None)
        recent = [p for p in picks[-tranches:] if p]
        if recent:
            plan[d + delay] = {c: sum(p[c] for p in recent) / len(recent) for c in names}
    for d in range(len(ret)):
        pnl = 0.0
        for c in list(held):
            if np.isnan(ret[d][c]):
                del held[c]
            else:
                pnl += held[c] * ret[d][c]
                held[c] *= 1 + ret[d][c]
        if d in plan:
            goal = {c: w for c, w in plan[d].items() if w and not np.isnan(ret[d][c])}
            pnl -= cost * sum(abs(goal.get(c, 0) - held.get(c, 0)) for c in set(goal) | set(held))
            held = goal
        out.append(pnl)
    return out


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 10**6), st.integers(1, 4), st.integers(1, 3))
def test_matches_a_slow_version(seed, tranches, delay):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, .02, (60, 9))
    ret[rng.random(ret.shape) < .05] = np.nan
    rows = np.arange(0, 60, 5)
    values = rng.normal(size=(12, 9))
    values[rng.random(values.shape) < .2] = np.nan
    fast = backtest.run(signal(values), rows, ret, tranches, .3, 10, delay).returns
    np.testing.assert_allclose(fast, slow_run(values, rows, ret, tranches, .3, 1e-3, delay), atol=1e-14)


def test_information_coefficient_of_a_perfect_signal():
    ret = np.random.default_rng(0).normal(0, .01, (100, 30))
    growth = np.cumsum(np.log1p(ret), 0)
    rows = np.arange(0, 60, 5)
    perfect = signal([growth[d + 21] - growth[d + 1] for d in rows])
    ic = backtest.information_coefficient(perfect, rows, ret, horizon=20)
    np.testing.assert_allclose(ic, 1.0)
    assert len(ic) == 3         # windows do not overlap


def test_bootstrap_interval_covers_the_truth_about_as_often_as_it_says():
    rng = np.random.default_rng(0)
    hits = 0
    for i in range(300):
        noise = rng.normal(size=1010)
        x = 0.01 + np.convolve(noise, np.ones(10) / 10, "valid")        # correlated over ten days
        _, lo, hi = backtest.bootstrap_mean(x, draws=500, seed=i)
        hits += lo <= 0.01 * backtest.YEAR <= hi
    assert 0.88 <= hits / 300 <= 0.98


def test_a_naive_interval_would_be_too_narrow():
    x = np.convolve(np.random.default_rng(1).normal(size=2020), np.ones(20) / 20, "valid")
    _, lo, hi = backtest.bootstrap_mean(x)
    _, lo1, hi1 = backtest.bootstrap_mean(x, block=1)
    assert hi - lo > 2.5 * (hi1 - lo1)
