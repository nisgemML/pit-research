import numpy as np
import pandas as pd
import pytest

from pit import Panel


def table(seed=0, shape=(120, 7), gaps=0.1):
    rng = np.random.default_rng(seed)
    v = rng.normal(100, 5, shape)
    v[rng.random(shape) < gaps] = np.nan
    return Panel(v, np.arange(np.prod(shape)).reshape(shape))


@pytest.mark.parametrize("days,need", [(1, 1), (5, 1), (5, 5), (60, 40), (500, 2)])
def test_rolling_matches_pandas(days, need):
    p = table()
    df = pd.DataFrame(p.values)
    np.testing.assert_allclose(p.rolling_mean(days, need).values, df.rolling(days, min_periods=need).mean(), rtol=1e-12)
    if days > 1:
        np.testing.assert_allclose(p.rolling_std(days, max(need, 2)).values,
                                   df.rolling(days, min_periods=max(need, 2)).std(), rtol=1e-8)


def test_rolling_carries_the_latest_time_in_the_window():
    p = table()
    p = Panel(p.values, np.random.default_rng(1).integers(0, 10**6, p.values.shape))
    for days in (1, 2, 3, 7, 64, 200):
        brute = np.stack([p.known[max(0, d - days + 1): d + 1].max(0) for d in range(120)])
        np.testing.assert_array_equal(p.rolling_mean(days, 1).known, brute)


def test_rank_matches_pandas_with_ties():
    v = np.round(table().values / 5)
    ours = Panel(v, np.zeros(v.shape, np.int64)).rank().values
    n = (~np.isnan(v)).sum(1, keepdims=True)
    np.testing.assert_allclose(ours, (pd.DataFrame(v).rank(axis=1) - 1) / (n - 1) - 0.5)


def test_demean_by_group():
    p = table(gaps=0.3)
    groups = np.array([0, 0, 0, 1, 1, 2, 2])
    x = p.demean(groups).values
    for g in range(3):
        rows = ~np.isnan(x[:, groups == g]).all(1)
        np.testing.assert_allclose(np.nansum(x[rows][:, groups == g], 1), 0, atol=1e-9)


def test_infinity_is_missing_not_a_number():
    p = Panel(np.array([[1.0, 0.0]]), np.zeros((1, 2), np.int64))
    assert np.isnan((p / 0.0).values).all() and np.isnan(p.log().values[0, 1])


def one_late_cell(value=5.0):
    """Three days by three companies. Only day 1, company 1 is public late (at time 99)."""
    values, known = np.arange(9.0).reshape(3, 3), np.zeros((3, 3), np.int64)
    values[1, 1], known[1, 1] = value, 99
    return Panel(values, known)


L, _ = 99, 0


@pytest.mark.parametrize("operation,expected", [
    (lambda p: p * 2.0, [[_, _, _], [_, L, _], [_, _, _]]),
    (lambda p: p.fill(0.0), [[_, _, _], [_, L, _], [_, _, _]]),
    (lambda p: p.rank(), [[_, _, _], [L, L, L], [_, _, _]]),
    (lambda p: p.demean(), [[_, _, _], [L, L, L], [_, _, _]]),
    (lambda p: p.lag(1), [[None] * 3, [_, _, _], [_, L, _]]),
    (lambda p: p.rolling_mean(2, 1), [[_, _, _], [_, L, _], [_, L, _]]),
    (lambda p: p.apply(np.copy, "cell"), [[_, _, _], [_, L, _], [_, _, _]]),
    (lambda p: p.apply(np.copy, "row"), [[_, _, _], [L, L, L], [_, _, _]]),
    (lambda p: p.apply(np.copy, "past"), [[_, _, _], [L, L, L], [L, L, L]]),
    (lambda p: p.apply(np.copy, "all"), [[L] * 3] * 3),
])
@pytest.mark.parametrize("value", [5.0, np.nan])
def test_exactly_the_cells_that_used_a_late_number_are_late(operation, expected, value):
    """Also when the late thing we learned is that a number is missing."""
    known = operation(one_late_cell(value)).known
    never = np.iinfo(np.int64).min
    np.testing.assert_array_equal(known, [[never if x is None else x for x in row] for row in expected])


def test_shapes_must_agree():
    with pytest.raises(ValueError, match="shapes"):
        Panel(np.ones((2, 2)), np.ones((2, 3), np.int64))
