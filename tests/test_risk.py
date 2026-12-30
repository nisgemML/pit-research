import numpy as np
import pytest

from pit import Panel, risk


def decided(values):
    return Panel(values, np.zeros(values.shape, np.int64)).decide(np.zeros(len(values), np.int64))


@pytest.fixture(scope="module")
def world():
    """Returns built from known factors, so the model has something true to find."""
    rng = np.random.default_rng(0)
    days, n = 700, 120
    rows = np.arange(0, days, 5)
    size = np.repeat(rng.uniform(-.5, .5, (1, n)), len(rows), 0)
    f = np.column_stack([rng.normal(0, .01, days), rng.normal(0, .02, days)])
    own = rng.uniform(.01, .03, n)
    ret = f[:, :1] + f[:, 1:] * size[0] + rng.normal(size=(days, n)) * own
    return risk.fit({"size": decided(size)}, rows, ret), ret, f, own


def test_finds_the_factor_returns(world):
    model, _, f, _ = world
    assert np.isnan(model.factor_returns[0]).all()              # nothing was decided before day 0
    assert np.corrcoef(model.factor_returns[1:, 1], f[1:, 1])[0, 1] > .9


def test_returns_are_explained_by_the_exposures_of_an_earlier_day():
    values = np.random.default_rng(0).uniform(-.5, .5, (3, 40))
    model = risk.fit({"size": decided(values)}, np.array([0, 5, 10]), np.zeros((12, 40)))
    assert model.row_of_day.tolist() == [-1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2]


def test_stocks_outside_the_universe_do_not_move_the_market():
    rng = np.random.default_rng(0)
    size, ret = rng.uniform(-.5, .5, (1, 80)), np.full((3, 80), .01)
    size[0, 40:], ret[:, 40:] = np.nan, -.5
    model = risk.fit({"size": decided(size)}, np.array([0]), ret)
    np.testing.assert_allclose(model.factor_returns[1:, 0], .01)


def test_inverse_matches_the_dense_one(world):
    model, *_ = world
    X, F, D = model.covariance(600)
    b = np.random.default_rng(1).normal(size=(120, 3))
    np.testing.assert_allclose(risk.solve(X, F, D, b), np.linalg.solve(X @ F @ X.T + np.diag(D), b), rtol=1e-8)


def test_inverse_with_a_factor_that_never_moves():
    X, D = np.random.default_rng(0).normal(size=(20, 2)), np.ones(20)
    F = np.diag([1.0, 0.0])
    b = np.ones((20, 1))
    np.testing.assert_allclose(risk.solve(X, F, D, b), np.linalg.solve(X @ F @ X.T + np.eye(20), b))


def test_minimum_risk_portfolio_is_neutral_and_cannot_be_improved(world):
    model, *_ = world
    X, F, D = model.covariance(600)
    rng = np.random.default_rng(2)
    alpha = rng.normal(size=120)
    w = risk.min_risk(alpha, X, F, D, X)
    np.testing.assert_allclose(X.T @ w, 0, atol=1e-10)
    np.testing.assert_allclose(np.abs(w).sum(), 2)
    V = X @ F @ X.T + np.diag(D)
    best = alpha @ w / np.sqrt(w @ V @ w)
    for _ in range(200):
        nudge = rng.normal(size=120) * .01
        nudge -= X @ np.linalg.lstsq(X, nudge, rcond=None)[0]   # stay neutral
        other = w + nudge
        assert alpha @ other / np.sqrt(other @ V @ other) <= best + 1e-12


def test_forecast_risk_is_the_risk_that_happens(world):
    """Bias statistic: return divided by forecast risk should have a standard deviation near 1."""
    model, ret, *_ = world
    rng = np.random.default_rng(3)
    portfolios = rng.normal(size=(40, 120))
    z = []
    for d in range(200, 698):
        X, F, D = model.covariance(d)
        e = portfolios @ X
        z.append(portfolios @ ret[d + 1] / np.sqrt(((e @ F) * e).sum(1) + portfolios**2 @ D))
    assert .93 < np.std(z) < 1.07


def test_covariance_uses_nothing_after_its_day(world):
    model, ret, *_ = world
    f, e = model.factor_returns.copy(), model.residuals.copy()
    f[401:], e[401:] = 99, 99
    changed = risk.FactorModel(model.names, model.exposures, model.row_of_day, f, e)
    for a, b in zip(model.covariance(400), changed.covariance(400), strict=True):
        np.testing.assert_array_equal(a, b)


def test_attribution_adds_up(world):
    model, ret, *_ = world
    held = np.random.default_rng(4).normal(size=ret.shape)
    parts, rest = risk.attribute(model, held, ret)
    np.testing.assert_allclose(parts.sum(1)[1:] + rest[1:], (held[:-1] * ret[1:]).sum(1))


def test_too_little_history_is_an_error(world):
    with pytest.raises(ValueError, match="need 60"):
        world[0].covariance(20)
