"""Planted leaks. Every one must be caught; honest features must raise no alarm.

There are two defences. The gate reads the time carried by each cell. The scramble
audit reruns the feature on a changed future. Leaks written with Panel operations
must be caught by both. Leaks written in raw NumPy with a false time stamp get past
the gate by design, and the audit must catch them.
"""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pit import LeakError, Panel, Signal, audit
from tests.conftest import DAY

NAMES = ["price", "sales"]
DAYS = [3, 5, 8, 12, 16, 20, 24, 28, *range(33, 240, 9)]
# Two combinations read the future but leave no trace of it: dividing a whole table by one
# number and then ranking, and the spread of a gap filled with one constant. The gate cannot
# know this and refuses; the audit looks at the output and is right to pass them.
HARMLESS = {("full-sample min-max", "rank", "price"), ("full-sample min-max", "rank", "sales"),
            ("backfill", "std", "sales")}


def gate_catches(panel, decisions):
    try:
        panel.decide(decisions)
        return False
    except LeakError:
        return True


# -- leaks made with Panel operations ------------------------------------------
def _bfill(v):
    out = v.copy()
    for d in range(len(v) - 2, -1, -1):
        out[d] = np.where(np.isnan(out[d]), out[d + 1], out[d])
    return out


AFTER = {
    "as is": lambda x: x, "rank": lambda x: x.rank(), "demean": lambda x: x.demean(),
    "mean": lambda x: x.rolling_mean(5, 1), "std": lambda x: x.rolling_std(5, 2),
    "log": lambda x: (x.abs() + 1.0).log(), "scaled": lambda x: 3.0 * x - 1.0,
    "filled": lambda x: x.fill(0.0),
}
BEFORE = {
    **{f"lag -{n}": (lambda x, n=n: x.lag(-n)) for n in (1, 2, 5, 21, 60)},
    **{f"return over next {n}": (lambda x, n=n: x.lag(-n) / x - 1.0) for n in (1, 5, 21)},
    "full-sample z-score": lambda x: x.apply(lambda v: (v - np.nanmean(v, 0)) / np.nanstd(v, 0), reads="all"),
    "full-sample min-max": lambda x: x.apply(lambda v: v / np.nanmax(v), reads="all"),
    "backfill": lambda x: x.apply(_bfill, reads="all"),
    "mask by the future": lambda x: x.where(x.lag(-5) - x),
    "mask by the future, then fill": lambda x: (x * 0.0 + 1.0).where(x.lag(-21) - x).fill(0.0),
}


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("after", AFTER)
@pytest.mark.parametrize("before", BEFORE)
def test_panel_leaks_are_caught_twice(inputs, decisions, before, after, name):
    def feature(p):
        return AFTER[after](BEFORE[before](p[name]))
    assert gate_catches(feature(inputs), decisions)
    found = audit.scramble(feature, inputs, decisions, DAYS)
    assert bool(found) == ((before, after, name) not in HARMLESS)


# -- the same mistakes in raw NumPy, with a time stamp that lies -----------------
def _shift(v, n):
    out = np.full(v.shape, np.nan)
    out[:-n] = v[n:]
    return out


def _centred(v, n):
    return np.stack([np.nanmean(v[max(0, d - n): d + n + 1], axis=0) for d in range(len(v))])


FORGED = {
    **{f"shift {n}": (lambda v, n=n: _shift(v, n)) for n in (1, 2, 5, 21, 60)},
    **{f"centred window {n}": (lambda v, n=n: _centred(v, n)) for n in (1, 5, 21)},
    "z-score": lambda v: (v - np.nanmean(v, 0)) / np.nanstd(v, 0),
    "min-max": lambda v: (v - np.nanmin(v, 0)) / (np.nanmax(v, 0) - np.nanmin(v, 0)),
    "divide by last": lambda v: v / v[-1],
    "clip at full-sample quantiles": lambda v: np.clip(v, *np.nanquantile(v, [0.2, 0.8])),
    "rank over all days": lambda v: np.argsort(np.argsort(np.nan_to_num(v), axis=0), axis=0).astype(float),
    "de-trended": lambda v: v - np.linspace(0, 1, len(v))[:, None] * (np.nan_to_num(v[-1]) - np.nan_to_num(v[0])),
    "first principal component": lambda v: v * np.linalg.svd(np.nan_to_num(v), full_matrices=False)[2][0],
}


@pytest.mark.filterwarnings("ignore:Mean of empty")
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("rank", [False, True])
@pytest.mark.parametrize("trick", FORGED)
def test_forged_time_stamps_are_caught_by_the_audit(inputs, decisions, trick, rank, name):
    def feature(p):
        x = Panel(FORGED[trick](p[name].values.copy()), p[name].known)
        return x.rank() if rank else x
    assert audit.scramble(feature, inputs, decisions, DAYS)


@pytest.mark.filterwarnings("ignore:Mean of empty")
@pytest.mark.parametrize("claim", ["cell", "row", "past"])
@pytest.mark.parametrize("trick", FORGED)
def test_a_false_claim_in_apply_is_caught(inputs, decisions, trick, claim):
    assert audit.scramble(lambda p: p["price"].apply(FORGED[trick], reads=claim), inputs, decisions, DAYS)


# -- honest features ------------------------------------------------------------
HONEST = {
    **{f"lag {n}": (lambda x, n=n: x.lag(n)) for n in (0, 1, 21)},
    **{f"mean {n}": (lambda x, n=n: x.rolling_mean(n, 1)) for n in (1, 5, 60)},
    **{f"std {n}": (lambda x, n=n: x.rolling_std(n, 2)) for n in (5, 60)},
    "momentum": lambda x: x.lag(5) / x.lag(60) - 1.0,
    "masked": lambda x: x.where(x - x.lag(1)).fill(0.0),
    "expanding mean": lambda x: x.apply(
        lambda v: np.nancumsum(v, 0) / np.maximum(np.cumsum(~np.isnan(v), 0), 1), "past"),
    "row winsorised": lambda x: x.apply(
        lambda v: np.clip(v, *np.nanquantile(v, [.1, .9], axis=1, keepdims=True)), "row"),
}


@pytest.mark.filterwarnings("ignore:All-NaN")
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("after", AFTER)
@pytest.mark.parametrize("honest", HONEST)
def test_honest_features_raise_no_alarm(inputs, decisions, honest, after, name):
    def feature(p):
        return AFTER[after](HONEST[honest](p[name]))
    assert isinstance(feature(inputs).decide(decisions), Signal)
    assert audit.scramble(feature, inputs, decisions, range(5, 240, 25)) == []


# -- random formulas ---------------------------------------------------------------
leaf = st.just(("price",))
tree = st.recursive(leaf, lambda sub: st.one_of(
    st.tuples(st.just("lag"), st.integers(-6, 6), sub),
    st.tuples(st.just("roll"), st.integers(1, 9), sub),
    st.tuples(st.sampled_from(["rank", "demean", "log"]), sub),
    st.tuples(st.sampled_from(["+", "*", "where"]), sub, sub)), max_leaves=6)


def build(t, p):
    op, *rest = t
    if op == "price":
        return p["price"]
    if op == "lag":
        return build(rest[1], p).lag(rest[0])
    if op == "roll":
        return build(rest[1], p).rolling_mean(rest[0], 1)
    x = build(rest[0], p)
    if op in ("rank", "demean"):
        return getattr(x, op)()
    if op == "log":
        return x.abs().log()
    y = build(rest[1], p)
    return x + y if op == "+" else x * y if op == "*" else x.where(y)


def reach(t):
    """How many days into the future the formula looks. Known from its shape alone."""
    op, *rest = t
    if op == "price":
        return 0
    if op == "lag":
        return reach(rest[1]) - rest[0]
    if op == "roll":
        return reach(rest[1])
    return max(reach(r) for r in rest)


@settings(max_examples=400, deadline=None)
@given(tree)
def test_the_gate_is_exact_on_random_formulas(t):
    """It refuses a formula if and only if the formula looks ahead: no miss, no false alarm."""
    days = np.arange(60, dtype=np.int64) * DAY
    values = np.random.default_rng(0).lognormal(3, 0.5, (60, 4))
    p = {"price": Panel(values, np.broadcast_to(days[:, None], values.shape))}
    assert gate_catches(build(t, p), days) == (reach(t) > 0)
    if reach(t) <= 0:
        assert audit.scramble(lambda q: build(t, q), p, days) == []


# -- the gate cannot be walked around ------------------------------------------------
def test_a_signal_cannot_be_made_by_hand(inputs, decisions):
    with pytest.raises(TypeError):
        Signal(inputs["price"].values, decisions)


def test_panels_cannot_be_edited(inputs):
    with pytest.raises(ValueError):
        inputs["price"].values[0, 0] = 1.0
    with pytest.raises(ValueError):
        inputs["price"].known[0, 0] = 1


def test_a_panel_does_not_change_when_its_source_does():
    values, known = np.ones((2, 2)), np.zeros((2, 2), np.int64)
    p = Panel(values, known)
    values[0, 0] = known[0, 0] = 9
    assert p.values[0, 0] == 1 and p.known[0, 0] == 0


def test_exactly_at_the_decision_is_allowed_and_a_microsecond_later_is_not():
    now = np.array([1000], np.int64)
    Panel(np.ones((1, 1)), np.array([[1000]])).decide(now)
    with pytest.raises(LeakError, match="1 of 1"):
        Panel(np.ones((1, 1)), np.array([[1001]])).decide(now)
