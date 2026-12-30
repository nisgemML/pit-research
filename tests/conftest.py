import numpy as np
import pytest

from pit import pipeline, synthetic
from pit.panel import Panel

DAY = 86_400_000_000


@pytest.fixture(scope="session")
def decisions():
    return np.arange(250, dtype=np.int64) * DAY + 16 * 3_600_000_000


@pytest.fixture(scope="session")
def inputs(decisions):
    """Prices known at the decision, and an accounting number that changes every 60 days or so."""
    rng = np.random.default_rng(1)
    shape = (len(decisions), 12)
    price = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, shape), axis=0))
    price[rng.random(shape) < 0.02] = np.nan
    sales, known = np.full(shape, np.nan), np.full(shape, np.iinfo(np.int64).min)
    for c in range(shape[1]):
        for d in range(int(rng.integers(1, 30)), len(decisions), 60):
            sales[d:, c], known[d:, c] = rng.lognormal(3, 1), decisions[d] - rng.integers(0, 20) * 3_600_000_000
    return {"price": Panel(price, np.broadcast_to(decisions[:, None], shape)), "sales": Panel(sales, known)}


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    """A small synthetic market, loaded through the real pipeline."""
    root = tmp_path_factory.mktemp("demo")
    synthetic.make(root, companies=60, years=3, seed=3)
    config = {**pipeline.study.CONFIG, "first_quarter": "2011q1", "last_quarter": "2015q4", "start": "2012-01-01",
              "end": "2015-12-31", "prices": "wiki"}
    graph = pipeline.build(root, config)
    graph.run(["prices"], log=lambda _: None)
    facts, market = pipeline._load(graph.path("facts"), graph.path("prices"), config)
    return root, config, graph, facts, market
