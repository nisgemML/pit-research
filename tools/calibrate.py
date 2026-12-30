"""Does the honest backtest find nothing when there is nothing, and something when there is something?

    python tools/calibrate.py [markets]

Makes synthetic markets of both kinds, runs the honest and the naive version on each,
and prints the average return before costs with its t-statistic across markets.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from pit import pipeline, study, synthetic

CONFIG = {**study.CONFIG, "first_quarter": "2011q1", "last_quarter": "2017q3", "start": "2012-01-01",
          "end": "2017-12-31", "prices": "wiki"}


def one(seed: int, drift: float) -> tuple[list[str], np.ndarray]:
    root = Path(tempfile.mkdtemp())
    synthetic.make(root, companies=200, seed=seed, drift=drift)
    graph = pipeline.build(root, CONFIG)
    graph.run(["prices"], log=lambda _: None)
    data = pipeline._load(graph.path("facts"), graph.path("prices"), CONFIG)
    tables = [study.evaluate(v, *data, CONFIG)[0] for v in ("honest", "naive")]
    shutil.rmtree(root)
    return tables[0]["factor"].to_list(), np.array([t["annual_return"] + t["annual_cost"] for t in tables])


def main(markets: int) -> None:
    for drift, title in ((0.0, "Nothing to find"), (0.06, "Real drift after each filing")):
        runs = [one(seed, drift) for seed in range(1, markets + 1)]
        x = np.stack([r for _, r in runs])                      # [market, version, factor]
        mean, t = x.mean(0), x.mean(0) / (x.std(0, ddof=1) / np.sqrt(markets))
        print(f"\n{title}: {markets} markets of 200 companies and 6 years\n")
        print("| factor | honest | t | naive | t |\n| --- | ---: | ---: | ---: | ---: |")
        for j, name in enumerate(runs[0][0]):
            print(f"| {name} | {mean[0, j]:+.1%} | {t[0, j]:.1f} | {mean[1, j]:+.1%} | {t[1, j]:.1f} |")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
