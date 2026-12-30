"""A second, independent leak check that trusts nothing the panel says.

`Panel.decide` believes the known-times it is given. Code that drops to raw NumPy
can get those wrong. So: pick a day, replace everything published after that day's
decision by noise, and run the whole calculation again. If any output on or before
that day changes, it depended on the future.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from pit.panel import Panel

Build = Callable[[Mapping[str, Panel]], Panel]


def _corrupt(p: Panel, cutoff: int, rng: np.random.Generator) -> Panel:
    late = p.known > cutoff
    noise = rng.normal(size=p.values.shape) * (np.nanstd(p.values) + 1.0) + rng.normal() * 3.0
    values = np.where(late, noise, p.values)
    values[late & (rng.random(p.values.shape) < 0.2)] = np.nan
    return Panel(values, p.known)


def scramble(build: Build, inputs: Mapping[str, Panel], decisions: np.ndarray, days: Sequence[int] | None = None,
             seed: int = 0) -> list[int]:
    """Days whose output changed when their future was scrambled. Empty means no leak found."""
    rng = np.random.default_rng(seed)
    n = len(decisions)
    if days is None:
        days = np.unique(np.linspace(n // 5, max(n - 2, 0), 6).astype(int)).tolist()
    clean = build(inputs).values
    caught = []
    for d in days:
        again = build({k: _corrupt(p, int(decisions[d]), rng) for k, p in inputs.items()}).values
        a, b = clean[: d + 1], again[: d + 1]
        scale = np.nanmax(np.abs(a)) if np.isfinite(a).any() else 1.0
        if not np.allclose(a, b, rtol=1e-7, atol=1e-9 * max(scale, 1e-300), equal_nan=True):
            caught.append(int(d))
    return caught
