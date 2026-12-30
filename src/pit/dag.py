"""A small task graph with content-addressed results.

A task's key is a hash of its code, its parameters, its input files and the
keys of the tasks it depends on. Its result is stored under that key. So:
  - an unchanged task is never run twice
  - changing one input reruns only what depends on it
  - a run that stops halfway continues where it stopped, because a result
    appears under its key only when it is complete
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
import multiprocessing
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Any

from pit.sec import digest


@dataclass(frozen=True)
class Task:
    """`fn(out, *inputs, **params)` writes files into the folder `out`. `inputs` are the
    folders written by `needs`, in that order. `fn` must be importable, for other processes."""
    name: str
    fn: Callable[..., Any]
    needs: Sequence[str] = ()
    params: Mapping[str, Any] = field(default_factory=dict)
    files: Sequence[Path] = ()          # outside files the task reads; hashed by content
    heavy: bool = False                 # needs a lot of memory: never run two of these at once


class TaskFailed(RuntimeError):
    pass


def _execute(fn: Callable, out: Path, inputs: list[Path], params: dict) -> float:
    began = time.perf_counter()
    fn(out, *inputs, **params)
    return time.perf_counter() - began


def _now(*args: Any) -> Future:
    """Run in this process, but report like a pool would."""
    done: Future = Future()
    try:
        done.set_result(_execute(*args))
    except Exception as problem:
        done.set_exception(problem)
    return done


def _code(fn: Callable) -> str:
    """Hash of the file that defines `fn` and of every file of the same package it imports, directly
    or not. A changed helper therefore reruns the tasks that use it, and only those."""
    top = fn.__module__.split(".")[0]
    seen: dict[str, str] = {}
    stack = [fn.__module__]
    while stack:
        module = stack.pop()
        spec = importlib.util.find_spec(module) if module != "__main__" else None
        source = spec.origin if spec else inspect.getsourcefile(fn) if module == fn.__module__ else None
        if module in seen or source is None:
            continue
        seen[module] = digest(Path(source))
        for node in ast.walk(ast.parse(Path(source).read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
            else:
                continue
            stack += [n for n in names if n.split(".")[0] == top and _is_module(n)]
    return json.dumps(sorted(seen.items()))


def _is_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


class Graph:
    def __init__(self, tasks: Sequence[Task], cache: Path):
        self.tasks = {t.name: t for t in tasks}
        if len(self.tasks) != len(tasks):
            raise ValueError("two tasks have the same name")
        for t in tasks:
            if missing := [n for n in t.needs if n not in self.tasks]:
                raise ValueError(f"{t.name} needs unknown tasks {missing}")
        self.order = list(TopologicalSorter({t.name: set(t.needs) for t in tasks}).static_order())  # refuses cycles
        self.cache = Path(cache)
        self.keys: dict[str, str] = {}
        for name in self.order:
            t = self.tasks[name]
            parts = [t.name, f"{t.fn.__module__}.{t.fn.__qualname__}", _code(t.fn),
                     json.dumps(dict(t.params), sort_keys=True, default=str),
                     *(digest(Path(p)) for p in t.files), *(self.keys[n] for n in t.needs)]
            self.keys[name] = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:20]

    def path(self, name: str) -> Path:
        return self.cache / name / self.keys[name]

    def _wanted(self, targets: Sequence[str]) -> set[str]:
        """Targets and everything they need, except below results we already have."""
        want: set[str] = set()
        stack = list(targets)
        while stack:
            name = stack.pop()
            if name not in want and not self.path(name).exists():
                want.add(name)
                stack.extend(self.tasks[name].needs)
        return want

    def run(self, targets: Sequence[str] | None = None, workers: int = 1,
            log: Callable[[str], None] = print) -> dict[str, str]:
        """Returns {task: "ran" | "cached"} for the targets and what they need."""
        targets = list(targets or self.order)
        want = self._wanted(targets)
        status = {n: "cached" for n in self.order if n not in want and self.path(n).exists()}
        sorter = TopologicalSorter({n: {m for m in self.tasks[n].needs if m in want} for n in want})
        sorter.prepare()
        # Not fork: a forked copy of a process that has used polars deadlocks on its thread pool.
        # A new process for every task, because memory freed by a big one is not all given back.
        spawn = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(workers, mp_context=spawn, max_tasks_per_child=1) if workers > 1 else None
        running: dict[Future, tuple[str, Path]] = {}
        failed: tuple[str, BaseException] | None = None
        try:
            ready: list[str] = []
            while running or (sorter.is_active() and not failed):
                ready = [] if failed else sorted([*ready, *sorter.get_ready()], key=self.order.index)
                for name in list(ready):
                    t, final = self.tasks[name], self.path(name)
                    if t.heavy and any(self.tasks[n].heavy for n, _ in running.values()):
                        continue                                # stays in `ready` until the other one is done
                    ready.remove(name)
                    tmp = final.parent / f".{final.name}.{os.getpid()}.tmp"
                    shutil.rmtree(tmp, ignore_errors=True)
                    tmp.mkdir(parents=True)
                    args = (t.fn, tmp, [self.path(n) for n in t.needs], dict(t.params))
                    running[pool.submit(_execute, *args) if pool else _now(*args)] = (name, tmp)
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in finished:
                    name, tmp = running.pop(future)
                    if (error := future.exception()) is not None:
                        shutil.rmtree(tmp, ignore_errors=True)
                        failed = failed or (name, error)        # start nothing new, but keep what is still finishing
                        continue
                    tmp.rename(self.path(name))                 # complete, so give it its real name
                    status[name] = "ran"
                    log(f"  {name:<24} {future.result():7.1f}s")
                    sorter.done(name)
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
        if failed:
            raise TaskFailed(f"{failed[0]}: {type(failed[1]).__name__}: {failed[1]}") from failed[1]
        return status
