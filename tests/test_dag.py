import importlib
import json
import os
import sys
import time

import polars as pl
import pytest

from pit.dag import Graph, Task, TaskFailed


def write(out, *inputs, value=0, log=None):
    if log:
        with open(log, "a") as f:
            f.write(out.parent.name + "\n")
    (out / "v.json").write_text(json.dumps(value + sum(json.loads((p / "v.json").read_text()) for p in inputs)))


def explode(out, *inputs, flag):
    (out / "half.txt").write_text("not finished")
    if not json.loads(open(flag).read()):
        raise RuntimeError("boom")
    write(out, *inputs)


def use_polars(out, *inputs):
    n = pl.DataFrame({"a": range(100_000)}).lazy().group_by(pl.col("a") % 7).agg(pl.len()).sort("a").collect()
    (out / "v.json").write_text(str(n["len"].sum()))


def diamond(tmp_path, b=2, log=None):
    p = {"log": str(log)} if log else {}
    return Graph([Task("a", write, params={"value": 1, **p}), Task("b", write, ["a"], {"value": b, **p}),
                  Task("c", write, ["a"], {"value": 3, **p}), Task("d", write, ["b", "c"], p)], tmp_path / "cache")


def quiet(_):
    pass


def value(graph, name):
    return json.loads((graph.path(name) / "v.json").read_text())


def test_runs_in_order_and_only_once(tmp_path):
    g = diamond(tmp_path)
    assert set(g.run(log=quiet).values()) == {"ran"}
    assert value(g, "d") == (1 + 2) + (1 + 3)
    assert set(diamond(tmp_path).run(log=quiet).values()) == {"cached"}


def test_a_change_reruns_only_what_depends_on_it(tmp_path):
    diamond(tmp_path).run(log=quiet)
    g = diamond(tmp_path, b=20)
    assert g.run(log=quiet) == {"a": "cached", "c": "cached", "b": "ran", "d": "ran"}
    assert value(g, "d") == 25


def test_only_the_needed_part_runs(tmp_path):
    log = tmp_path / "log"
    diamond(tmp_path, log=log).run(["b"], log=quiet)
    assert log.read_text().split() == ["a", "b"]


def test_changing_an_input_file_reruns(tmp_path):
    source = tmp_path / "in.txt"
    source.write_text("one")
    g = lambda: Graph([Task("a", write, files=[source])], tmp_path / "cache")  # noqa: E731
    g().run(log=quiet)
    assert g().run(log=quiet) == {"a": "cached"}
    source.write_text("two")
    assert g().run(log=quiet) == {"a": "ran"}


def test_a_failed_run_leaves_nothing_half_done_and_continues_later(tmp_path):
    flag = tmp_path / "flag"
    flag.write_text("false")
    g = Graph([Task("a", write), Task("b", explode, ["a"], {"flag": str(flag)}), Task("c", write, ["b"])],
              tmp_path / "x")
    with pytest.raises(TaskFailed, match="b: RuntimeError: boom"):
        g.run(log=quiet)
    assert g.path("a").exists() and not g.path("b").exists() and list(g.path("b").parent.iterdir()) == []
    flag.write_text("true")
    assert g.run(log=quiet) == {"a": "cached", "b": "ran", "c": "ran"}


def test_changing_a_helper_module_reruns(tmp_path, monkeypatch):
    package = tmp_path / "toy_package"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "helper.py").write_text("X = 1\n")
    (package / "unused.py").write_text("Y = 1\n")
    (package / "work.py").write_text("from toy_package.helper import X\n\ndef go(out):\n    print(X)\n")
    monkeypatch.syspath_prepend(tmp_path)
    work = importlib.import_module("toy_package.work")
    key = lambda: Graph([Task("a", work.go)], tmp_path / "c").keys["a"]  # noqa: E731
    before = key()
    (package / "unused.py").write_text("Y = 2\n")
    assert key() == before
    (package / "helper.py").write_text("X = 2\n")
    assert key() != before
    for name in [m for m in sys.modules if m.startswith("toy_package")]:
        del sys.modules[name]


def test_worker_processes_can_use_polars(tmp_path):
    """Regression: with fork instead of spawn this waited for ever."""
    pl.DataFrame({"a": range(100_000)}).lazy().group_by(pl.col("a") % 3).agg(pl.len()).collect()
    g = Graph([Task(f"t{i}", use_polars) for i in range(4)], tmp_path / "cache")
    g.run(workers=2, log=quiet)
    assert value(g, "t3") == 100_000


def timed(out, *inputs, log):
    for word in ("start", "stop"):
        with open(log, "a") as f:
            f.write(word + "\n")
        time.sleep(0.2)


def test_heavy_tasks_never_overlap(tmp_path):
    log = tmp_path / "log"
    tasks = [Task(f"t{i}", timed, params={"log": str(log)}, heavy=True) for i in range(3)]
    Graph(tasks, tmp_path / "cache").run(workers=3, log=quiet)
    assert log.read_text().split() == ["start", "stop"] * 3


def remember_process(out):
    (out / "v.json").write_text(str(os.getpid()))


def test_every_task_gets_a_new_process(tmp_path):
    """Memory of one big task must not add to the next."""
    g = Graph([Task(f"t{i}", remember_process, heavy=True) for i in range(3)], tmp_path / "cache")
    g.run(workers=2, log=quiet)
    assert len({value(g, f"t{i}") for i in range(3)}) == 3


def test_cycles_duplicates_and_unknown_names_are_refused(tmp_path):
    with pytest.raises(ValueError, match="cycle"):
        Graph([Task("a", write, ["b"]), Task("b", write, ["a"])], tmp_path)
    with pytest.raises(ValueError, match="same name"):
        Graph([Task("a", write), Task("a", write)], tmp_path)
    with pytest.raises(ValueError, match="unknown"):
        Graph([Task("a", write, ["zz"])], tmp_path)
