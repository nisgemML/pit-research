"""Break the code on purpose, one line at a time, and check that some test notices.

    python tools/break_it.py          (about ten minutes; works on a copy)
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BREAKS = [  # file, the line as it is, the line broken
    ('panel.py','return self.known > np.asarray','return self.known > 86_400_000_000 + np.asarray'),
    ('panel.py','np.maximum(self.known, other.known))','self.known)'),
    ('panel.py','np.maximum(self.known, keep.known))','self.known)'),
    ('panel.py','self.known[-days:]','self.known[:days]'),
    ('panel.py','elif at[i] <= d - days:','elif at[i] < d - days:'),
    ('panel.py','np.isnan(self.values), value, self.values), self.known)','np.isnan(self.values), value, self.values), np.where(np.isnan(self.values), NEVER, self.known))'),
    ('panel.py','return Panel(_row_rank(self.values), self._row_known())','return Panel(_row_rank(self.values), self.known)'),
    ('panel.py','"past": lambda: np.maximum.accumulate(self._row_known(), axis=0)','"past": lambda: self._row_known()'),
    ('asof.py','use_at[i] <= decisions[d]','use_at[i] < decisions[d]'),
    ('derive.py','total, max(k[year_end, 4], k[m, q], k[m - 12, q])','total, k[m, q]'),
    ('derive.py','year_end = m - 3 * q','year_end = m - 3 * q - 0 * q if q < 3 else m - 12'),
    ('derive.py','for q in (3, 2, 1):','for q in (1, 2, 3):'),
    ('store.py','keep="last", maintain_order=True).sort(KEY)','keep="first", maintain_order=True).sort(KEY)'),
    ('store.py','WHERE known_at <= t','WHERE known_at < t'),
    ('sec.py','.filter(_blank("segments") & _blank("coreg"))','.filter(_blank("segments"))'),
    ('sec.py','facts = facts.filter(~future)','facts = facts'),
    ('backtest.py','recent.mean(0)','recent[-1]'),
    ('backtest.py','w[c] *= 1.0 + r','w[c] *= 1.0'),
    ('backtest.py','target_of_day[d + delay] = recent','target_of_day[d] = recent'),
    ('risk.py','np.arange(days), side="left") - 1','np.arange(days), side="right") - 1'),
    ('risk.py','f, e = self.factor_returns[: day + 1], self.residuals[: day + 1]\n        used','f, e = self.factor_returns[: day + 2][:day + 1], np.roll(self.residuals, -1, 0)[: day + 1]\n        used'),
    ('dag.py','*(self.keys[n] for n in t.needs)]',']'),
    ('prices.py','.cum_prod(reverse=True).over("ticker") / pl.col("split")','.cum_prod(reverse=True).over("ticker")'),
    ('study.py','factor[ok] = market.splits.values[row[ok], col[ok]]','pass'),
    ('study.py','.otherwise("k").alias("known_at")','.otherwise("known_at").alias("known_at")'),
]


def main() -> int:
    here = Path(__file__).resolve().parents[1]
    missed = 0
    with tempfile.TemporaryDirectory() as folder:
        for part in ("src", "tests"):
            shutil.copytree(here / part, Path(folder) / part)
        shutil.copy(here / "pyproject.toml", folder)
        env = {**os.environ, "PYTHONPATH": f"{folder}/src", "PYTHONDONTWRITEBYTECODE": "1",
               "NUMBA_CACHE_DIR": f"{folder}/numba"}
        for file, good, bad in BREAKS:
            path = Path(folder) / "src" / "pit" / file
            source = path.read_text()
            if source.count(good) != 1:
                raise SystemExit(f"{file} no longer contains exactly one {good!r}")
            path.write_text(source.replace(good, bad))
            done = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"], cwd=folder,
                                  env=env, capture_output=True, text=True)
            path.write_text(source)
            missed += done.returncode == 0
            print("MISSED" if done.returncode == 0 else "caught", file, good.split("\n")[0][:70], flush=True)
    print(f"{len(BREAKS) - missed} of {len(BREAKS)} caught")
    return missed


if __name__ == "__main__":
    sys.exit(main())
