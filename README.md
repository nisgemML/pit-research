# pit-research

[![CI](https://github.com/nisgemML/pit-research/actions/workflows/ci.yml/badge.svg)](https://github.com/nisgemML/pit-research/actions/workflows/ci.yml)

A point-in-time equity research platform in Python. It is built so that a backtest cannot use a number before the
number was public, and it measures what happens when one does.

Microsoft first reported revenue of $89,950 million for the year to June 2017, in August 2017. A year later it restated
the same year to $96,571 million. Many tables keep one number per year, with no date. A backtest on such a table uses
the second number in July 2017, before either was public. Here every number has two times, the period it describes and
the moment it became public, and the second one follows it through every calculation.

## What it found

The same seven-factor stock strategy, run on five versions of the accounting data: 4,806 US companies, 2012 to 2026,
after costs.

| version of the data | when a number is used | which value | return a year | Sharpe |
| --- | --- | --- | ---: | ---: |
| **honest** | when it was filed | the one known then | **+0.0%** | 0.00 |
| early | at the end of its period | first reported | +8.3% | 0.96 |
| restated | when it was filed | last reported | +0.3% | 0.04 |
| **naive** | at the end of its period | last reported | **+8.0%** | 0.93 |
| lagged | 90 days after its period | last reported | -0.1% | -0.01 |

**The whole profit of the naive version comes from seeing the future:** 8.0 points a year (95% interval 6.5 to 9.6).
Nearly all of it is timing. Later corrections add 0.3 points, which cannot be told apart from zero, and the usual
90-day delay removes the problem for this strategy.

![One strategy on five versions of the data](docs/growth.png)

The predictions were [committed](docs/predictions.md) before the first run. The size was wrong: about 4 points
predicted, 8.0 found. [What was right and wrong, and what this does not show](docs/study.md#results) ·
[all results](docs/results.md) · [limitations](docs/limitations.md)

## Architecture

```mermaid
flowchart LR
    F["SEC filings<br/>value and filing time"] --> S[("Store<br/>both dates of<br/>every number")]
    S --> D["12-month values<br/>as known each day"]
    D --> P["Panel<br/>value and known time"]
    Q["Daily prices"] --> P
    P --> G{"Gate"}
    G -->|"all public in time"| B["Backtest<br/>and risk model"]
    G -->|"one value too early"| X["LeakError"]
```

## Try it

Python 3.11 or newer. No data needed; this makes a synthetic market in the SEC's file format and runs everything on it.

```bash
pip install -e ".[dev]"
pit demo          # about 10 seconds; writes data/demo/docs/results.md
pytest
```

## How a leak is stopped

A `Panel` is a table of dates by companies with a second table beside it: when did the newest number behind each cell
become public? Every operation updates both.

```python
from pit import LeakError, Panel

momentum = close.lag(21) / close.lag(252) - 1
signal = momentum.rank().decide(decisions)      # a Signal; the backtester accepts nothing else

oops = close.lag(-5) / close - 1                # looks five days ahead
oops.rank().decide(decisions)
# LeakError: 1425 of 1500 cells use information from the future; first at row 0, column 0:
# public 7.0 days after the decision
```

There are three independent checks, because each has a blind spot:

| check | how | what it cannot see |
| --- | --- | --- |
| the gate, `Panel.decide` | compares the time carried by each cell with the decision | your own NumPy code that states a wrong time |
| `audit.scramble` | replaces everything after a day with noise, reruns, looks for a change before it | errors in the loading of the raw data |
| `study.replay` | deletes all filings and prices after a day, rebuilds everything from the raw tables | a wrong publication time in the source itself |

**Evidence.** 310 leaks are planted in the tests: negative lags, full-sample statistics, back-filling, centred windows,
masks that depend on the future, raw NumPy with a false time stamp. All are caught, and 192 honest features raise no
alarm. On random formulas the gate refuses exactly those that look ahead. In 25 places the code is broken on purpose
(`tools/break_it.py`), and a test notices each time.

## The parts

| file | what it does |
| --- | --- |
| [`sec.py`](src/pit/sec.py) | downloads and parses the SEC's quarterly data; counts every row it drops and why |
| [`store.py`](src/pit/store.py) | the two-time table; `as_of` is the definition of "known at", also as a SQL macro in DuckDB |
| [`derive.py`](src/pit/derive.py) | twelve-month values from quarterly, year-to-date and annual numbers, as believed at each moment |
| [`asof.py`](src/pit/asof.py) | lays them out on trading days |
| [`panel.py`](src/pit/panel.py) | the guarded table and the gate |
| [`audit.py`](src/pit/audit.py) | the scramble check |
| [`prices.py`](src/pit/prices.py), [`market.py`](src/pit/market.py) | prices as traded, splits, matching tickers to companies |
| [`backtest.py`](src/pit/backtest.py) | long-short portfolio with delay, overlapping holdings, drift and costs |
| [`risk.py`](src/pit/risk.py) | factor risk model, minimum-risk neutral portfolio, return attribution |
| [`dag.py`](src/pit/dag.py) | runs tasks in order, in parallel, and never runs an unchanged one twice |
| [`study.py`](src/pit/study.py) | seven factors, five versions of the data, the comparison |
| [`synthetic.py`](src/pit/synthetic.py) | a market whose true answer is known |

## Does the backtest tell the truth?

A real market has no answer key, so there is also a synthetic one in which accounting data is worth nothing once it is
public. Average over 16 such markets, combined strategy, before costs (`tools/calibrate.py`):

| what the data is worth after it is public | honest version | naive version |
| --- | ---: | ---: |
| nothing | -0.2% a year (t = -0.3) | **+6.8%** (t = 11.8) |
| something, on purpose | +7.2% a year (t = 12.3) | +17.5% (t = 29.0) |

So the honest version finds nothing where there is nothing, and finds a real effect when there is one.

## Speed

3,000 companies by 2,500 days on 2 cloud CPUs (`tools/bench.py`; each result is first checked to equal the pandas one):

| step | pandas | here | ratio |
| --- | ---: | ---: | ---: |
| twelve-month values as known on each day | 3.36 s | 335 ms | 10x |
| 60-day rolling mean | 0.12 s | 56 ms | 2x |
| rank every day | 0.53 s | 243 ms | 2x |

The panel steps also carry the known-time of every cell; the pandas versions do not. The backtest takes 63 ms.
On a laptop (WSL2, 8 threads) the real study takes about two and a half minutes once the SEC files are parsed. It needs
about 5 GB of memory.

## Run the real study

The design is in [docs/study.md](docs/study.md) and the settings are in [study.toml](study.toml).

```bash
pip install -e ".[yahoo]"
pit fetch-sec --contact you@example.com     # 67 files, about 6 GB; the SEC asks for a contact address
pit build                                   # parse, and report on filing delays and restatements
pit fetch-prices                            # daily prices from Yahoo; can be stopped and continued
pit study                                   # five versions, audits, docs/results.md
python tools/check_results.py               # is the result believable?

pit sql "SELECT period_end, qtrs, value, known_at FROM facts_asof(TIMESTAMP '2018-05-01 16:00')
         WHERE cik = 320193 AND concept = 'revenue' ORDER BY period_end DESC LIMIT 5"
```

What this data cannot show is in [docs/limitations.md](docs/limitations.md). The most important one: free prices leave
out companies that no longer trade, so the returns themselves are too good. The difference between two versions of the
same strategy suffers less from this, which is why the study asks about differences.
