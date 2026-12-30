# Results

Written by `pit study`; do not edit by hand. The question, method and predictions are in [study.md](study.md).

Prices: yahoo, 2012-01-03 to 2026-09-29, 3,706 trading days, 4,806 companies with both filings and prices. Costs 10 bps per dollar traded.

## The main number

Seeing the accounting data too early adds **+8.0% a year** to the combined strategy (95% interval +6.5% to +9.6%; the interval does not include zero).

| combined strategy | return a year | volatility | Sharpe | rank IC | worst loss | turnover a year | companies using data from the future |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| honest | +0.0% | 8.4% | 0.00 | 0.0056 | 50.1% | 10.6x | 0.0% |
| early | +8.3% | 8.6% | 0.96 | 0.0291 | 19.6% | 10.7x | 44.9% |
| restated | +0.3% | 8.5% | 0.04 | 0.0064 | 50.8% | 10.6x | 47.2% |
| naive | +8.0% | 8.6% | 0.93 | 0.0286 | 22.2% | 10.8x | 70.5% |
| lagged | -0.1% | 8.7% | -0.01 | 0.0044 | 51.0% | 10.8x | 48.6% |

![Growth of the combined strategy for each version of the data](growth.png)

## Extra return over the honest version, by factor

Per year, with 95% block-bootstrap intervals. **Bold** means the interval still excludes zero after correcting for looking at 32 comparisons.

| factor | honest return | early | restated | naive | lagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| earnings_yield | -2.3% | **+5.5% (+3.9% to +7.0%)** | +0.3% (-0.1% to +0.7%) | **+5.7% (+4.1% to +7.2%)** | +0.2% (-1.0% to +1.4%) |
| book_to_price | -0.9% | +0.6% (-0.3% to +1.6%) | +0.1% (-0.3% to +0.5%) | +0.6% (-0.4% to +1.6%) | -0.1% (-0.9% to +0.7%) |
| profitability | +1.8% | **+2.6% (+1.1% to +4.2%)** | -0.2% (-0.9% to +0.4%) | +2.3% (+0.8% to +3.9%) | -0.3% (-1.6% to +1.0%) |
| cash_earnings | +1.6% | **+2.7% (+1.4% to +3.9%)** | -0.3% (-0.8% to +0.2%) | +1.9% (+0.5% to +3.3%) | -0.8% (-1.9% to +0.4%) |
| low_investment | -0.5% | -0.6% (-2.2% to +0.8%) | +0.0% (-0.1% to +0.2%) | -0.6% (-2.1% to +0.8%) | +0.9% (-0.2% to +2.0%) |
| sales_growth | +0.5% | **+4.3% (+2.9% to +5.7%)** | +0.1% (-0.6% to +0.7%) | **+3.8% (+2.5% to +5.2%)** | -0.1% (-1.5% to +1.4%) |
| earnings_growth | +0.4% | **+5.8% (+4.2% to +7.5%)** | +0.4% (+0.0% to +0.8%) | **+5.9% (+4.3% to +7.6%)** | -0.9% (-2.3% to +0.5%) |
| composite | +0.0% | **+8.3% (+6.8% to +9.8%)** | +0.3% (-0.2% to +0.7%) | **+8.0% (+6.5% to +9.6%)** | -0.1% (-1.3% to +1.1%) |

![Extra return of the naive version, by factor](extra.png)

## Where the honest return comes from

Before costs. Factor parts use exposures known the day before.

| source | return a year | volatility |
| --- | ---: | ---: |
| market | -0.1% | 0.3% |
| size | +0.1% | 0.5% |
| momentum | -0.1% | 1.6% |
| volatility | +0.1% | 1.6% |
| value | -0.1% | 2.6% |
| stock-specific | +1.0% | 6.6% |
| total | +1.1% | 8.4% |

## The data

405,910 annual and quarterly reports, 6,976,889 numbers. Reports arrive a median of 44 days after the period ends (5th to 95th percentile: 29 to 103 days); 8.0% arrive after more than 90 days.

Of the numbers that appear in more than one filing:

| line | reported again | changed | by more than 1% | by more than 10% |
| --- | ---: | ---: | ---: | ---: |
| assets | 131,492 | 13.5% | 6.6% | 3.6% |
| cash_flow | 336,048 | 12.0% | 8.4% | 5.0% |
| equity | 279,804 | 28.3% | 17.8% | 9.3% |
| gross_profit | 190,892 | 14.0% | 10.6% | 6.5% |
| net_income | 543,192 | 11.4% | 8.0% | 5.2% |
| revenue | 391,395 | 12.4% | 11.4% | 7.9% |
| shares | 90,852 | 12.9% | 9.5% | 8.1% |

SHA-256 of every SEC file used: [data-manifest.json](data-manifest.json).

Dropped while loading: not 10k 10q 33,382, no acceptance time 0, part of a company 18,155,013, other unit 14,509, no value 89,998, odd period length 53,356, period after filing 365, duplicate tags 744,793.

## Replay audit

Everything published after the date was deleted, all factors were rebuilt from the raw tables, and that day's values were compared with the ones from the full data. Values are ranks, so one changed company moves many others.

| date | honest: compared | different | naive: compared | different |
| --- | ---: | ---: | ---: | ---: |
| 2014-12-11 | 8,484 | 0 | 8,656 | 8,647 |
| 2017-07-06 | 8,776 | 0 | 8,959 | 8,951 |
| 2020-02-05 | 9,193 | 0 | 9,558 | 9,552 |
| 2022-09-02 | 9,450 | 0 | 9,519 | 9,448 |
| 2025-04-08 | 9,723 | 0 | 9,763 | 9,716 |
