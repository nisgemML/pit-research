# Study: what is seeing the future worth?

## Question

How much of an accounting-based strategy's apparent profit comes only from using numbers before they were public?

## Design

The same seven factors, companies, prices, trading rules and costs are run on five versions of the accounting data.

| version | when a number is used | which value is used |
| --- | --- | --- |
| honest | when it was filed | the one known then |
| early | at the end of its period | the first one reported |
| restated | when it was first filed | the last one ever reported |
| naive | at the end of its period | the last one ever reported |
| lagged | 90 days after the period | the last one ever reported |

- `early` minus `honest` is the effect of ignoring filing dates alone.
- `restated` minus `honest` is the effect of ignoring later corrections alone.
- `naive` has both faults. It is what a table without filing dates gives you.
- `lagged` is the usual repair for such a table.

Share counts are honest in every version, so market values are identical. The honest version has to pass the gate; the
others are let through on purpose, and the share of their values that came from the future is reported.

**Factors**, each ranked across companies every decision day: earnings / price, book / price, gross profit / assets,
(cash flow - earnings) / assets, low asset growth, sales growth, change in earnings / assets. The **combined strategy**
is the rank of their average, for companies with at least four of them.

**Trading.** The 1,500 most traded companies above $5. Long the best fifth and short the worst fifth, equal weights,
$1 a side. A decision every 5 days at 16:00, traded at the next day's close, held for 20 days in four overlapping
parts. 10 basis points per dollar traded; no borrowing costs.

## Decided before the first run

- **Main number:** annual return of the combined strategy, naive minus honest, after costs, with a 95% interval from a
  block bootstrap of the daily differences (21-day blocks).
- The other 31 comparisons are secondary. They are marked only if they survive a Bonferroni correction.
- All results are reported, including those that go against the predictions.
- Settings are in [study.toml](../study.toml). If one is changed after the first run, this page will say which and why.
- Predictions are in `docs/predictions.md`, committed before the first run on real data.

## Checks that run with the study

1. The gate on every factor of the honest version. The run stops if one value is late.
2. The replay audit on five dates, for the honest version (must show no difference) and the naive one (must show some,
   otherwise the audit itself is broken).
3. SHA-256 of every SEC file, because the SEC has replaced files before.

## Results

Full tables: [results.md](results.md). Run on 30 December 2026.

**Main number: 8.0 points a year** (95% interval 6.5 to 9.6). The honest strategy earned nothing after costs; the naive
one shows a Sharpe ratio of 0.93.

| prediction | result | |
| --- | --- | --- |
| A typical report arrives after 40 days | median 44 days | close |
| The naive version gains about 4 points a year | 8.0, interval 6.5 to 9.6 | **wrong**, half the real size |
| Using numbers too early matters far more than corrections, which add less than 0.5 points | early +8.3, restated +0.3 (interval -0.2 to +0.7) | right |
| Earnings growth gains most, then sales growth | earnings growth +5.9, earnings yield +5.7, sales growth +3.8 | second place wrong; first place too close to call |

**Why the size was wrong.** The prediction said that averaging seven factors would water the effect down. It did the
opposite: the combined strategy gained more than any single factor. A likely reason is that several factors carry the
same news, so averaging removes their separate noise and keeps the part they share. This was not tested.

**Is it believable?** `tools/check_results.py` asks the obvious questions:

- The gap is positive in 14 of 15 years. In 2025 it was -0.1.
- With every one-day price move capped at 20% it is still 8.0 points, so a few wild moves do not make it.
- Microsoft's revenue for the year to June 2017 is in the store twice, as first reported and as restated, each with its
  date. Apple's market value does not jump on its 4-for-1 split.
- The replay audit rebuilt five dates without the future: 0 of 45,626 honest values changed.

**What it does not show**

- It is not the size of the mistake in *your* backtest. That depends on the factors, the holding period and the universe.
- Part of the 8 points was public before the filing. Companies often announce earnings in a press release days or weeks
  before the 10-Q, and the honest version does not see it. So less than 8 points needed real foresight.
- The honest strategy is not a good one, and was not meant to be. It lost half its capital per side between 2014 and
  2021 and got it back.
- Restatements did not matter *here*. 47% of the companies used at least one number that was corrected later, but most
  corrections are small, and ranks hide small changes.
- Dead companies are missing from the prices.

## Changes after the first run

The first run is commit "Results of the first real run, as printed". No setting, factor, price or trading rule was
changed after it, and the daily returns of all five versions are identical. Four things about the *report* were wrong:

- "Values from the future" was 100% for every version but the honest one. One late company makes a whole ranking late,
  which is right for the gate and useless as a number. It now counts the companies whose own data was not public yet.
- The replay table compared the naive version's differences with the honest version's number of values.
- The filing delay could be measured from the date of the share count on the cover, which is weeks after the period ends.
- Rows about a part of a company, and rows in another unit, were dropped without being counted.
