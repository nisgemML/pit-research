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

## Changes after the first run

The first run is commit "Results of the first real run, as printed". No setting, factor, price or trading rule was
changed after it, and the daily returns of all five versions are identical. Four things about the *report* were wrong:

- "Values from the future" was 100% for every version but the honest one. One late company makes a whole ranking late,
  which is right for the gate and useless as a number. It now counts the companies whose own data was not public yet.
- The replay table compared the naive version's differences with the honest version's number of values.
- The filing delay could be measured from the date of the share count on the cover, which is weeks after the period ends.
- Rows about a part of a company, and rows in another unit, were dropped without being counted.
