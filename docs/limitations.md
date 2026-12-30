# Limitations

**Prices**
- Yahoo has no data for companies that stopped trading. The universe is therefore made of survivors, and returns are too
  good in every version. The comparison between versions is less affected, but not untouched: failing companies are
  where late filings and restatements are most common, and they are missing.
- A company is matched to its *current* ticker. Companies that are not on the SEC's current list get no prices.
- A company that stops trading is closed at its last price. Real delisting returns are often worse.
- Daily returns above 500% or below -99% are treated as data errors.

**Accounting data**
- `accepted` in the SEC files has no stated time zone. It is read as US Eastern, where EDGAR operates. An error of a few
  hours would matter only for filings close to 16:00, and trades happen a day later.
- A filing is not always the first news. Companies often publish earnings in a press release (form 8-K) days or weeks
  before the 10-Q. The honest version waits for the 10-Q, so it is a little late, never early. Part of what the
  `early` version gains was therefore available to somebody who read the press release.
- The SEC reprocessed these files in December 2024. The numbers are still as filed, but the selection of rows changed.
  `docs/data-manifest.json` records exactly which files were used.
- Period ends are rounded to a month end by the SEC. Two periods that end in the same month are treated as one.
- Companies change XBRL tags. The same line can then come from another tag with a slightly different meaning, and some
  "restatements" of revenue are really this. The order of preference is in `concepts.py`.
- Share counts split by share class are not used, so companies such as Alphabet can lack a market value in some years.
- If a company reports a period's share count already adjusted for a split that happened after that period, its market
  value is wrong until the next report.

**Method**
- No borrowing costs, no market impact, equal weights. The levels of return are not a claim about a real strategy.
- Two checks look for leaks by running examples. They can prove that a leak exists, not that none does. The gate does
  not have this limit, but it believes the publication times it is given.
