import zipfile
from datetime import date, datetime

import pytest

from pit import sec

SUB = "adsh\tcik\tname\tsic\tform\tperiod\tfiled\taccepted\tinstance"
NUM = "adsh\ttag\tversion\tddate\tqtrs\tuom\tsegments\tcoreg\tvalue\tfootnote"
FILING = "a1\t320193\tAPPLE INC\t3571\t10-Q\t20180331\t20180501\t2018-05-01 16:31:00.0\taapl-20180331.xml"


def make(tmp_path, num, sub=(FILING,), header=NUM):
    path = tmp_path / "2018q2.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("sub.txt", "\n".join([SUB, *sub]) + "\n")
        z.writestr("num.txt", "\n".join([header, *num]) + "\n")
    return sec.parse(path)


def test_reads_a_number_with_both_of_its_times(tmp_path):
    filings, facts, counts = make(tmp_path, ["a1\tNetIncomeLoss\tus-gaap/2017\t20180331\t2\tUSD\t\t\t33887000000\t"])
    assert facts.rows() == [(320193, "net_income", date(2018, 3, 31), 2, 33887000000.0,
                             datetime(2018, 5, 1, 16, 31), "a1")]
    assert filings["ticker"].to_list() == ["AAPL"] and counts["facts"] == 1


@pytest.mark.parametrize("bad", [
    "a1\tNetIncomeLoss\tv\t20180331\t1\tUSD\tSegment=Europe;\t\t5\t",       # part of the company
    "a1\tNetIncomeLoss\tv\t20180331\t1\tUSD\t\tSubsidiary\t5\t",           # another entity
    "a1\tNetIncomeLoss\tv\t20180331\t1\tEUR\t\t\t5\t",                     # other currency
    "a1\tNetIncomeLoss\tv\t20180331\t0\tUSD\t\t\t5\t",                     # income at a point in time
    "a1\tNetIncomeLoss\tv\t20180331\t7\tUSD\t\t\t5\t",                     # seven quarters
    "a1\tAssets\tv\t20180331\t1\tUSD\t\t\t5\t",                            # assets over a period
    "a1\tNetIncomeLoss\tv\t20180331\t1\tUSD\t\t\t\t",                      # no value
    "a1\tNetIncomeLoss\tv\t20190331\t1\tUSD\t\t\t5\t",                     # a period after the filing
    "a1\tSomethingElse\tv\t20180331\t1\tUSD\t\t\t5\t",
    "zz\tNetIncomeLoss\tv\t20180331\t1\tUSD\t\t\t5\t",                     # no such filing
])
def test_ignores_what_is_not_a_company_total(tmp_path, bad):
    assert make(tmp_path, [bad])[1].height == 0


def test_every_dropped_row_is_counted(tmp_path):
    row = "a1\tNetIncomeLoss\tv\t20180331\t{}\t{}\t{}\t\t{}\t".format
    counts = make(tmp_path, [row(1, "USD", "", 5), row(2, "USD", "Segment=Europe;", 5), row(3, "EUR", "", 5),
                             row(2, "USD", "", ""), row(7, "USD", "", 5)])[2]
    assert {k: counts[k] for k in ("part_of_a_company", "other_unit", "no_value", "odd_period_length", "facts")} == {
        "part_of_a_company": 1, "other_unit": 1, "no_value": 1, "odd_period_length": 1, "facts": 1}


def test_older_files_without_a_segments_column(tmp_path):
    header = NUM.replace("\tsegments", "")
    facts = make(tmp_path, ["a1\tNetIncomeLoss\tv\t20180331\t1\tUSD\t\t5\t"], header=header)[1]
    assert facts["value"].to_list() == [5.0]


def test_prefers_the_first_listed_tag(tmp_path):
    facts = make(tmp_path, ["a1\tSalesRevenueNet\tv\t20180331\t1\tUSD\t\t\t7\t",
                            "a1\tRevenues\tv\t20180331\t1\tUSD\t\t\t9\t"])[1]
    assert facts["value"].to_list() == [9.0]


@pytest.mark.parametrize("instance,ticker", [
    ("aapl-20180331.xml", "AAPL"), ("aapl-20230930_htm.xml", "AAPL"), ("d123456d10q_htm.xml", None),
    ("verylongname-20180331.xml", None), ("", None)])
def test_ticker_from_the_file_name(tmp_path, instance, ticker):
    filings, _, _ = make(tmp_path, [], sub=[FILING.replace("aapl-20180331.xml", instance)])
    assert filings["ticker"].to_list() == [ticker]


def test_skips_other_forms_and_missing_times(tmp_path):
    sub = [FILING, FILING.replace("a1", "a2").replace("10-Q", "8-K"), FILING.replace("a1", "a3").replace(
        "2018-05-01 16:31:00.0", "")]
    filings, _, counts = make(tmp_path, [], sub=sub)
    assert filings["adsh"].to_list() == ["a1"]
    assert counts["not_10k_10q"] == 1 and counts["no_acceptance_time"] == 1


def test_quote_characters_in_names_do_not_break_the_table(tmp_path):
    filings, _, _ = make(tmp_path, [], sub=[FILING.replace("APPLE INC", 'THE "BEST" CO')])
    assert filings["name"].to_list() == ['THE "BEST" CO']


def test_quarters():
    assert sec.quarters("2017q3", "2018q1") == ["2017q3", "2017q4", "2018q1"]
    with pytest.raises(ValueError, match="not a quarter"):
        sec.quarters("2017", "2018q1")


def test_download_needs_a_contact(tmp_path):
    with pytest.raises(ValueError, match="email"):
        sec.download(["2018q1"], tmp_path, "nobody")


def test_a_damaged_download_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(sec, "_get", lambda url, contact: b"PK\x03\x04 cut off")
    with pytest.raises(zipfile.BadZipFile):
        sec.download(["2018q1"], tmp_path, "me@example.com")
    assert list(tmp_path.iterdir()) == []
