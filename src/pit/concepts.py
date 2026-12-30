"""The accounting lines we use, and the XBRL tags that report them.

Companies use different tags for the same line, and change tags over time. Tags
are listed in order of preference; one filing contributes at most one value per
(concept, period, length).
"""
from __future__ import annotations

FLOW, STOCK = "flow", "stock"    # measured over a period, or at its end

CONCEPTS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    # concept: (kind, unit, tags)
    "revenue": (FLOW, "USD", (
        "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet")),
    "gross_profit": (FLOW, "USD", ("GrossProfit",)),
    "net_income": (FLOW, "USD", ("NetIncomeLoss", "ProfitLoss")),
    "cash_flow": (FLOW, "USD", (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations")),
    "assets": (STOCK, "USD", ("Assets",)),
    "equity": (STOCK, "USD", (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")),
    "shares": (STOCK, "shares", (
        "EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding")),
}

TAG_RANK = {tag: (concept, rank) for concept, (_, _, tags) in CONCEPTS.items() for rank, tag in enumerate(tags)}
