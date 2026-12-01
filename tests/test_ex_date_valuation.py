"""股票除权日早盘估值：入账公司行为后，9:30 总资产应等于前一日收盘权益。

零红利税口径。修正前股票估值价在除权日不折算，9:30 总资产虚高
“持股数 ×（每股现金 + 送转比例 × 前收盘）”，定仓预算跟着虚高。
ETF 的同一条路径由 tests/test_multi_asset.py 覆盖。
"""

from __future__ import annotations

from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import pytest

from adapters.hikyuu.runtime import HikyuuBroker
from adapters.hikyuu.spike.capabilities import probe_hikyuu
from adapters.reference.broker import ReferenceBroker
from contracts.models import (
    Bar,
    CorporateActionEvent,
    DailyMarketState,
    EvidenceStatus,
    ExecutionPhase,
    OrderIntent,
    ReconciliationStatus,
    SecurityId,
    Side,
    StrategyParams,
)

STOCK = SecurityId("600000.SH")
BUY_DAY, EX_DAY, LISTING_DAY = date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 5)
PRIOR_CLOSE = 20.0
CASH_PER_SHARE, SHARE_RATIO = 0.2, 0.7  # 10 送 7 派 2 元
EX_REFERENCE = (PRIOR_CLOSE - CASH_PER_SHARE) / (1 + SHARE_RATIO)


def _broker(kind: str, tmp_path: Path) -> Any:
    params = StrategyParams(dividend_withholding_rate=0.0)
    if kind == "reference":
        return ReferenceBroker(100_000, params)
    if not probe_hikyuu().capabilities["import"].supported:
        pytest.skip("Hikyuu is unavailable")
    return HikyuuBroker(100_000, params, registry_dir=tmp_path)


def _hold_until_ex_day(broker: Any) -> float:
    """买入 1000 股、按前收盘 20 元估值，返回前一日收盘权益。"""
    moment = datetime.combine(BUY_DAY, time(10))
    broker.begin_day(BUY_DAY)
    broker.submit(OrderIntent("buy", moment, STOCK, Side.BUY, 1_000, ExecutionPhase.BUY))
    bars = {STOCK: Bar(STOCK, moment, 10, 10, 10, 10, 1_000_000, 10_000_000)}
    states = {STOCK: DailyMarketState(STOCK, BUY_DAY, False, False, 11, 9, 1_000_000_000)}
    assert len(broker.process(moment, bars, states)) == 1
    broker.mark_to_market({STOCK: PRIOR_CLOSE})
    broker.close_day(BUY_DAY)
    return broker.portfolio(datetime.combine(BUY_DAY, time(15))).total_value


def _event(listing_date: date) -> CorporateActionEvent:
    return CorporateActionEvent(
        STOCK,
        EX_DAY,
        cash_per_share=CASH_PER_SHARE,
        bonus_ratio=SHARE_RATIO,
        record_date=BUY_DAY,
        available_date=BUY_DAY,
        payment_date=EX_DAY,
        listing_date=listing_date,
        market_effective_date=EX_DAY,
        accounting_date=EX_DAY,
        evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
        reconciliation_status=ReconciliationStatus.EXACT,
    )


@pytest.mark.parametrize("kind", ["reference", "hikyuu"])
def test_stock_ex_date_opening_value_equals_prior_close_equity(kind: str, tmp_path: Path) -> None:
    broker = _broker(kind, tmp_path)
    prior_equity = _hold_until_ex_day(broker)

    broker.begin_day(EX_DAY)
    broker.apply_corporate_action(_event(EX_DAY))
    opening = broker.portfolio(datetime.combine(EX_DAY, time(9, 30)))

    assert opening.positions[STOCK].shares == 1_700
    assert opening.positions[STOCK].last_price == pytest.approx(EX_REFERENCE)
    assert opening.receivable_value == 0.0
    assert opening.total_value == pytest.approx(prior_equity, abs=0.01)
    # 修正前这里多出 1000 × (0.2 + 0.7 × 20) = 14,200 元。
    assert opening.total_value < prior_equity + 1.0


@pytest.mark.parametrize("kind", ["reference", "hikyuu"])
def test_stock_ex_date_deferred_listing_marks_receivable_at_ex_reference(
    kind: str, tmp_path: Path
) -> None:
    broker = _broker(kind, tmp_path)
    prior_equity = _hold_until_ex_day(broker)

    broker.begin_day(EX_DAY)
    broker.apply_corporate_action(_event(LISTING_DAY))
    opening = broker.portfolio(datetime.combine(EX_DAY, time(9, 30)))

    # 送股未上市：持仓仍 1000 股，700 股应收按折算后的价格计。
    assert opening.positions[STOCK].shares == 1_000
    assert opening.positions[STOCK].last_price == pytest.approx(EX_REFERENCE)
    (receivable,) = opening.corporate_action_receivables
    assert receivable.share_count == 700
    assert receivable.mark_price == pytest.approx(EX_REFERENCE)
    assert opening.total_value == pytest.approx(prior_equity, abs=0.01)

    # 到账日结算后（收盘重估之前）总资产不变。
    broker.close_day(EX_DAY)
    broker.begin_day(LISTING_DAY)
    listed = broker.portfolio(datetime.combine(LISTING_DAY, time(9, 30)))
    assert listed.positions[STOCK].shares == 1_700
    assert listed.receivable_value == 0.0
    assert listed.total_value == pytest.approx(prior_equity, abs=0.01)


def test_stock_not_held_leaves_marks_untouched() -> None:
    """未持有的股票走 not_held 分支，不产生估值价。"""
    broker = ReferenceBroker(100_000, StrategyParams())
    broker.begin_day(EX_DAY)
    application = broker.apply_corporate_action(_event(EX_DAY))
    assert application.disposition == "not_held"
    assert STOCK not in broker._marks
