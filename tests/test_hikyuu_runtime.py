from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
from pathlib import Path

import pytest

from adapters.hikyuu.runtime import HikyuuBroker, HikyuuUnavailableError
from adapters.hikyuu.spike.capabilities import probe_hikyuu
from adapters.reference.broker import ReferenceBroker
from contracts.models import (
    Bar,
    CorporateActionEvent,
    DailyMarketState,
    EvidenceStatus,
    ExecutionPhase,
    FillEvent,
    OrderIntent,
    ReconciliationStatus,
    SecurityId,
    Side,
    StrategyParams,
)


def test_runtime_requires_a_real_hikyuu_installation() -> None:
    """An unavailable native dependency must not turn into a Python simulator."""
    report = probe_hikyuu()
    if report.capabilities["import"].supported:
        pytest.skip("Hikyuu installed: exercised by the runtime integration suite")
    with pytest.raises(HikyuuUnavailableError, match="no Python-account fallback"):
        HikyuuBroker(10_000)


def test_native_transfer_fee_and_flat_dividend_withholding(tmp_path: Path) -> None:
    if not probe_hikyuu().capabilities["import"].supported:
        pytest.skip("Hikyuu is unavailable")
    params = StrategyParams(transfer_fee_rate=.00002, dividend_withholding_rate=.2)
    broker = HikyuuBroker(20_000, params, registry_dir=tmp_path)
    security, moment = SecurityId("600000.SH"), datetime(2023, 1, 2, 10)
    broker.begin_day(moment.date())
    bar = Bar(security, moment, 10, 11, 9, 10, 100_000, 1_000_000)
    state = DailyMarketState(security, moment.date(), False, False, 11, 9, 100_000_000)
    broker.submit(OrderIntent("fee-buy", moment, security, Side.BUY, 1000, ExecutionPhase.BUY))
    fill = broker.process(moment, {security: bar}, {security: state})[0]
    assert fill.transfer_fee == pytest.approx(fill.price * fill.shares * .00002, abs=.01)
    before = broker.portfolio(moment).cash
    assert before == pytest.approx(20_000 - fill.price * fill.shares - fill.total_cost, abs=.01)
    day = date(2023, 1, 3)
    broker.begin_day(day)
    broker.apply_corporate_action(CorporateActionEvent(
        security, day, cash_per_share=1., available_date=moment.date(), payment_date=day,
        market_effective_date=day, evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
        reconciliation_status=ReconciliationStatus.EXACT))
    assert broker.portfolio(datetime.combine(day, datetime.min.time())).cash - before == pytest.approx(800.)


def test_real_trade_manager_costs_and_corporate_actions(tmp_path: Path) -> None:
    if not probe_hikyuu().capabilities["import"].supported:
        pytest.skip("Hikyuu cannot write its required user log in this environment")
    security = SecurityId("600000.SH")
    params = StrategyParams(target_count=1, minimum_valid_targets=1)
    broker = HikyuuBroker(200_000, params, registry_dir=tmp_path)

    def execute(moment: datetime, side: Side, shares: int, order_id: str) -> FillEvent:
        broker.begin_day(moment.date())
        broker.submit(OrderIntent(order_id, moment, security, side, shares,
                                  ExecutionPhase.BUY if side is Side.BUY else ExecutionPhase.SELL))
        bars = {security: Bar(security, moment, 10, 10, 10, 10, 10_000, 100_000)}
        states = {security: DailyMarketState(security, moment.date(), False, False, 11, 9, 100_000_000)}
        return broker.process(moment, bars, states)[0]

    assert execute(datetime(2020, 1, 2, 10), Side.BUY, 200, "buy").commission == 5
    broker.begin_day(date(2020, 1, 3))
    event = CorporateActionEvent(
        security,
        date(2020, 1, 3),
        0.5,
        0.1,
        available_date=date(2020, 1, 2),
        evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
        reconciliation_status=ReconciliationStatus.EXACT,
        payment_date=date(2020, 1, 3),
        listing_date=date(2020, 1, 3),
        market_effective_date=date(2020, 1, 3),
    )
    broker.apply_corporate_action(event)
    state = broker.portfolio(datetime(2020, 1, 3, 9))
    assert state.cash == pytest.approx(198_093.0)
    assert state.positions[security].shares == 220
    assert state.positions[security].average_cost == pytest.approx(9.1, abs=0.01)
    old_tax = execute(datetime(2023, 8, 27, 10), Side.SELL, 100, "old-tax")
    new_tax = execute(datetime(2023, 8, 28, 10), Side.SELL, 100, "new-tax")
    assert old_tax.stamp_tax == pytest.approx(old_tax.price * old_tax.shares * 0.001)
    assert new_tax.stamp_tax == pytest.approx(new_tax.price * new_tax.shares * 0.0005)


def test_hikyuu_missing_available_date_fails_closed(tmp_path: Path) -> None:
    if not probe_hikyuu().capabilities["import"].supported:
        pytest.skip("Hikyuu is unavailable")
    security = SecurityId("600000.SH")
    day = date(2020, 1, 6)
    broker = HikyuuBroker(10_000, StrategyParams(target_count=1, minimum_valid_targets=1), registry_dir=tmp_path)
    broker.begin_day(day)
    event = CorporateActionEvent(security, day, cash_per_share=0.5, market_effective_date=day)
    with pytest.raises((ValueError, RuntimeError), match="available_date"):
        broker.apply_corporate_action(event)


def _with_market_effective_date(event: CorporateActionEvent, value: date) -> CorporateActionEvent:
    return replace(event, market_effective_date=value)


def test_reference_and_hikyuu_share_corporate_action_date_and_holding_semantics(tmp_path: Path) -> None:
    if not probe_hikyuu().capabilities["import"].supported:
        pytest.skip("Hikyuu is unavailable")

    security = SecurityId("600000.SH")
    purchase_day = date(2020, 1, 2)
    legal_ex_date = date(2020, 1, 4)  # Saturday; explicit effective date is Monday.
    effective_date = date(2020, 1, 6)
    payment_date = date(2020, 1, 8)
    listing_date = date(2020, 1, 10)
    params = StrategyParams(target_count=1, minimum_valid_targets=1)
    reference = ReferenceBroker(200_000, params)
    hikyuu = HikyuuBroker(200_000, params, registry_dir=tmp_path)

    def buy(broker: object) -> None:
        moment = datetime.combine(purchase_day, datetime.min.time()).replace(hour=10)
        bars = {security: Bar(security, moment, 10, 10, 10, 10, 10_000, 100_000)}
        states = {security: DailyMarketState(security, purchase_day, False, False, 11, 9, 100_000_000)}
        broker.begin_day(purchase_day)  # type: ignore[attr-defined]
        broker.submit(OrderIntent("buy", moment, security, Side.BUY, 200, ExecutionPhase.BUY))  # type: ignore[attr-defined]
        assert broker.process(moment, bars, states)  # type: ignore[attr-defined]

    buy(reference)
    buy(hikyuu)
    event = _with_market_effective_date(
        CorporateActionEvent(
            security,
            legal_ex_date,
            cash_per_share=0.5,
            bonus_ratio=0.5,
            available_date=date(2020, 1, 3),
            payment_date=payment_date,
            listing_date=listing_date,
            evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
            reconciliation_status=ReconciliationStatus.EXACT,
        ),
        effective_date,
    )

    reference.begin_day(legal_ex_date)
    hikyuu.begin_day(legal_ex_date)
    with pytest.raises(ValueError, match="market effective date"):
        reference.apply_corporate_action(event)
    with pytest.raises((ValueError, RuntimeError), match="market effective date"):
        hikyuu.apply_corporate_action(event)

    # The event is delivered on its explicit market date.  Payment and listing
    # remain independent: cash becomes spendable only on payment_date and free
    # shares become holdings/closeable only on listing_date.
    reference.begin_day(effective_date)
    hikyuu.begin_day(effective_date)
    ref_before = reference.portfolio(datetime.combine(effective_date, datetime.min.time()))
    hky_before = hikyuu.portfolio(datetime.combine(effective_date, datetime.min.time()))
    reference.apply_corporate_action(event)
    hikyuu.apply_corporate_action(event)
    ref_effective = reference.portfolio(datetime.combine(effective_date, datetime.min.time()))
    hky_effective = hikyuu.portfolio(datetime.combine(effective_date, datetime.min.time()))
    assert ref_effective.positions[security].shares == ref_before.positions[security].shares
    assert hky_effective.positions[security].shares == hky_before.positions[security].shares
    assert ref_effective.cash == pytest.approx(ref_before.cash)
    assert hky_effective.cash == pytest.approx(hky_before.cash)

    assert event.cash_credit_date == payment_date
    assert event.share_credit_date == listing_date
    reference.begin_day(payment_date)
    hikyuu.begin_day(payment_date)
    ref_paid = reference.portfolio(datetime.combine(payment_date, datetime.min.time()))
    hky_paid = hikyuu.portfolio(datetime.combine(payment_date, datetime.min.time()))
    assert ref_paid.positions[security].shares == 200
    assert hky_paid.positions[security].shares == 200
    assert ref_paid.positions[security].closeable_shares == 200
    assert hky_paid.positions[security].closeable_shares == 200
    assert ref_paid.cash == pytest.approx(ref_before.cash + 100.0)
    assert hky_paid.cash == pytest.approx(hky_before.cash + 100.0)
    assert ref_paid.corporate_action_receivables[0].share_count == 100
    assert hky_paid.corporate_action_receivables[0].share_count == 100

    reference.begin_day(listing_date)
    hikyuu.begin_day(listing_date)
    ref_listed = reference.portfolio(datetime.combine(listing_date, datetime.min.time()))
    hky_listed = hikyuu.portfolio(datetime.combine(listing_date, datetime.min.time()))
    assert ref_listed.positions[security].shares == 300
    assert hky_listed.positions[security].shares == 300
    assert ref_listed.positions[security].closeable_shares == 300
    assert hky_listed.positions[security].closeable_shares == 300
    assert ref_listed.corporate_action_receivables == ()
    assert hky_listed.corporate_action_receivables == ()
