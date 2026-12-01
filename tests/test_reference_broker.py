from dataclasses import replace
from datetime import date, datetime

import pytest

from adapters.reference.broker import ReferenceBroker
from contracts.instruments import InstrumentRegistry
from contracts.models import (
    Bar,
    CorporateActionEvent,
    CorporateActionKind,
    DailyMarketState,
    EvidenceStatus,
    ExecutionPhase,
    OrderIntent,
    ReconciliationStatus,
    SecurityId,
    Side,
)
from strategy_core.domain import validate_position

type _MarketData = tuple[SecurityId, datetime, dict[SecurityId, Bar], dict[SecurityId, DailyMarketState]]


def _market(day: date) -> _MarketData:
    security = SecurityId("000001.SZ")
    timestamp = datetime.combine(day, datetime.min.time()).replace(hour=9, minute=30)
    return security, timestamp, {security: Bar(security, timestamp, 10, 10, 10, 10, 1_000, 10_000)}, {security: DailyMarketState(security, day, False, False, None, None, 1_000_000)}


def test_cash_conservation_and_t_plus_one() -> None:
    day = date(2023, 8, 25)
    security, timestamp, bars, states = _market(day)
    broker = ReferenceBroker(2_000)
    broker.begin_day(day)
    broker.submit(OrderIntent("buy", timestamp, security, Side.BUY, 100, ExecutionPhase.BUY))
    fill = broker.process(timestamp, bars, states)[0]
    assert abs(broker.portfolio(timestamp).cash + fill.price * 100 + fill.commission - 2_000) < 1e-9
    broker.submit(OrderIntent("sell", timestamp, security, Side.SELL, 100, ExecutionPhase.SELL))
    broker.process(timestamp, bars, states)
    assert broker.rejections()[-1].reason.value == "t_plus_one"


def test_stamp_tax_boundary() -> None:
    security = SecurityId("000001.SZ")
    before, after = date(2023, 8, 25), date(2023, 8, 28)
    broker = ReferenceBroker(10_000)
    for i, day in enumerate((before, after)):
        security, timestamp, bars, states = _market(day)
        broker.begin_day(day)
        if i == 0:
            broker.submit(OrderIntent("buy", timestamp, security, Side.BUY, 100, ExecutionPhase.BUY))
            broker.process(timestamp, bars, states)
        else:
            broker.submit(OrderIntent("sell", timestamp, security, Side.SELL, 100, ExecutionPhase.SELL))
            fill = broker.process(timestamp, bars, states)[0]
            assert fill.stamp_tax == fill.price * 100 * 0.0005


def test_rights_issue_is_declined_and_audited() -> None:
    security = SecurityId("601988.SH")
    opening_day = date(2010, 11, 10)
    broker = ReferenceBroker(10_000)
    broker.begin_day(opening_day)
    _, timestamp, _bars, _states = _market(opening_day)
    bars = {security: Bar(security, timestamp, 10, 10, 10, 10, 10_000, 100_000)}
    states = {security: DailyMarketState(security, opening_day, False, False, None, None, 1_000_000)}
    broker.submit(OrderIntent("buy", timestamp, security, Side.BUY, 200, ExecutionPhase.BUY))
    broker.process(timestamp, bars, states)

    ex_date = date(2010, 11, 11)
    broker.begin_day(ex_date)
    before = broker.portfolio(datetime(2010, 11, 11, 9)).cash
    event = _with_market_effective_date(
        CorporateActionEvent(
            security,
            ex_date,
            action_id="601988-rights-2010",
            kinds=frozenset({CorporateActionKind.RIGHTS_ISSUE}),
            rights_ratio=0.1,
            rights_price=2.36,
            available_date=date(2010, 10, 29),
            record_date=date(2010, 11, 2),
            evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
            reconciliation_status=ReconciliationStatus.EXACT,
        ),
        ex_date,
    )
    application = broker.apply_corporate_action(event)
    after = broker.portfolio(datetime(2010, 11, 11, 9)).cash

    assert application.rights_entitled_shares == 20
    assert application.rights_subscribed_shares == 0
    assert application.rights_declined_shares == 20
    assert application.disposition == "declined_by_policy"
    assert application.cash_before == application.cash_after == before == after
    assert application.held_before == application.held_after == 200
    assert application.conservation_delta == 0
    assert broker.corporate_action_applications() == (application,)


def _with_market_effective_date(event: CorporateActionEvent, value: date) -> CorporateActionEvent:
    return replace(event, market_effective_date=value)


def _scheduled_event(
    security: SecurityId,
    *,
    ex_date: date,
    market_effective_date: date,
    available_date: date | None,
    cash_per_share: float = 0.0,
    bonus_ratio: float = 0.0,
    payment_date: date | None = None,
    listing_date: date | None = None,
) -> CorporateActionEvent:
    return _with_market_effective_date(
        CorporateActionEvent(
            security,
            ex_date,
            cash_per_share=cash_per_share,
            bonus_ratio=bonus_ratio,
            available_date=available_date,
            payment_date=payment_date,
            listing_date=listing_date,
            evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
            reconciliation_status=ReconciliationStatus.EXACT,
        ),
        market_effective_date,
    )


def test_event_must_be_applied_on_explicit_market_effective_date() -> None:
    security = SecurityId("000001.SZ")
    legal_ex_date = date(2024, 1, 6)  # Saturday; the first market date is Monday.
    market_effective_date = date(2024, 1, 8)
    broker = ReferenceBroker(10_000)
    broker.begin_day(legal_ex_date)
    event = _scheduled_event(
        security,
        ex_date=legal_ex_date,
        market_effective_date=market_effective_date,
        available_date=date(2024, 1, 5),
        cash_per_share=0.5,
        payment_date=market_effective_date,
    )

    with pytest.raises(ValueError, match="market effective date"):
        broker.apply_corporate_action(event)
    assert broker.portfolio(datetime.combine(legal_ex_date, datetime.min.time())).cash == 10_000

    broker.begin_day(market_effective_date)
    application = broker.apply_corporate_action(event)
    assert application.ex_date == legal_ex_date


def test_missing_available_date_fails_closed_instead_of_using_ex_date() -> None:
    security = SecurityId("000001.SZ")
    day = date(2024, 1, 8)
    broker = ReferenceBroker(10_000)
    broker.begin_day(day)
    event = _scheduled_event(
        security,
        ex_date=day,
        market_effective_date=day,
        available_date=None,
        cash_per_share=0.5,
        payment_date=day,
    )

    with pytest.raises(ValueError, match="available_date"):
        broker.apply_corporate_action(event)


def test_failed_reconciliation_cannot_be_applied_even_with_primary_evidence() -> None:
    security = SecurityId("000001.SZ")
    day = date(2024, 1, 8)
    broker = ReferenceBroker(10_000)
    broker.begin_day(day)
    event = replace(
        _scheduled_event(
            security,
            ex_date=day,
            market_effective_date=day,
            available_date=date(2024, 1, 5),
            cash_per_share=0.5,
            payment_date=day,
        ),
        reconciliation_status=ReconciliationStatus.FAILED,
    )

    with pytest.raises(ValueError, match="reconciliation"):
        broker.apply_corporate_action(event)


def test_payment_and_listing_dates_gate_cash_and_free_shares() -> None:
    security = SecurityId("000001.SZ")
    purchase_day = date(2024, 1, 2)
    ex_date = date(2024, 1, 3)
    payment_date = date(2024, 1, 5)
    listing_date = date(2024, 1, 8)
    broker = ReferenceBroker(10_000)
    broker.begin_day(purchase_day)
    _, timestamp, bars, states = _market(purchase_day)
    broker.submit(OrderIntent("buy", timestamp, security, Side.BUY, 100, ExecutionPhase.BUY))
    broker.process(timestamp, bars, states)
    before_cash = broker.portfolio(timestamp).cash

    broker.begin_day(ex_date)
    event = _scheduled_event(
        security,
        ex_date=ex_date,
        market_effective_date=ex_date,
        available_date=date(2023, 12, 29),
        cash_per_share=0.5,
        bonus_ratio=0.5,
        payment_date=payment_date,
        listing_date=listing_date,
    )
    broker.apply_corporate_action(event)
    ex_state = broker.portfolio(datetime.combine(ex_date, datetime.min.time()))
    assert ex_state.cash == pytest.approx(before_cash)
    assert ex_state.positions[security].shares == 100

    broker.begin_day(payment_date)
    paid_state = broker.portfolio(datetime.combine(payment_date, datetime.min.time()))
    assert paid_state.cash == pytest.approx(before_cash + 50.0)
    assert paid_state.positions[security].shares == 100

    broker.begin_day(listing_date)
    listed_state = broker.portfolio(datetime.combine(listing_date, datetime.min.time()))
    assert listed_state.positions[security].shares == 150
    assert listed_state.positions[security].closeable_shares == 150


def test_pure_cash_dividend_is_receivable_until_explicit_payment_date() -> None:
    security = SecurityId("000001.SZ")
    purchase_day = date(2024, 1, 2)
    effective_date = date(2024, 1, 3)
    payment_date = date(2024, 1, 5)
    broker = ReferenceBroker(10_000)
    broker.begin_day(purchase_day)
    _, timestamp, bars, states = _market(purchase_day)
    broker.submit(OrderIntent("buy", timestamp, security, Side.BUY, 100, ExecutionPhase.BUY))
    broker.process(timestamp, bars, states)
    spendable_before = broker.portfolio(timestamp).cash

    broker.begin_day(effective_date)
    broker.apply_corporate_action(
        _scheduled_event(
            security,
            ex_date=effective_date,
            market_effective_date=effective_date,
            available_date=date(2023, 12, 29),
            cash_per_share=0.5,
            payment_date=payment_date,
        )
    )
    pending = broker.portfolio(datetime.combine(effective_date, datetime.min.time()))
    assert pending.cash == pytest.approx(spendable_before)
    assert pending.receivable_value == pytest.approx(50.0)
    assert pending.corporate_action_receivables[0].cash_amount == pytest.approx(50.0)
    assert pending.corporate_action_receivables[0].share_count == 0

    broker.begin_day(payment_date)
    paid = broker.portfolio(datetime.combine(payment_date, datetime.min.time()))
    assert paid.cash == pytest.approx(spendable_before + 50.0)
    assert paid.corporate_action_receivables == ()


def test_pure_share_distribution_is_receivable_until_explicit_listing_date() -> None:
    security = SecurityId("000001.SZ")
    purchase_day = date(2024, 1, 2)
    effective_date = date(2024, 1, 3)
    listing_date = date(2024, 1, 8)
    broker = ReferenceBroker(10_000)
    broker.begin_day(purchase_day)
    _, timestamp, bars, states = _market(purchase_day)
    broker.submit(OrderIntent("buy", timestamp, security, Side.BUY, 100, ExecutionPhase.BUY))
    broker.process(timestamp, bars, states)

    broker.begin_day(effective_date)
    broker.apply_corporate_action(
        _scheduled_event(
            security,
            ex_date=effective_date,
            market_effective_date=effective_date,
            available_date=date(2023, 12, 29),
            bonus_ratio=0.5,
            listing_date=listing_date,
        )
    )
    pending = broker.portfolio(datetime.combine(effective_date, datetime.min.time()))
    assert pending.positions[security].shares == 100
    assert pending.positions[security].closeable_shares == 100
    assert pending.corporate_action_receivables[0].share_count == 50

    broker.begin_day(listing_date)
    listed = broker.portfolio(datetime.combine(listing_date, datetime.min.time()))
    assert listed.positions[security].shares == 150
    assert listed.positions[security].closeable_shares == 150
    assert listed.corporate_action_receivables == ()


def test_300319_shape_without_settlement_dates_remains_permanently_pending() -> None:
    security = SecurityId("300319.SZ")
    purchase_day = date(2017, 6, 16)
    effective_date = date(2017, 6, 19)
    broker = ReferenceBroker(100_000)
    broker.begin_day(purchase_day)
    timestamp = datetime(2017, 6, 16, 9, 30)
    bars = {security: Bar(security, timestamp, 31.3, 31.3, 31.3, 31.3, 1_000, 31_300)}
    states = {security: DailyMarketState(security, purchase_day, False, False, None, None, 1_000_000)}
    broker.submit(OrderIntent("buy-300319", timestamp, security, Side.BUY, 100, ExecutionPhase.BUY))
    broker.process(timestamp, bars, states)
    spendable_before = broker.portfolio(timestamp).cash

    event = CorporateActionEvent(
        security,
        effective_date,
        cash_per_share=0.1380387,
        transfer_ratio=1.9719819,
        available_date=date(2017, 6, 12),
        payment_date=None,
        listing_date=None,
        evidence_status=EvidenceStatus.SECONDARY_CORROBORATED,
        reconciliation_status=ReconciliationStatus.EXACT,
        market_effective_date=effective_date,
    )
    assert event.cash_credit_date is None
    assert event.share_credit_date is None

    broker.begin_day(effective_date)
    application = broker.apply_corporate_action(event)
    assert application.disposition == "pending_settlement"
    for future_day in (date(2017, 6, 20), date(2018, 6, 19), date(2030, 1, 1)):
        broker.begin_day(future_day)
        state = broker.portfolio(datetime.combine(future_day, datetime.min.time()))
        assert state.cash == pytest.approx(spendable_before)
        assert state.positions[security].shares == 100
        assert state.positions[security].closeable_shares == 100
        assert state.corporate_action_receivables[0].cash_amount == pytest.approx(13.80387)
        assert state.corporate_action_receivables[0].share_count == 197


def test_unsupported_corporate_action_on_a_holding_fails_explicitly() -> None:
    security = SecurityId("000001.SZ")
    day = date(2020, 1, 2)
    broker = ReferenceBroker(10_000)
    broker.begin_day(day)
    _, timestamp, bars, states = _market(day)
    broker.submit(OrderIntent("buy", timestamp, security, Side.BUY, 100, ExecutionPhase.BUY))
    broker.process(timestamp, bars, states)
    broker.begin_day(date(2020, 1, 3))

    with pytest.raises(ValueError, match="unsupported corporate action"):
        broker.apply_corporate_action(
            _with_market_effective_date(
                CorporateActionEvent(
                    security,
                    date(2020, 1, 3),
                    kinds=frozenset({CorporateActionKind.STOCK_SPLIT}),
                    split_ratio=2.0,
                    available_date=date(2020, 1, 2),
                    evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
                    reconciliation_status=ReconciliationStatus.EXACT,
                ),
                date(2020, 1, 3),
            )
        )


def test_t0_sell_truncates_acquired_today() -> None:
    """Buy 300 -> sell 100 -> buy 100: every intermediate Position stays valid."""
    security = SecurityId("511010.SH")
    day = date(2024, 1, 2)
    timestamp = datetime.combine(day, datetime.min.time()).replace(hour=10)
    bar = Bar(security, timestamp, 10, 10, 10, 10, 10_000_000, 100_000_000)
    state = DailyMarketState(security, day, False, False, None, None, 1_000_000_000)
    broker = ReferenceBroker(
        100_000,
        instruments=InstrumentRegistry({"511010.SH": "BOND_ETF"}),
    )
    broker.begin_day(day)

    for order_id, side, shares in (
        ("buy-300", Side.BUY, 300),
        ("sell-100", Side.SELL, 100),
        ("buy-100", Side.BUY, 100),
    ):
        broker.submit(OrderIntent(order_id, timestamp, security, side, shares, ExecutionPhase.SELL))
        fills = broker.process(timestamp, {security: bar}, {security: state})
        assert len(fills) == 1
        validate_position(broker.portfolio(timestamp).positions[security])

    position = broker.portfolio(timestamp).positions[security]
    assert (position.shares, position.acquired_today) == (300, 300)
    assert broker.rejections() == ()
