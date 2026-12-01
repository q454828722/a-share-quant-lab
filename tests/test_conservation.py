"""Daily independent cash/holding conservation (red line)."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from shutil import rmtree
from typing import cast
from uuid import uuid4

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
from contracts.ports import MarketDataPort
from orchestration.config import BacktestConfig
from orchestration.runner import BacktestRunner
from portfolio.conservation import CASH_TOLERANCE, ConservationChecker, ConservationViolation

SEC = SecurityId("600000.SH")
DAY = date(2024, 1, 2)
TS = datetime.combine(DAY, time(10))
ARTIFACT_ROOT = Path("artifacts/conservation")


def _bar(security: SecurityId, day: date, price: float = 10.0) -> tuple[Bar, DailyMarketState]:
    timestamp = datetime.combine(day, time(10))
    bar = Bar(security, timestamp, price, price, price, price, 10_000_000, 100_000_000)
    state = DailyMarketState(security, day, False, False, None, None, 1_000_000_000)
    return bar, state


def _trade(
    broker: object,
    *,
    day: date = DAY,
    security: SecurityId = SEC,
    side: Side = Side.BUY,
    shares: int = 100,
    price: float = 10.0,
    order_id: str = "trade",
) -> object:
    broker.begin_day(day)  # type: ignore[attr-defined]
    timestamp = datetime.combine(day, time(10))
    bar, state = _bar(security, day, price)
    phase = ExecutionPhase.BUY if side is Side.BUY else ExecutionPhase.SELL
    broker.submit(  # type: ignore[attr-defined]
        OrderIntent(order_id, timestamp, security, side, shares, phase)
    )
    fills = broker.process(timestamp, {security: bar}, {security: state})  # type: ignore[attr-defined]
    assert len(fills) == 1, broker.rejections()  # type: ignore[attr-defined]
    return fills[0]


def _seed(checker: ConservationChecker, broker: object, day: date = DAY) -> None:
    opening = broker.portfolio(datetime.combine(day, time(0)))  # type: ignore[attr-defined]
    checker.seed(opening.cash, opening.positions)


def _reference_case() -> tuple[ReferenceBroker, ConservationChecker]:
    params = StrategyParams(commission_rate=0.0, min_commission=0.0, slippage_rate=0.0)
    broker = ReferenceBroker(100_000, params)
    checker = ConservationChecker(broker, params, 100_000)
    _seed(checker, broker)
    _trade(broker)
    return broker, checker


# ---------------------------------------------------------------------------
# 1. A persistent 0.009/day error must accumulate, not be re-absorbed daily.
# ---------------------------------------------------------------------------


def test_nine_mills_per_day_accumulate_until_fixed_tolerance_trips() -> None:
    params = StrategyParams()
    broker = ReferenceBroker(100_000, params)
    checker = ConservationChecker(broker, params, 100_000)
    _seed(checker, broker)

    violation_day: int | None = None
    for offset in range(100):
        day = DAY + timedelta(days=offset)
        broker.begin_day(day)
        broker._cash += 0.009  # simulate a small persistent account error
        try:
            checker.check(day, broker.portfolio(datetime.combine(day, time(15))))
        except ConservationViolation as exc:
            violation_day = offset
            assert "cash_gap" in str(exc)
            break

    assert violation_day is not None, "cumulative 0.90 error was never detected"
    assert violation_day == 5, f"tolerance absorbed too much: violation on day {violation_day}"
    assert checker.max_cash_gap > CASH_TOLERANCE


def test_reseeding_cannot_rebase_the_shadow_ledger() -> None:
    broker, checker = _reference_case()
    checker.check(DAY, broker.portfolio(TS))
    broker._cash += 0.20
    _seed(checker, broker)  # a second seed is deliberately ignored
    with pytest.raises(ConservationViolation, match="cash_gap"):
        checker.check(DAY, broker.portfolio(TS))


# ---------------------------------------------------------------------------
# 2. Zero-cash applications must not widen the cash allowance.
# ---------------------------------------------------------------------------


def test_zero_cash_applications_do_not_inflate_tolerance() -> None:
    params = StrategyParams()
    broker = ReferenceBroker(100_000, params)
    checker = ConservationChecker(broker, params, 100_000)
    _seed(checker, broker)
    broker.begin_day(DAY)
    for index in range(100):
        security = SecurityId(f"6001{index:02d}.SH")
        application = broker.apply_corporate_action(
            CorporateActionEvent(
                security,
                DAY,
                action_id=f"zero-cash-{index}",
                available_date=DAY,
                market_effective_date=DAY,
                evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
                reconciliation_status=ReconciliationStatus.EXACT,
            )
        )
        assert application.cash_dividend == 0
        assert application.disposition == "not_held"
    assert len(broker.corporate_action_applications()) == 100

    # 100 zero-cash records are clean on their own.
    checker.check(DAY, broker.portfolio(TS))

    # A single +0.50 tamper still far exceeds the fixed 0.05 allowance; the
    # former per-record tolerance would have allowed 0.51 here.
    broker._cash += 0.50
    with pytest.raises(ConservationViolation, match="cash_gap"):
        checker.check(DAY, broker.portfolio(TS))


# ---------------------------------------------------------------------------
# 3. Tamper the broker account itself, not just the PortfolioState argument.
# ---------------------------------------------------------------------------


def test_tampering_broker_cash_object_is_detected() -> None:
    broker, checker = _reference_case()
    broker._cash += 1.0
    with pytest.raises(ConservationViolation, match="cash_gap"):
        checker.check(DAY, broker.portfolio(TS))


def test_tampering_broker_position_object_is_detected() -> None:
    broker, checker = _reference_case()
    position = broker._positions[SEC]
    broker._positions[SEC] = replace(position, shares=position.shares + 100)
    with pytest.raises(ConservationViolation, match="share_gaps"):
        checker.check(DAY, broker.portfolio(TS))


# ---------------------------------------------------------------------------
# 4. A missing fill must not be silently ignored.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("removed", ["fill", "journal"])
def test_a_missing_fill_is_detected(removed: str) -> None:
    broker, checker = _reference_case()
    if removed == "fill":
        del broker._fills[-1]
    else:
        del broker._cash_journal[-1]
    with pytest.raises(ConservationViolation, match="cash journal"):
        checker.check(DAY, broker.portfolio(TS))


def test_journal_amount_is_cross_checked_not_trusted() -> None:
    broker, checker = _reference_case()
    entry = broker._cash_journal[-1]
    broker._cash_journal[-1] = replace(entry, amount=entry.amount + 1.0)
    with pytest.raises(ConservationViolation, match="amount does not match"):
        checker.check(DAY, broker.portfolio(TS))


# ---------------------------------------------------------------------------
# 5. Dividend tax must be replayed.  Skipping it must fail concretely.
# ---------------------------------------------------------------------------


class _NoTaxReplayChecker(ConservationChecker):
    """A deliberately broken checker: credits the dividend but ignores tax."""

    def _replay_tax(self, value: float, amount: float) -> float:
        return value


def _run_tax_dividend_scenario(checker_type: type[ConservationChecker]) -> ConservationChecker:
    params = StrategyParams(
        account_tax_model="cn_individual_fifo",
        commission_rate=0.0,
        min_commission=0.0,
        slippage_rate=0.0,
    )
    broker = ReferenceBroker(20_000, params)
    checker = checker_type(broker, params, 20_000)
    _seed(checker, broker, date(2014, 6, 1))

    purchase_day = date(2014, 6, 1)
    _trade(broker, day=purchase_day, shares=1_000, price=10.0, order_id="buy")
    broker.close_day(purchase_day)
    checker.check(purchase_day, broker.portfolio(datetime(2014, 6, 1, 15)))
    assert checker.max_cash_gap == 0.0

    dividend_day = date(2014, 6, 2)
    broker.begin_day(dividend_day)
    broker.apply_corporate_action(
        CorporateActionEvent(
            SEC,
            dividend_day,
            cash_per_share=1.0,
            record_date=dividend_day,
            available_date=dividend_day,
            market_effective_date=dividend_day,
            payment_date=dividend_day,
            evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
            reconciliation_status=ReconciliationStatus.EXACT,
        )
    )
    broker.close_day(dividend_day)
    checker.check(dividend_day, broker.portfolio(datetime(2014, 6, 2, 15)))
    # The tax was collected immediately after the dividend application; the
    # journal must preserve that order rather than lumping tax at day end.
    assert [entry.kind for entry in broker.cash_journal()] == [
        "fill", "application", "tax",
    ]
    assert broker.tax_payments() == (50.0,)
    return checker


def test_cash_dividend_tax_is_replayed_on_the_clean_path() -> None:
    checker = _run_tax_dividend_scenario(ConservationChecker)
    # 1,000 shares x 1.00 CNY gross, 5% withholding (2014 regime) = 50 tax.
    assert checker.max_cash_gap == 0.0


def test_skipping_dividend_tax_replay_fails() -> None:
    with pytest.raises(ConservationViolation, match="cash_gap"):
        _run_tax_dividend_scenario(_NoTaxReplayChecker)


# ---------------------------------------------------------------------------
# 6. Hikyuu clean path: buy + sell + corporate action, rounded per movement.
# ---------------------------------------------------------------------------


@pytest.fixture
def hikyuu_registry(tmp_path: Path) -> Path:
    """Keep Hikyuu CSVs inside the allowed C3 workspace when it exists."""
    root = ARTIFACT_ROOT if ARTIFACT_ROOT.is_dir() else tmp_path
    path = root / f"pytest-hikyuu-{uuid4().hex}"
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        rmtree(path, ignore_errors=True)


@pytest.mark.parametrize("account", ["reference", "hikyuu"])
def test_both_accounts_pass_conservation(account: str, hikyuu_registry: Path) -> None:
    """The original clean-path smoke test, kept for both adapters."""
    params = StrategyParams(commission_rate=0.0, min_commission=0.0, slippage_rate=0.0)
    if account == "reference":
        broker: object = ReferenceBroker(100_000, params)
    else:
        if not probe_hikyuu().capabilities["import"].supported:
            pytest.skip("Hikyuu is unavailable")
        broker = HikyuuBroker(100_000, params, registry_dir=hikyuu_registry)
    checker = ConservationChecker(broker, params, 100_000)
    _seed(checker, broker)
    _trade(broker)
    checker.check(DAY, broker.portfolio(TS))  # type: ignore[attr-defined]
    broker.close_day(DAY)  # type: ignore[attr-defined]
    assert checker.max_cash_gap <= CASH_TOLERANCE


def test_hikyuu_buy_sell_and_dividend_stay_within_fixed_tolerance(
    hikyuu_registry: Path,
) -> None:
    if not probe_hikyuu().capabilities["import"].supported:
        pytest.skip("Hikyuu is unavailable")
    params = StrategyParams()  # non-zero commission/slippage exercises rounding
    broker = HikyuuBroker(100_000, params, registry_dir=hikyuu_registry)
    checker = ConservationChecker(broker, params, 100_000)
    _seed(checker, broker)

    for day, side, shares, price, order_id in (
        (date(2024, 1, 2), Side.BUY, 200, 10.13, "hk-buy"),
        (date(2024, 1, 3), Side.SELL, 100, 10.37, "hk-sell"),
    ):
        _trade(broker, day=day, side=side, shares=shares, price=price, order_id=order_id)
        broker.close_day(day)
        checker.check(day, broker.portfolio(datetime.combine(day, time(15))))

    dividend_day = date(2024, 1, 4)
    broker.begin_day(dividend_day)
    application = broker.apply_corporate_action(
        CorporateActionEvent(
            SEC,
            dividend_day,
            cash_per_share=0.5,
            available_date=date(2024, 1, 3),
            market_effective_date=dividend_day,
            payment_date=dividend_day,
            evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
            reconciliation_status=ReconciliationStatus.EXACT,
        )
    )
    assert application.cash_dividend == pytest.approx(50.0)
    broker.close_day(dividend_day)
    checker.check(dividend_day, broker.portfolio(datetime.combine(dividend_day, time(15))))

    assert [entry.kind for entry in broker.cash_journal()] == [
        "fill", "fill", "application",
    ]
    assert checker.max_cash_gap <= CASH_TOLERANCE


def test_hikyuu_tax_payments_replay_in_actual_order(hikyuu_registry: Path) -> None:
    """2014 dividend withholding then an early-sale top-up, both at their real times."""
    if not probe_hikyuu().capabilities["import"].supported:
        pytest.skip("Hikyuu is unavailable")
    params = StrategyParams(
        account_tax_model="cn_individual_fifo",
        commission_rate=0.0,
        min_commission=0.0,
        slippage_rate=0.0,
    )
    broker = HikyuuBroker(50_000, params, registry_dir=hikyuu_registry)
    checker = ConservationChecker(broker, params, 50_000)
    _seed(checker, broker, date(2014, 6, 1))

    purchase_day = date(2014, 6, 1)
    _trade(broker, day=purchase_day, shares=1_000, price=10.0, order_id="hk-tax-buy")
    broker.close_day(purchase_day)
    checker.check(purchase_day, broker.portfolio(datetime(2014, 6, 1, 15)))

    dividend_day = date(2014, 6, 2)
    broker.begin_day(dividend_day)
    broker.apply_corporate_action(
        CorporateActionEvent(
            SEC,
            dividend_day,
            cash_per_share=1.0,
            record_date=dividend_day,
            available_date=dividend_day,
            market_effective_date=dividend_day,
            payment_date=dividend_day,
            evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
            reconciliation_status=ReconciliationStatus.EXACT,
        )
    )
    broker.close_day(dividend_day)
    checker.check(dividend_day, broker.portfolio(datetime(2014, 6, 2, 15)))

    sale_day = date(2014, 6, 3)
    _trade(broker, day=sale_day, side=Side.SELL, shares=1_000, price=12.0, order_id="hk-tax-sell")
    broker.close_day(sale_day)
    checker.check(sale_day, broker.portfolio(datetime(2014, 6, 3, 15)))

    assert [entry.kind for entry in broker.cash_journal()] == [
        "fill", "application", "tax", "fill", "tax",
    ]
    assert len(broker.tax_payments()) == 2
    assert sum(broker.tax_payments()) == pytest.approx(200.0)
    assert broker.portfolio(datetime(2014, 6, 3, 15)).tax_paid == pytest.approx(200.0)
    assert checker.max_cash_gap <= CASH_TOLERANCE


# ---------------------------------------------------------------------------
# 7. The ordinary runner path never trips the checker.
# ---------------------------------------------------------------------------


def test_runner_path_is_clean() -> None:
    from tests.test_runner import _Market

    params = StrategyParams(
        target_count=1,
        minimum_valid_targets=1,
        min_listing_days=1,
        min_avg_money_20d=1,
        min_trade_value=1,
        max_single_weight=1,
    )
    config = BacktestConfig(
        start=DAY, end=date(2024, 1, 3), initial_cash=2_000, params=params
    )
    runner = BacktestRunner(
        cast(MarketDataPort, _Market()), ReferenceBroker(2_000, params), config
    )
    result = runner.run()
    assert result.equity
    assert result.fills
    assert runner.conservation.max_cash_gap == 0.0
