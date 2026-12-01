"""partial_fill：超出单根 K 线 / 日均额容量的委托按整手截断部分成交，余量在执行窗口后续日顺延。"""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest

from adapters.execution_checks import capacity_shares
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
    RejectReason,
    SecurityId,
    Side,
    StrategyParams,
    TargetPlan,
    TargetPosition,
)
from strategy_core.execution import ExecutionStateMachine

SEC = SecurityId("600000.SH")
BIG_ADV = 1e12


def _params(partial: bool = True) -> StrategyParams:
    return StrategyParams(target_count=1, minimum_valid_targets=1, partial_fill=partial)


def _hikyuu_ok() -> bool:
    return probe_hikyuu().capabilities["import"].supported


@pytest.fixture(params=["reference", "hikyuu"])
def make(request: pytest.FixtureRequest, tmp_path: Path):  # type: ignore[no-untyped-def]
    def factory(cash: float = 1_000_000, partial: bool = True):  # type: ignore[no-untyped-def]
        if request.param == "reference":
            return ReferenceBroker(cash, _params(partial))
        if not _hikyuu_ok():
            pytest.skip("Hikyuu is unavailable")
        from adapters.hikyuu.runtime import HikyuuBroker
        return HikyuuBroker(cash, _params(partial), registry_dir=tmp_path)
    return factory


def _trade(broker, moment: datetime, side: Side, shares: int, *, volume: float = 1e9,  # type: ignore[no-untyped-def]
           adv: float = BIG_ADV, price: float = 10.0, up: float | None = None, down: float | None = None,
           order_id: str | None = None, begin: bool = True):
    if begin:
        broker.begin_day(moment.date())
    broker.submit(OrderIntent(order_id or f"{side.value}-{moment:%Y%m%d%H%M}", moment, SEC, side, shares,
                              ExecutionPhase.BUY if side is Side.BUY else ExecutionPhase.SELL))
    bars = {SEC: Bar(SEC, moment, price, price, price, price, volume, volume * price)}
    states = {SEC: DailyMarketState(SEC, moment.date(), False, False, up, down, adv)}
    return broker.process(moment, bars, states)


def _held(broker, moment: datetime) -> int:  # type: ignore[no-untyped-def]
    position = broker.portfolio(moment).positions.get(SEC)
    return position.shares if position is not None else 0


def test_bar_cap_truncates_to_whole_lots_and_exhausts_the_bar(make) -> None:  # type: ignore[no-untyped-def]
    broker = make()
    moment = datetime(2024, 1, 2, 10)
    # 单根 K 线 4_550 股 × 10% = 455 股 → 截断到 400 股整手。
    fills = _trade(broker, moment, Side.BUY, 1_200, volume=4_550)
    assert [f.shares for f in fills] == [400]
    assert _held(broker, moment) == 400
    # 同一根 K 线剩余 55 股，不足一手：拒单，原因为容量。
    assert _trade(broker, moment, Side.BUY, 500, volume=4_550, begin=False, order_id="again") == ()
    assert broker.rejections()[-1].reason is RejectReason.ADV_CAPACITY
    assert sum(f.shares for f in broker.fills()) == 400


def test_daily_adv_cap_truncates_and_accumulates_within_the_day(make) -> None:  # type: ignore[no-untyped-def]
    broker = make()
    moment = datetime(2024, 1, 2, 10)
    # 日均额 2_500_000 × 1% = 25_000 元 / 10 元 = 2_500 股。
    assert [f.shares for f in _trade(broker, moment, Side.BUY, 3_000, adv=2_500_000)] == [2_500]
    later = datetime(2024, 1, 2, 10, 15)
    # 同日日均额额度已用完：后一根 K 线也不能再买。
    assert _trade(broker, later, Side.BUY, 100, adv=2_500_000, begin=False, order_id="later") == ()
    assert broker.rejections()[-1].reason is RejectReason.ADV_CAPACITY
    # 次日额度恢复。
    next_day = datetime(2024, 1, 3, 10)
    assert [f.shares for f in _trade(broker, next_day, Side.BUY, 500, adv=2_500_000)] == [500]


def test_default_off_keeps_all_or_nothing(make) -> None:  # type: ignore[no-untyped-def]
    broker = make(partial=False)
    moment = datetime(2024, 1, 2, 10)
    assert _trade(broker, moment, Side.BUY, 1_200, volume=4_550) == ()
    assert broker.rejections()[-1].reason is RejectReason.ADV_CAPACITY
    assert _held(broker, moment) == 0


def test_full_exit_odd_lot_is_truncated_then_finished(make) -> None:  # type: ignore[no-untyped-def]
    broker = make()
    assert [f.shares for f in _trade(broker, datetime(2020, 1, 2, 10), Side.BUY, 200)] == [200]
    day = date(2020, 1, 3)
    broker.begin_day(day)
    broker.apply_corporate_action(CorporateActionEvent(
        SEC, day, 0.0, 0.1, available_date=date(2020, 1, 2),
        evidence_status=EvidenceStatus.PRIMARY_VERIFIED, reconciliation_status=ReconciliationStatus.EXACT,
        payment_date=day, listing_date=day, market_effective_date=day))
    assert _held(broker, datetime(2020, 1, 3, 9)) == 220
    # 清仓 220 股，K 线容量 150 股：先卖整手 100，零股留在余量里。
    sell_day = datetime(2020, 1, 6, 10)
    assert [f.shares for f in _trade(broker, sell_day, Side.SELL, 220, volume=1_500)] == [100]
    assert _held(broker, sell_day) == 120
    # 次日余量 120 股（含 20 股零股）在容量内，整笔清仓成交。
    last = datetime(2020, 1, 7, 10)
    assert [f.shares for f in _trade(broker, last, Side.SELL, 120, volume=1_500)] == [120]
    assert _held(broker, last) == 0


def test_t_plus_one_still_applies_to_partially_bought_shares(make) -> None:  # type: ignore[no-untyped-def]
    broker = make()
    moment = datetime(2024, 1, 2, 10)
    assert [f.shares for f in _trade(broker, moment, Side.BUY, 1_000, volume=5_000)] == [500]
    later = datetime(2024, 1, 2, 10, 15)
    assert _trade(broker, later, Side.SELL, 500, begin=False, order_id="same-day-sell") == ()
    assert broker.rejections()[-1].reason is RejectReason.T_PLUS_ONE
    next_day = datetime(2024, 1, 3, 10)
    assert [f.shares for f in _trade(broker, next_day, Side.SELL, 500, volume=3_000)] == [300]
    assert _held(broker, next_day) == 200


def test_price_limits_reject_before_any_partial_fill(make) -> None:  # type: ignore[no-untyped-def]
    broker = make()
    moment = datetime(2024, 1, 2, 10)
    # 开盘即涨停：不因截断而买入。
    assert _trade(broker, moment, Side.BUY, 1_000, volume=5_000, up=10.0, down=9.0) == ()
    assert broker.rejections()[-1].reason is RejectReason.LIMIT_UP
    # 含滑点成交价超过涨停价同样拒绝。
    assert _trade(broker, moment, Side.BUY, 1_000, volume=5_000, up=10.005, down=9.0,
                  begin=False, order_id="slip-up") == ()
    assert broker.rejections()[-1].reason is RejectReason.LIMIT_UP
    assert [f.shares for f in _trade(broker, moment, Side.BUY, 1_000, volume=5_000, up=11.0, down=9.0,
                                     begin=False, order_id="ok")] == [500]
    sell = datetime(2024, 1, 3, 10)
    assert _trade(broker, sell, Side.SELL, 500, volume=5_000, up=11.0, down=10.0) == ()
    assert broker.rejections()[-1].reason is RejectReason.LIMIT_DOWN
    assert _held(broker, sell) == 500


def test_remainder_rolls_over_execution_window_days(make) -> None:  # type: ignore[no-untyped-def]
    """执行状态机每天按目标差额重新出单，部分成交的余量自动顺延到后续执行日。"""
    broker = make()
    machine = ExecutionStateMachine(_params())
    plan = TargetPlan(date(2024, 1, 1), date(2023, 12, 29), (TargetPosition(SEC, 1, 1_200, 1_200, 10.0, 1.0),), 1)
    filled = []
    for index, day in enumerate((date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4))):
        moment = datetime.combine(day, datetime.min.time()).replace(hour=10)
        broker.begin_day(day)
        for order in machine.generate(plan, broker.portfolio(moment), moment, index):
            broker.submit(order)
        bars = {SEC: Bar(SEC, moment, 10, 10, 10, 10, 5_000, 50_000)}
        states = {SEC: DailyMarketState(SEC, day, False, False, None, None, BIG_ADV)}
        filled.append(sum(f.shares for f in broker.process(moment, bars, states)))
    assert filled == [500, 500, 200]
    assert _held(broker, datetime(2024, 1, 4, 15)) == 1_200


def test_capacity_shares_takes_the_tightest_cap() -> None:
    moment = datetime(2024, 1, 2, 10)
    order = OrderIntent("o", moment, SEC, Side.BUY, 10_000, ExecutionPhase.BUY)
    bar = Bar(SEC, moment, 10, 10, 10, 10, 50_000, 500_000)
    state = DailyMarketState(SEC, moment.date(), False, False, None, None, 3_000_000)
    common = dict(bar_participation=0.1, adv_participation=0.01, board_lot=100)
    # 单根 K 线 5_000 股；日均额 30_000 元 → 3_000 股 → 取 3_000。
    assert capacity_shares(order, bar, state, used_bar_shares=0, requested_notional=0.0, **common) == 3_000
    # 日内已申报 12_550 元 → 剩 1_745 股 → 1_700。
    assert capacity_shares(order, bar, state, used_bar_shares=0, requested_notional=12_550.0, **common) == 1_700
    # 本根 K 线已用 4_000 股 → 剩 1_000 股。
    assert capacity_shares(order, bar, state, used_bar_shares=4_000, requested_notional=0.0, **common) == 1_000
    small = OrderIntent("s", moment, SEC, Side.SELL, 250, ExecutionPhase.SELL)
    # 整单可成交时不做整手截断（清仓零股）。
    assert capacity_shares(small, bar, state, used_bar_shares=0, requested_notional=0.0, **common) == 250
