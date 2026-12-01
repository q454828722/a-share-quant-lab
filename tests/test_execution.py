from datetime import date, datetime

from contracts.models import (
    PortfolioState,
    Position,
    SecurityId,
    Side,
    StrategyParams,
    TargetPlan,
    TargetPosition,
)
from strategy_core.execution import ExecutionStateMachine

NOW = datetime(2024, 1, 3, 10)
ONE = SecurityId("600000.SH")
TWO = SecurityId("000001.SZ")


def test_buys_are_cash_fitted_and_targets_remain_frozen() -> None:
    plan = TargetPlan(date(2024, 1, 2), date(2024, 1, 1), (TargetPosition(ONE, 1, 1_000, 1_000, 10, 1),), 1)
    machine = ExecutionStateMachine(StrategyParams(target_count=1, minimum_valid_targets=1))
    orders = machine.generate(plan, PortfolioState(NOW, 2_010, {}), NOW, 0)
    assert [(order.side, order.target_shares) for order in orders] == [(Side.BUY, 200)]
    assert plan.targets[0].executable_shares == 1_000
    assert machine.diagnostics[0]["fitted_shares"] == 200


def test_keep_existing_is_a_no_rebalance_guard() -> None:
    plan = TargetPlan(date(2024, 1, 2), date(2024, 1, 1), (), 0, True)
    position = Position(ONE, 1_000, 1_000, 10, 10)
    machine = ExecutionStateMachine(StrategyParams(target_count=1, minimum_valid_targets=1))

    orders = machine.generate(plan, PortfolioState(NOW, 0, {ONE: position}), NOW, 0)

    assert orders == ()


def test_extension_never_produces_stale_buy_and_sells_unwanted_first() -> None:
    plan = TargetPlan(date(2024, 1, 2), date(2024, 1, 1), (TargetPosition(ONE, 1, 500, 500, 10, 1),), 1)
    positions = {
        ONE: Position(ONE, 1_000, 1_000, 10, 10),
        TWO: Position(TWO, 500, 500, 10, 10),
    }
    machine = ExecutionStateMachine(StrategyParams(target_count=1, minimum_valid_targets=1))
    orders = machine.generate(plan, PortfolioState(NOW, 0, positions), NOW, 5)
    assert [order.security for order in orders] == [TWO, ONE]
    assert all(order.side is Side.SELL for order in orders)


GOLD = SecurityId("518880.SH")
NASDAQ = SecurityId("513100.SH")


def _explicit_plan(**diagnostics: object) -> TargetPlan:
    targets = (TargetPosition(ONE, 1, 500, 500, 10, 1), TargetPosition(NASDAQ, 2, 10_000, 10_000, 6.0, 0),
               TargetPosition(GOLD, 3, 4_000, 4_000, 4.0, 0))
    return TargetPlan(date(2022, 1, 4), date(2021, 12, 31), targets, 3, False, dict(diagnostics))


def _orders(plan: TargetPlan, positions: dict[SecurityId, Position], day_index: int, cash: float = 0.0) -> list[tuple[str, Side, int]]:
    machine = ExecutionStateMachine(StrategyParams(target_count=1, minimum_valid_targets=1))
    orders = machine.generate(plan, PortfolioState(NOW, cash, positions), NOW, day_index)
    return [(order.security.code, order.side, order.target_shares) for order in orders]


def test_frozen_target_emits_no_order_after_a_one_to_five_split() -> None:
    # 513100.SH split 1:5 on 2022-01-14: a target frozen at 10,000 shares now holds 50,000.
    # Day index 8 is in the liquidation extension, where "holding - target" used to be sold.
    plan = _explicit_plan(frozen_target_securities=("513100.SH", "518880.SH"))
    positions = {
        ONE: Position(ONE, 500, 500, 10, 10),
        NASDAQ: Position(NASDAQ, 50_000, 50_000, 1.2, 1.2),
        GOLD: Position(GOLD, 4_000, 4_000, 4.0, 4.0),
    }
    for day_index in (0, 4, 5, 8, 24):
        assert _orders(plan, positions, day_index, cash=1_000_000.0) == []
    # Without the key the same state sells 4/5 of the position (the error this guards against).
    unguarded = _orders(_explicit_plan(), positions, 8)
    assert unguarded == [("513100.SH", Side.SELL, 40_000)]
    # A frozen target is never bought either, even when the holding is below the frozen count.
    short = {**positions, NASDAQ: Position(NASDAQ, 2_000, 2_000, 6.0, 6.0)}
    assert _orders(plan, short, 0, cash=1_000_000.0) == []


def test_window_only_target_trades_in_the_window_and_never_in_the_extension() -> None:
    plan = _explicit_plan(window_only_target_securities=("513100.SH", "518880.SH"))
    positions = {
        ONE: Position(ONE, 900, 900, 10, 10),
        NASDAQ: Position(NASDAQ, 50_000, 50_000, 1.2, 1.2),
        GOLD: Position(GOLD, 1_000, 1_000, 4.0, 4.0),
    }
    in_window = _orders(plan, positions, 0, cash=1_000_000.0)
    assert ("513100.SH", Side.SELL, 40_000) in in_window
    assert ("518880.SH", Side.BUY, 3_000) in in_window
    # Extension: the stock overweight still sells, the satellites do not trade.
    assert _orders(plan, positions, 5, cash=1_000_000.0) == [("600000.SH", Side.SELL, 400)]


def test_orders_are_unchanged_when_both_explicit_keys_are_absent_or_empty() -> None:
    positions = {
        ONE: Position(ONE, 900, 900, 10, 10),
        TWO: Position(TWO, 300, 300, 10, 10),
        NASDAQ: Position(NASDAQ, 50_000, 50_000, 1.2, 1.2),
    }
    machine = ExecutionStateMachine(StrategyParams(target_count=1, minimum_valid_targets=1))
    for day_index in (0, 5):
        bare = machine.generate(_explicit_plan(), PortfolioState(NOW, 50_000.0, positions), NOW, day_index)
        empty = machine.generate(
            _explicit_plan(frozen_target_securities=(), window_only_target_securities=()),
            PortfolioState(NOW, 50_000.0, positions), NOW, day_index)
        assert bare == empty
    window = [(o.security.code, o.side, o.target_shares)
              for o in machine.generate(_explicit_plan(), PortfolioState(NOW, 50_000.0, positions), NOW, 0)]
    # Hand-checked historical output: unwanted first, then overweights by code, then buys by rank.
    assert window == [("000001.SZ", Side.SELL, 300), ("513100.SH", Side.SELL, 40_000), ("600000.SH", Side.SELL, 400),
                      ("518880.SH", Side.BUY, 4_000)]
