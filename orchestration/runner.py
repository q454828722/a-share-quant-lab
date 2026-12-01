"""Calendar-driven deterministic backtest orchestration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, time
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

import strategies
from contracts.features import feature_port_for
from contracts.instruments import DEFAULT_INSTRUMENTS_PATH
from contracts.models import BacktestResult, Bar, PortfolioState, SecurityId, Side, TargetPlan
from contracts.ports import BrokerPort, MarketDataPort, MetricsPort
from contracts.strategy import FeatureAccessor, FutureDataError, Strategy, StrategyContext
from orchestration.config import BacktestConfig
from orchestration.schedule import RebalanceCalendar, bars_at, make_schedule
from portfolio import OverlayContext, PortfolioVolOverlay, exposure_for
from portfolio.conservation import ConservationChecker
from portfolio.daily_risk import DailyRiskControl
from portfolio.sleeve import DefensiveSleeve
from portfolio.valuation import CloseMarker
from reporting.artifacts import jsonable, publish
from reporting.benchmark import validate_benchmark
from reporting.metrics import MetricsEngine
from reporting.provenance import engine_provenance, logical_run_id
from strategy_core.execution import ExecutionStateMachine
from strategy_core.portfolio import TargetPlanner, follow_share_change


class BacktestRunner:
    """Run a monthly, PIT strategy through ports supplied by the caller.

    No system clock is consulted: every strategy timestamp is derived from the
    trading calendar.  ``broker`` is intentionally injected so the reference
    broker and production adapters share precisely the same orchestration.
    """

    def __init__(
        self,
        market_data: MarketDataPort,
        broker: BrokerPort,
        config: BacktestConfig,
        *,
        strategy: Strategy | None = None,
        target_planner: TargetPlanner | None = None,
        execution: ExecutionStateMachine | None = None,
        metrics: MetricsPort | None = None,
        formal_mode: bool = False,
    ) -> None:
        self.market_data = market_data
        self.broker = broker
        self.config = config
        self.strategy: Strategy = strategy or strategies.create(
            getattr(config, "strategy_name", None) or strategies.DEFAULT_STRATEGY, config.params,
            getattr(config, "strategy_options", None),
        )
        self.target_planner = target_planner or TargetPlanner(config.params)
        self.execution = execution or ExecutionStateMachine(config.params)
        self.metrics = metrics or MetricsEngine()
        self.formal_mode = formal_mode
        self.calendar = RebalanceCalendar(config.params)
        self.schedule = make_schedule(config.runtime, config.params)
        self._feature_port = feature_port_for(market_data)
        self._feature_cache: dict[str, tuple[Any, Any]] = {}
        self._future_violations: list[FutureDataError] = []
        self._equity_history: list[Mapping[str, Any]] = []
        self._runtime_diagnostics: list[Mapping[str, Any]] = []
        # Defensive ETF sleeve (params.defensive_etf): a target inside the same
        # account, traded through the injected broker like any other security.
        self.sleeve = DefensiveSleeve(market_data, config.params, self._record_diagnostic,
                                      buy_cost=getattr(self.execution, "buy_cost", None))
        self.execution.lot_size_for = self.sleeve.lot_size_for
        self._instruments_sha256: str | None = None
        self.conservation = ConservationChecker(broker, config.params, config.initial_cash, self._record_diagnostic)
        self.daily_risk = DailyRiskControl(market_data, broker, config.params, config.initial_cash,
                                           self._record_diagnostic, formal=formal_mode)
        self._closer = CloseMarker(market_data, broker, config.params, config.frequency, self._record_diagnostic)
        self._provenance = engine_provenance()
        self._attempt_id = uuid4().hex
        self._has_run = False

    @property
    def run_id(self) -> str:
        snapshot_id = self.market_data.snapshot_manifest().snapshot_id
        logical = logical_run_id(snapshot_id, self.config.runtime_config_id, self._provenance["code_sha256"])
        payload = f"{logical}:{self._attempt_id}".encode()
        return sha256(payload).hexdigest()

    def run(self) -> BacktestResult:
        if self._has_run:
            raise RuntimeError("a stateful runner may only execute once")
        self._has_run = True
        run_id = self.run_id
        snapshot = self.market_data.snapshot_manifest()
        try:
            result = self._run(run_id, snapshot.snapshot_id)
            publish(self.config.artifact_dir, "success", run_id,
                    {"run_id": run_id, "snapshot_id": snapshot.snapshot_id, "result": jsonable(result)})
            return result
        except Exception as exc:
            publish(self.config.artifact_dir, "failure", run_id,
                    {"run_id": run_id, "snapshot_id": snapshot.snapshot_id,
                     "error_type": type(exc).__name__, "error": str(exc)})
            raise

    def _run(self, run_id: str, snapshot_id: str) -> BacktestResult:
        days = tuple(self.market_data.trading_days(self.config.start, self.config.end))
        if not days:
            raise ValueError("backtest has no trading days")
        plans: list[TargetPlan] = []
        equity: list[Mapping[str, Any]] = []
        self._equity_history = equity  # consumed by drawdown/hybrid risk modes
        active_plan: TargetPlan | None = None
        plan_day_index = 0
        prior_month: tuple[int, int] | None = None
        booking_dates: list[str] = []  # one entry per application record: the session it was booked in
        # Opening balances are the shadow ledger's previous-close state.  A
        # fresh account equals initial_cash/empty; tests may preload positions.
        opening = self.broker.portfolio(datetime.combine(days[0], time(0)))
        self.conservation.seed(opening.cash, opening.positions)

        for day in days:
            # Counted before begin_day: delayed credits settle (and append records) there.
            booked = len(self.broker.corporate_action_applications())
            self.broker.begin_day(day)
            # Corporate actions are effective before any morning valuation/order.
            opening = self.broker.portfolio(datetime.combine(day, time(9, 30)))
            held = opening.positions
            etf_securities = dict(held)
            for receivable in opening.corporate_action_receivables:
                if receivable.share_count > 0:
                    etf_securities.setdefault(receivable.security, None)
            # Stocks first, then registered ETFs; each sequence is ordered by
            # security code so the account applies events deterministically.
            for event in self.market_data.corporate_actions(day):
                if not self.formal_mode and event.security not in held:
                    continue
                self.broker.apply_corporate_action(event)
            for event in self.sleeve.corporate_actions(day, etf_securities):
                applied = self.broker.apply_corporate_action(event)
                if active_plan is None or not active_plan.diagnostics.get("window_only_target_securities"):
                    continue
                # A split inside the execution window must not turn a window-only
                # target into an overweight (it would sell 4/5 of 513100.SH after a 1:5 split).
                followed = follow_share_change(active_plan, applied.security, applied.held_before,
                                               applied.held_after, self.config.params.board_lot)
                if followed is not active_plan:
                    active_plan = followed
                    self._record_diagnostic("window_target_follows_share_change", day, security=applied.security.code,
                                            held_before=applied.held_before, held_after=applied.held_after)

            period = self.calendar.period(day)
            selected_today = False
            if period != prior_month:
                prior_month = period
                active_plan = self._make_plan(day)
                plans.append(active_plan)
                plan_day_index = 0
                selected_today = True

            if self.config.params.daily_risk_control:
                risk_plan = self._daily_risk_plan(day, active_plan, selected_today=selected_today)
                if risk_plan is not None:
                    active_plan = risk_plan
                    plans.append(risk_plan)
                    plan_day_index = 0

            if active_plan is not None:
                maximum = self.config.params.execution_window_days + self.config.params.liquidation_extension_days
                if plan_day_index < maximum:
                    self._execute_day(day, active_plan, plan_day_index)
                    plan_day_index += 1

            self.broker.close_day(day)
            marked = self._mark_close(day)
            self.conservation.check(day, marked)
            marked_etfs = dict(marked.positions)
            for receivable in marked.corporate_action_receivables:
                if receivable.share_count > 0:
                    marked_etfs.setdefault(receivable.security, None)
            for security in self.sleeve.missing_daily_rows(day, marked_etfs):
                self._record_diagnostic("etf_missing_daily_row", day, security=security.code)
            for code in self.sleeve.incomplete_daily_rows(day, marked_etfs, active_plan):
                self._record_diagnostic("etf_incomplete_daily_row", day, security=code)
            row: dict[str, Any] = {
                "date": day,
                "equity": marked.total_value,
                "etf_value": self.sleeve.etf_value(marked),
                "cash": marked.cash,
                "receivable_value": marked.receivable_value,
                "tax_liability": marked.tax_liability,
                "tax_paid": marked.tax_paid,
            }
            mark = getattr(self.strategy, "mark", None)
            if mark is not None:  # optional per-leg columns from the strategy; none changes nothing
                row.update(mark(marked) or {})
            equity.append(row)
            new_records = len(self.broker.corporate_action_applications()) - booked
            booking_dates.extend([day.isoformat()] * new_records)

        fills = tuple(self.broker.fills())
        orders = tuple(self.broker.orders())
        benchmark_start = self.market_data.previous_trading_day(days[0])
        benchmark = self.market_data.benchmark_prices(benchmark_start, self.config.end)
        validate_benchmark(self.market_data, benchmark, days, formal=self.formal_mode, end=self.config.end,
                           record=self._record_diagnostic)
        metadata: dict[str, Any] = {
                "config_id": self.config.config_id, "trading_days": len(days),
                "artifact_status": "success", "runtime_diagnostics": tuple(self._runtime_diagnostics),
                "engine_provenance": self._provenance, "attempt_id": self._attempt_id,
                "runtime_config_id": self.config.runtime_config_id,
                "logical_run_id": logical_run_id(snapshot_id, self.config.runtime_config_id, self._provenance["code_sha256"]),
                "valuation_policy": self.config.params.stale_valuation_policy,
                "benchmark_return_kind": self.config.runtime.get("benchmark_return_kind", "price"),
                "excess_return_kind": "cumulative_return_difference_not_alpha",
                "run_mode": "formal" if self.formal_mode else "personal_research",
                "input_manifest": getattr(self, "_snapshot_manifest", None),
                "corporate_action_booking_dates": tuple(booking_dates),
                "research_assumptions": {
                    "historical_replay_not_new_holdout": True,
                    "account_tax_model": self.config.params.account_tax_model,
                    "dividend_withholding_rate": self.config.params.dividend_withholding_rate,
                    "transfer_fee_rate": self.config.params.transfer_fee_rate,
                    "economic_certification_required": self.formal_mode,
                    "benchmark_complete": not any(item["kind"] == "benchmark_incomplete" for item in self._runtime_diagnostics),
                },
        }
        if self.config.params.defensive_etf:
            metadata["instruments_sha256"] = self._instrument_table_sha256()
            metadata["defensive_etf_in_account"] = True
        return BacktestResult(
            run_id, snapshot_id, self.config.params,
            self.metrics.calculate(equity, benchmark, fills, plans, orders=orders, initial_cash=self.config.initial_cash),
            tuple(equity), tuple(plans), fills, tuple(self.broker.rejections()),
            metadata,
            tuple(self.broker.corporate_action_applications()), orders,
        )

    def _instrument_table_sha256(self) -> str:
        """Content hash of the human-confirmed instrument-rule table."""
        if self._instruments_sha256 is not None:
            return self._instruments_sha256
        configured = self.config.runtime.get("instruments_path")
        path = Path(configured) if configured else DEFAULT_INSTRUMENTS_PATH
        if path.is_file():
            self._instruments_sha256 = sha256(path.read_bytes()).hexdigest()
        else:
            payload = repr(sorted(self.sleeve.instruments.assignments.items())).encode()
            self._instruments_sha256 = sha256(payload).hexdigest()
        return self._instruments_sha256

    def _daily_risk_plan(self, day: date, active: TargetPlan | None, selected_today: bool = False) -> TargetPlan | None:
        return self.daily_risk.plan(day, active, self._equity_history, selected_today)

    def _features_for(self, asof: date) -> FeatureAccessor:
        """As-of guarded feature accessor (shared cache, failure diagnostics, formal-mode strictness)."""
        return FeatureAccessor(self._feature_port, asof, strict=self.formal_mode,
                               record=self._record_diagnostic, cache=self._feature_cache,
                               violations=self._future_violations)

    def _make_plan(self, execution_day: date) -> TargetPlan:
        signal_day = self.market_data.previous_trading_day(execution_day)
        # The plan is sized from cash and the prior session's persisted closing
        # marks. Reading the execution day's close here would be a future leak.
        portfolio = self.broker.portfolio(datetime.combine(execution_day, time(9, 30)))
        held_codes = tuple(sec.code for sec, pos in portfolio.positions.items() if pos.shares > 0)
        self._future_violations.clear()
        selection = self.strategy.select(StrategyContext(
            asof_date=signal_day, execution_day=execution_day, held_codes=held_codes,
            strict=self.formal_mode, features=self._features_for(signal_day), portfolio=portfolio,
        ))
        if self._future_violations:  # a strategy may have swallowed the error; the run still fails
            raise self._future_violations[0]
        if selection.dates is None and not selection.dates_required:
            # The runner knows the dates; a strategy without payload snapshots need not.
            selection = replace(selection, dates=(execution_day, signal_day))
        if selection.reason is not None:
            self._record_diagnostic(selection.reason, signal_day)
        securities = [candidate.security for candidate in selection.selected]
        quality_gate = getattr(self.market_data, "require_formal_quality", None)
        if self.formal_mode and quality_gate is not None:
            quality_gate(signal_day, tuple(set(securities) | set(portfolio.positions)))
        # Sizing and execution must observe the same configured intraday bar.
        # The prior session supplies the portfolio marks; the execution-day bar
        # is only used as the frozen reference price for this plan.
        prices = self.schedule.reference_prices(securities, signal_day, execution_day, self.market_data,
                                                self.config.frequency, self._bars_at)
        exposure = exposure_for(self._overlay_context(signal_day, securities))
        plan = self.target_planner.plan(selection, prices, portfolio, signal_date=execution_day,
                                        asof_date=signal_day, risk_exposure=exposure)
        return self.sleeve.attach_target(
            plan, portfolio, schedule=self.schedule, signal_day=signal_day, execution_day=execution_day,
            frequency=self.config.frequency, bars_at=self._bars_at,
        )

    def _portfolio_vol_exposure(self, asof: date, securities: Sequence[SecurityId]) -> float | None:
        return PortfolioVolOverlay().exposure(self._overlay_context(asof, securities))

    def _overlay_context(self, asof: date, securities: Sequence[SecurityId] = ()) -> OverlayContext:
        return OverlayContext(asof=asof, params=self.config.params, market_data=self.market_data,
                              record=self._record_diagnostic, formal=self.formal_mode,
                              equity_history=self._equity_history, initial_cash=self.config.initial_cash,
                              securities=securities)

    def _industry_map(self, asof: date) -> Mapping[str, str] | None:
        """Compatibility entry (``workflow/calibrate_selection.py``): the strategy's industry map for ``asof``."""
        provider = getattr(self.strategy, "legacy_industry_map", None)
        if provider is None:
            return None
        return provider(self._features_for, asof)

    def _execute_day(self, day: date, plan: TargetPlan, day_index: int) -> None:
        portfolio = self.broker.portfolio(datetime.combine(day, time(9, 30)))
        securities = sorted(set(portfolio.positions) | {target.security for target in plan.targets}, key=lambda s: s.code)
        states = self.market_data.daily_market_state(securities, day)
        schedule = self.schedule
        if day_index < self.config.params.execution_window_days:
            bars = self._bars_at(securities, day, schedule.bar_time)
            # Sell intents execute against the configured rebalance bar. Process
            # them before producing buys so cash and holdings are real, not projected.
            sell_orders = [order for order in self.execution.generate(plan, portfolio, schedule.sell_decision(day), day_index) if order.side is Side.SELL]
            for order in sell_orders: self.broker.submit(order)
            self.broker.process(schedule.sell_fill(day), bars, states)
            post_sell = self.broker.portfolio(schedule.sell_fill(day))
            # Actual post-sell cash only. The order is timestamped at the
            # stock-sell fill instant (never the earlier 09:35 decision time).
            etf_sells = self.sleeve.sell_orders(plan, post_sell, day, day_index, bars, schedule.sell_fill(day))
            for order in etf_sells: self.broker.submit(order)
            if etf_sells: self.broker.process(schedule.sell_fill(day), bars, states)
            post_sell = self.broker.portfolio(schedule.sell_fill(day))
            if plan.diagnostics.get("sell_only"):
                return
            buy_fill = schedule.buy_fill_time()
            if schedule.refetch_bars_for_buy:
                bars = self._bars_at(securities, day, buy_fill)
            buy_orders = [order for order in self.execution.generate(plan, post_sell, schedule.buy_decision(day), day_index)
                          if order.side is Side.BUY]
            for order in buy_orders: self.broker.submit(order)
            buy_time = datetime.combine(day, buy_fill)
            self.broker.process(buy_time, bars, states)
            # Re-size the ETF on the post-stock-fill account and submit it at the
            # same buy timestamp (the intraday view still exposes today's open only).
            etf_buys = self.sleeve.buy_orders(plan, self.broker.portfolio(buy_time), day, day_index, bars, buy_time,
                                              allow=not etf_sells, rejections=self.broker.rejections())
            if etf_buys:
                for order in etf_buys: self.broker.submit(order)
                self.broker.process(buy_time, bars, states)
        else:
            retry_time = datetime.combine(day, schedule.retry_time)
            bars = self._bars_at(securities, day, schedule.retry_time)
            orders = self.execution.generate(plan, portfolio, schedule.retry_decision(day), day_index)
            for order in orders:  # RETRY state machine emits sells only; the ETF never buys.
                self.broker.submit(order)
            self.broker.process(retry_time, bars, states)
            post_retry = self.broker.portfolio(retry_time)
            # The liquidation-extension sale is timestamped at the retry fill
            # instant; with no stock buys left only a frozen-target overweight sells.
            etf_sells = self.sleeve.sell_orders(plan, post_retry, day, day_index, bars, retry_time)
            for order in etf_sells: self.broker.submit(order)
            if etf_sells: self.broker.process(retry_time, bars, states)

    def _mark_close(self, day: date) -> PortfolioState:
        return self._closer.mark(day)

    def _bars_at(self, securities: Sequence[SecurityId], day: date, value: time) -> Mapping[SecurityId, Bar]:
        return bars_at(self.market_data, self.schedule, self.config.frequency, securities, day, value)

    def _record_diagnostic(self, kind: str, value: date, **details: Any) -> None:
        self._runtime_diagnostics.append({"kind": kind, "date": value.isoformat(), **details})


def run_backtest(values: Mapping[str, Any] | BacktestConfig) -> BacktestResult:
    """Lazy compatibility entry point used by the CLI."""
    from orchestration.factory import run_backtest as assemble_and_run

    return assemble_and_run(values)
