"""Quickstart: run the whole engine on a synthetic market, no data files needed.

    python examples/quickstart.py                 # prints the metrics, writes artifacts/quickstart/
    python examples/quickstart.py --chart nav.png # also draws the equity curve (needs matplotlib)

What it shows
-------------
* ``SyntheticMarket`` is a complete in-memory data source: it implements the
  handful of methods the runner asks a market-data port for.  Plug your own data
  in by writing the same methods over your files or database (the DuckDB/Parquet
  adapter in ``adapters/duckdb`` is the full-size example).
* The strategy is the ``example_momentum`` package under ``strategies/``.
* Everything else is the framework: monthly schedule, target sizing in board
  lots, T+1, price limits, commissions and slippage, the execution window, the
  daily conservation check, metrics and the HTML report.

The prices are random walks from a fixed seed.  The numbers mean nothing about
any real market or any real strategy.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, cast

from adapters.reference.broker import ReferenceBroker
from contracts.models import (
    Bar,
    DailyMarketState,
    DataSnapshotManifest,
    FactorSnapshot,
    SecurityId,
    StrategyParams,
)
from contracts.ports import MarketDataPort
from orchestration.config import BacktestConfig
from orchestration.runner import BacktestRunner
from reporting.output import write_run_artifacts

BAR_TIMES = (time(9, 45), time(10, 0), time(14, 45), time(15, 0))


class SyntheticMarket:
    """Forty made-up main-board stocks following seeded random walks with a little trend persistence."""

    def __init__(self, start: date, end: date, count: int = 40, seed: int = 7) -> None:
        rng = random.Random(seed)
        warmup = start - timedelta(days=400)  # history before the first signal, for the look-back
        self.days = tuple(day for day in _weekdays(warmup, end))
        self.securities = tuple(SecurityId(f"{600000 + index:06d}.SH") for index in range(1, count + 1))
        self._index = {day: position for position, day in enumerate(self.days)}
        self._close: dict[str, list[float]] = {}
        self._open: dict[str, list[float]] = {}
        market_moves = [rng.gauss(0.0003, 0.009) for _ in self.days]  # the common market factor
        for security in self.securities:
            drift = rng.gauss(0.0, 0.0004)      # each stock has its own slow trend
            beta = rng.uniform(0.6, 1.4)
            vol = rng.uniform(0.008, 0.020)
            price, closes, opens = rng.uniform(5.0, 60.0), [], []
            for move in market_moves:
                gap = rng.gauss(0.0, vol / 3)
                opens.append(round(price * (1 + gap), 2))
                price = max(1.0, price * (1 + beta * move + drift + rng.gauss(0.0, vol)))
                closes.append(round(price, 2))
            self._close[security.code], self._open[security.code] = closes, opens

    # ---- calendar ---------------------------------------------------------
    def trading_days(self, start: date, end: date) -> tuple[date, ...]:
        return tuple(day for day in self.days if start <= day <= end)

    def previous_trading_day(self, value: date) -> date:
        return max(day for day in self.days if day < value)

    # ---- what a strategy may read (always as of a date) --------------------
    def factor_snapshot(self, asof: date | datetime) -> tuple[FactorSnapshot, ...]:
        day = asof.date() if isinstance(asof, datetime) else asof
        values = {"has_asof_market_row": True, "is_st": False, "suspend_type": None, "listed_days": 2000,
                  "liquid_days_20d": 20, "avg_amount_20d_yuan": 80_000_000.0}
        return tuple(FactorSnapshot(security, day, day, values) for security in self.securities)

    def adjusted_closes(self, securities: Sequence[SecurityId], asof: date, sessions: int) -> Mapping[str, Mapping[date, float]]:
        last = max(position for day, position in self._index.items() if day <= asof)
        window = self.days[max(0, last - sessions + 1): last + 1]
        return {s.code: {day: self._close[s.code][self._index[day]] for day in window} for s in securities}

    # ---- what the account needs --------------------------------------------
    def bars(self, securities: Sequence[SecurityId], start: datetime, end: datetime, frequency: str) -> list[Bar]:
        out: list[Bar] = []
        for security in securities:
            for day in self.trading_days(start.date(), end.date()):
                position = self._index[day]
                opened, closed = self._open[security.code][position], self._close[security.code][position]
                for step, moment in enumerate(BAR_TIMES, start=1):
                    stamp = datetime.combine(day, moment)
                    if start <= stamp <= end:
                        price = round(opened + (closed - opened) * step / len(BAR_TIMES), 2)
                        out.append(Bar(security, stamp, price, max(price, opened), min(price, opened), price,
                                       2_000_000, 2_000_000 * price))
        return out

    def daily_market_state(self, securities: Sequence[SecurityId], value: date) -> dict[SecurityId, DailyMarketState]:
        position = self._index[value]
        out = {}
        for security in securities:
            previous = self._close[security.code][max(0, position - 1)]
            out[security] = DailyMarketState(security, value, False, False, round(previous * 1.1, 2),
                                             round(previous * 0.9, 2), 80_000_000.0)
        return out

    def corporate_actions(self, value: date) -> tuple[Any, ...]:
        return ()

    def benchmark_prices(self, start: date, end: date) -> tuple[Mapping[str, object], ...]:
        """Equal-weight index of the whole universe, rebased to 1000."""
        first = self._index[self.trading_days(start, end)[0]]
        rows = []
        for day in self.trading_days(self.previous_trading_day(start), end):
            position = self._index[day]
            level = sum(self._close[s.code][position] / self._close[s.code][first] for s in self.securities)
            rows.append({"trade_date": day, "close": round(1000 * level / len(self.securities), 4)})
        return tuple(rows)

    def snapshot_manifest(self) -> DataSnapshotManifest:
        return DataSnapshotManifest("synthetic-seed-7", datetime(2020, 1, 1), (), self.days[-1])


def _weekdays(start: date, end: date) -> list[date]:
    days, day = [], start
    while day <= end:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def run(start: date, end: date, artifacts: Path) -> Any:
    params = StrategyParams(target_count=10, minimum_valid_targets=5, max_single_weight=0.12,
                            daily_risk_control=False, risk_mode="none")
    config = BacktestConfig(name="quickstart", start=start, end=end, initial_cash=1_000_000.0, params=params,
                            strategy_name="example_momentum",
                            strategy_options={"lookback_sessions": 120, "skip_sessions": 20},
                            runtime={"broker": "reference"}, artifact_dir=artifacts / "runs")
    market = SyntheticMarket(start, end)
    runner = BacktestRunner(cast(MarketDataPort, market), ReferenceBroker(config.initial_cash, params), config)
    result = runner.run()
    location = write_run_artifacts(result, artifacts)
    return result, location


def draw(result: Any, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    days = [date.fromisoformat(str(row["date"])[:10]) for row in result.equity]
    equity = [float(row["equity"]) for row in result.equity]
    base = equity[0]
    market = SyntheticMarket(days[0], days[-1])
    bench = {cast(date, row["trade_date"]): float(cast(float, row["close"]))
             for row in market.benchmark_prices(days[0], days[-1]) if cast(date, row["trade_date"]) >= days[0]}
    figure, axis = plt.subplots(figsize=(10, 4.2), dpi=160)
    axis.plot(days, [value / base for value in equity], color="#2563eb", linewidth=1.8, label="example_momentum")
    if bench:
        first = bench[min(bench)]
        axis.plot(sorted(bench), [bench[day] / first for day in sorted(bench)], color="#94a3b8", linewidth=1.2,
                  label="equal-weight universe")
    axis.set_title("Quickstart on a synthetic market (seeded random walks, not real data)", fontsize=11, loc="left")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, loc="upper left")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2022-01-04")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--artifacts", default="artifacts/quickstart")
    parser.add_argument("--chart", help="write the equity curve to this PNG (needs matplotlib)")
    args = parser.parse_args()
    result, location = run(date.fromisoformat(args.start), date.fromisoformat(args.end), Path(args.artifacts))
    metrics = result.metrics
    summary = {
        "trading_days": len(result.equity),
        "rebalances": len(result.plans),
        "fills": len(result.fills),
        "rejected_orders": len(result.rejections),
        "total_return": round(metrics.total_return, 4),
        "cagr": round(metrics.cagr, 4),
        "max_drawdown": round(metrics.max_drawdown, 4),
        "sharpe": None if metrics.sharpe is None or not math.isfinite(metrics.sharpe) else round(metrics.sharpe, 2),
        "artifacts": str(location),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.chart:
        draw(result, Path(args.chart))
        print(f"chart -> {args.chart}")


if __name__ == "__main__":
    main()
