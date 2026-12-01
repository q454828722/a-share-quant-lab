from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Any


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class ExecutionPhase(str, Enum):
    SELL = "sell"
    BUY = "buy"
    RETRY = "retry"


class CorporateActionKind(str, Enum):
    CASH_DIVIDEND = "cash_dividend"
    BONUS_ISSUE = "bonus_issue"
    CAPITALIZATION = "capitalization"
    RIGHTS_ISSUE = "rights_issue"
    STOCK_SPLIT = "stock_split"
    REVERSE_SPLIT = "reverse_split"
    MERGER_OR_REORGANIZATION = "merger_or_reorganization"


class EvidenceStatus(str, Enum):
    PRIMARY_VERIFIED = "primary_verified"
    SECONDARY_CORROBORATED = "secondary_corroborated"
    CONFLICT = "conflict"
    MISSING = "missing"


class ReconciliationStatus(str, Enum):
    EXACT = "exact"
    ROUNDING_BOUND = "rounding_bound"
    FAILED = "failed"
    UNSUPPORTED = "unsupported"


class RightsIssuePolicy(str, Enum):
    DECLINE = "decline"


class AssetClass(str, Enum):
    """Tradable-instrument family used by settlement and fee rules."""

    STOCK = "stock"
    EQUITY_ETF = "equity_etf"
    BOND_ETF = "bond_etf"
    COMMODITY_ETF = "commodity_etf"
    CROSS_BORDER_ETF = "cross_border_etf"


@dataclass(frozen=True)
class InstrumentRules:
    """Static exchange/account rules for one instrument class.

    ``price_limit_ratio`` is ``None`` for stocks because their limit prices come
    from the daily market state.  ETFs use the ratio to derive limits from the
    ex-right reference price (``pre_close``).
    """

    asset_class: AssetClass
    lot_size: int
    tick_size: float
    t_plus_zero: bool
    stamp_tax: bool
    transfer_fee: bool
    price_limit_ratio: float | None
    dividend_taxable: bool


class RejectReason(str, Enum):
    NO_BAR = "no_bar"
    PAUSED = "paused"
    ST = "st"
    LIMIT_UP = "limit_up"
    LIMIT_DOWN = "limit_down"
    T_PLUS_ONE = "t_plus_one"
    CASH = "cash_shortage"
    ADV_CAPACITY = "adv_capacity"
    INVALID_LOT = "invalid_lot"
    INVALID_PRICE = "invalid_price"
    UNRESOLVED_CORPORATE_ACTION = "unresolved_corporate_action"
    OTHER = "other"


@dataclass(frozen=True, order=True)
class SecurityId:
    code: str

    def __post_init__(self) -> None:
        normalized = self.code.upper().replace(".XSHG", ".SH").replace(".XSHE", ".SZ")
        if "." not in normalized:
            raise ValueError(f"security code must include exchange: {self.code}")
        object.__setattr__(self, "code", normalized)


@dataclass(frozen=True)
class Bar:
    security: SecurityId
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    amount: float
    adj_factor: float = 1.0


@dataclass(frozen=True)
class DailyMarketState:
    security: SecurityId
    trading_date: date
    paused: bool
    is_st: bool
    up_limit: float | None
    down_limit: float | None
    adv20: float | None


@dataclass(frozen=True)
class FactorSnapshot:
    security: SecurityId
    signal_date: date
    asof_date: date
    values: Mapping[str, Any]


@dataclass(frozen=True)
class CorporateActionEvent:
    security: SecurityId
    ex_date: date
    cash_per_share: float = 0.0
    bonus_ratio: float = 0.0
    transfer_ratio: float = 0.0
    resolved: bool = True
    source: str = ""
    action_id: str = ""
    kinds: frozenset[CorporateActionKind] = frozenset()
    available_date: date | None = None
    announcement_date: date | None = None
    record_date: date | None = None
    payment_date: date | None = None
    rights_ratio: float = 0.0
    rights_price: float = 0.0
    subscription_start: date | None = None
    subscription_end: date | None = None
    listing_date: date | None = None
    split_ratio: float = 0.0
    successor_security: SecurityId | None = None
    source_url: str = ""
    source_sha256: str = ""
    evidence_status: EvidenceStatus = EvidenceStatus.MISSING
    reconciliation_status: ReconciliationStatus = ReconciliationStatus.FAILED
    # Legal ex-date and first observed market session can differ (for example,
    # when the legal date falls on a non-trading day).  Keep this field at the
    # end for positional backwards compatibility; formal broker paths must
    # populate it explicitly rather than inferring it from ex_date.
    market_effective_date: date | None = None
    accounting_date: date | None = None
    taxable_stock_per_share: float | None = None

    @property
    def entitlement_session(self) -> date | None:
        """Calendar session of legal entitlement, independent of resumption."""
        return self.accounting_date or self.market_effective_date

    @property
    def cash_credit_date(self) -> date | None:
        """Date on which dividend cash becomes spendable.

        Only an explicit ``payment_date`` can create broker cash.  The observed
        ``market_effective_date`` establishes economic entitlement but is never
        a liquidity fallback.
        """
        return self.payment_date

    @property
    def share_credit_date(self) -> date | None:
        """Date on which distributed shares become holdings and closeable.

        Only an explicit ``listing_date`` can release shares.  Neither payment
        nor market-effective dates are substitutes for exchange listing.
        """
        return self.listing_date

    def __post_init__(self) -> None:
        if self.taxable_stock_per_share is not None:
            from math import isfinite
            if not isfinite(self.taxable_stock_per_share) or self.taxable_stock_per_share < 0:
                raise ValueError("taxable stock base must be finite and nonnegative")
        if not self.kinds:
            inferred: set[CorporateActionKind] = set()
            if self.cash_per_share:
                inferred.add(CorporateActionKind.CASH_DIVIDEND)
            if self.bonus_ratio:
                inferred.add(CorporateActionKind.BONUS_ISSUE)
            if self.transfer_ratio:
                inferred.add(CorporateActionKind.CAPITALIZATION)
            if self.rights_ratio or self.rights_price:
                inferred.add(CorporateActionKind.RIGHTS_ISSUE)
            if self.split_ratio:
                inferred.add(CorporateActionKind.STOCK_SPLIT)
            if self.successor_security is not None:
                inferred.add(CorporateActionKind.MERGER_OR_REORGANIZATION)
            object.__setattr__(self, "kinds", frozenset(inferred))
        if self.cash_per_share < 0 or self.bonus_ratio < 0 or self.transfer_ratio < 0:
            raise ValueError("corporate-action cash and distribution terms cannot be negative")
        if self.rights_ratio < 0 or self.rights_price < 0 or self.split_ratio < 0:
            raise ValueError("corporate-action ratio and price terms cannot be negative")
        for name in ("payment_date", "listing_date", "market_effective_date", "accounting_date"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, date):
                raise ValueError(f"{name} must be a date")
            if value is not None and value < self.ex_date:
                raise ValueError(f"{name} cannot precede legal ex_date")
        if (self.accounting_date is not None and self.market_effective_date is not None
                and self.accounting_date > self.market_effective_date):
            raise ValueError("accounting date cannot follow observed market effective date")
        if CorporateActionKind.RIGHTS_ISSUE in self.kinds:
            if self.rights_ratio <= 0 or self.rights_price <= 0:
                raise ValueError("a rights issue requires a positive ratio and subscription price")
            if self.record_date is None or self.available_date is None:
                raise ValueError("a rights issue requires record_date and available_date")
        elif self.rights_ratio or self.rights_price:
            raise ValueError("rights terms require the rights_issue kind")


@dataclass(frozen=True)
class CorporateActionApplication:
    action_id: str
    security: SecurityId
    ex_date: date
    kinds: frozenset[CorporateActionKind]
    held_before: int
    held_after: int
    cash_before: float
    cash_after: float
    cash_dividend: float = 0.0
    free_shares: int = 0
    rights_entitled_shares: int = 0
    rights_subscribed_shares: int = 0
    rights_declined_shares: int = 0
    rights_cash: float = 0.0
    disposition: str = "applied"
    conservation_delta: float = 0.0
    broker_reference: str = ""


@dataclass(frozen=True)
class CorporateActionReceivable:
    """Economic entitlement excluded from broker liquidity until settlement.

    Cash is valued at its nominal amount.  Distributed shares are marked with
    the same unadjusted market price as the underlying security.  This keeps NAV
    explicit without increasing spendable cash, broker holdings, or closeable
    shares before their independently evidenced settlement dates.
    """

    action_id: str
    security: SecurityId
    cash_amount: float = 0.0
    share_count: int = 0
    payment_date: date | None = None
    listing_date: date | None = None
    mark_price: float = 0.0

    def __post_init__(self) -> None:
        if not self.action_id:
            raise ValueError("corporate-action receivable requires action_id")
        if self.cash_amount < 0 or self.share_count < 0 or self.mark_price < 0:
            raise ValueError("corporate-action receivable values cannot be negative")
        if self.cash_amount == 0 and self.share_count == 0:
            raise ValueError("corporate-action receivable must contain cash or shares")

    @property
    def total_value(self) -> float:
        return self.cash_amount + self.share_count * self.mark_price


@dataclass(frozen=True)
class EngineParams:
    """Execution, cost and account settings (read-only view of StrategyParams)."""
    board_lot: int = 100
    commission_rate: float = 0.0002
    min_commission: float = 5.0
    slippage_rate: float = 0.001
    transfer_fee_rate: float = 0.0
    dividend_withholding_rate: float = 0.0
    account_tax_model: str = 'flat_withholding'
    rights_issue_policy: RightsIssuePolicy = RightsIssuePolicy.DECLINE
    execution_window_days: int = 5
    liquidation_extension_days: int = 20
    min_trade_value: float = 1500.0
    max_bar_participation: float = 0.1
    partial_fill: bool = False
    max_daily_adv_participation: float = 0.01
    fallback_daily_notional: float = 50000.0
    stale_mark_after_days: int = 25
    stale_valuation_policy: str = 'zero_after_timeout'
    rebalance_time: str = '10:00'
    rebalance_frequency: str = 'monthly'


@dataclass(frozen=True)
class PortfolioParams:
    """Position sizing and risk control settings (read-only view of StrategyParams)."""
    cash_buffer_ratio: float = 0.03
    vol_target_enabled: bool = False
    vol_lookback_days: int = 20
    vol_min_annualized: float = 0.15
    vol_max_annualized: float = 0.4
    vol_min_exposure: float = 0.5
    risk_mode: str = 'vol'
    dd_recovery: float = 0.03
    dd_full: float = 0.2
    dd_min_exposure: float = 0.45
    trend_period: int = 60
    trend_exposure: float = 0.5
    trend_band: float = 0.05
    pvol_target: float = 0.15
    pvol_lookback_days: int = 60
    pvol_min_exposure: float = 0.3
    defensive_etf: str = ''
    defensive_cash_reserve: float = 0.01
    etf_slippage_rate: float = 0.0005
    max_single_weight: float = 0.07
    daily_risk_control: bool = True


@dataclass(frozen=True)
class StrategyParams:
    # Selection basics shared by every strategy.  Anything specific to one strategy
    # (thresholds, ranking switches...) belongs in that strategy's own options
    # dataclass (YAML section ``strategy.options``), not here.
    target_count: int = 20
    minimum_valid_targets: int = 15
    # Generic universe filters a strategy may apply to the factor snapshot.
    min_listing_days: int = 375
    min_liquid_days: int = 15
    min_avg_money_20d: float = 30_000_000.0
    max_daily_adv_participation: float = 0.01
    fallback_daily_notional: float = 50_000.0
    cash_buffer_ratio: float = 0.03
    # Volatility-target risk control.  When enabled the planner raises the
    # effective cash buffer as the trailing market volatility rises, cutting
    # gross exposure in turbulent regimes.  All thresholds are configuration,
    # never hard-coded; vol_target_enabled=False preserves the legacy behaviour.
    vol_target_enabled: bool = False
    vol_lookback_days: int = 20
    vol_min_annualized: float = 0.15   # at/below this volatility, full exposure
    vol_max_annualized: float = 0.40   # at/above this volatility, minimum exposure
    vol_min_exposure: float = 0.50     # gross exposure floor when vol >= vol_max
    # Unified risk controller.  ``risk_mode`` selects which mechanism computes
    # the gross exposure passed to the planner:
    #   'none'      -> legacy behaviour (exposure 1.0, only cash_buffer)
    #   'vol'       -> volatility-target (uses the vol_* fields above)
    #   'drawdown'  -> portfolio-drawdown target (dd_* fields)
    #   'trend'     -> market trend filter (trend_* fields)
    #   'hybrid'    -> min(vol exposure, drawdown exposure) conservative blend
    # When risk_mode == 'drawdown' or 'hybrid', the runner tracks the marked
    # equity series and only uses observations strictly before the signal day
    # (no future leak).  All thresholds are configuration, never hard-coded.
    risk_mode: str = "vol"
    # Drawdown-target parameters (risk_mode in {'drawdown','hybrid'}).
    dd_recovery: float = 0.03     # drawdown below this -> full exposure
    dd_full: float = 0.20         # drawdown at/above this -> dd_min_exposure
    dd_min_exposure: float = 0.45 # gross exposure floor at max drawdown
    # Market trend filter parameters (risk_mode == 'trend').
    trend_period: int = 60        # moving-average window for the market proxy
    trend_exposure: float = 0.50  # exposure when the market is below its MA
    trend_band: float = 0.05      # linear ramp band (fraction) around the MA
    # Portfolio ex-ante volatility target (risk_mode == 'portfolio_vol'): exposure =
    # clip(pvol_target / annualised vol of the equal-weight selected basket over the
    # pvol_lookback_days sessions up to the signal day, pvol_min_exposure, 1).
    pvol_target: float = 0.15
    pvol_lookback_days: int = 60
    pvol_min_exposure: float = 0.30
    # Defensive sleeve: after each rebalance day's first execution, idle cash beyond
    # unfilled buy reservations and defensive_cash_reserve is parked in an exchange
    # ETF (e.g. 511010.SH 国债ETF) and redeemed at the next rebalance open. Empty = off.
    defensive_etf: str = ""
    defensive_cash_reserve: float = 0.01
    etf_slippage_rate: float = 0.0005
    max_single_weight: float = 0.07
    rebalance_time: str = "10:00"  # 调仓成交 15m bar 的 trade_time（HH:MM，如 09:30/10:00/14:45）
    rebalance_frequency: str = "monthly"  # 调仓频率: weekly/biweekly/monthly/bimonthly/quarterly/semiannual/annual
    execution_window_days: int = 5
    liquidation_extension_days: int = 20
    min_trade_value: float = 1_500.0
    board_lot: int = 100
    commission_rate: float = 0.00020
    min_commission: float = 5.0
    slippage_rate: float = 0.0010
    daily_risk_control: bool = True
    stale_mark_after_days: int = 25
    stale_valuation_policy: str = "zero_after_timeout"
    max_bar_participation: float = 0.10
    # 部分成交：True 时，超过容量（单根 K 线 max_bar_participation、日均额 max_daily_adv_participation）
    # 的委托按 min(两者剩余容量) 截断到整手后成交，余量由执行窗口后续日重新生成委托顺延。
    # False = 整单要么成交要么拒绝（现行行为）。
    partial_fill: bool = False
    transfer_fee_rate: float = 0.0
    dividend_withholding_rate: float = 0.0
    account_tax_model: str = "flat_withholding"
    rights_issue_policy: RightsIssuePolicy = RightsIssuePolicy.DECLINE

    def __post_init__(self) -> None:
        if isinstance(self.rights_issue_policy, str):
            object.__setattr__(self, "rights_issue_policy", RightsIssuePolicy(self.rights_issue_policy))
        if self.target_count <= 0 or self.minimum_valid_targets <= 0:
            raise ValueError("target counts must be positive")
        if self.minimum_valid_targets > self.target_count:
            raise ValueError("minimum_valid_targets cannot exceed target_count")
        if not 0 <= self.cash_buffer_ratio < 1:
            raise ValueError("cash buffer must be in [0, 1)")
        if self.board_lot <= 0:
            raise ValueError("board lot must be positive")
        from math import isfinite
        for key, value in vars(self).items():
            if isinstance(value, float) and not isfinite(value):
                raise ValueError(f"{key} must be finite")
        if self.stale_mark_after_days < 1:
            raise ValueError("stale_mark_after_days must be positive")
        if self.stale_valuation_policy not in {"zero_after_timeout", "reject_missing"}:
            raise ValueError("unsupported stale valuation policy")
        if self.pvol_target <= 0 or not 0 <= self.pvol_min_exposure <= 1 or self.pvol_lookback_days < 5:
            raise ValueError("invalid portfolio volatility target parameters")
        if not 0 <= self.defensive_cash_reserve < 1 or self.etf_slippage_rate < 0:
            raise ValueError("invalid defensive sleeve parameters")
        if not 0 < self.max_bar_participation <= 1:
            raise ValueError("max_bar_participation must be in (0, 1]")
        if not 0 <= self.dividend_withholding_rate <= 1 or self.transfer_fee_rate < 0:
            raise ValueError("invalid account tax/fee rates")
        if self.account_tax_model not in {"flat_withholding", "cn_individual_fifo"}:
            raise ValueError("unsupported account tax model")
        if self.account_tax_model == "cn_individual_fifo" and self.dividend_withholding_rate != 0:
            raise ValueError("personal tax ledger cannot also apply flat withholding")
        if self.rights_issue_policy is not RightsIssuePolicy.DECLINE:
            raise ValueError("v2 formal backtests only support declining rights issues")

    @property
    def engine(self) -> EngineParams:
        """Execution/cost/account settings as a read-only grouped view."""
        return EngineParams(**{name: getattr(self, name) for name in EngineParams.__dataclass_fields__})

    @property
    def portfolio(self) -> PortfolioParams:
        """Position sizing and risk-control settings as a read-only grouped view."""
        return PortfolioParams(**{name: getattr(self, name) for name in PortfolioParams.__dataclass_fields__})


@dataclass(frozen=True)
class TargetPosition:
    security: SecurityId
    rank: int
    signal_shares: int
    executable_shares: int
    reference_price: float
    score: float


@dataclass(frozen=True)
class TargetPlan:
    signal_date: date
    asof_date: date
    targets: tuple[TargetPosition, ...]
    valid_candidate_count: int
    keep_existing: bool = False
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    # Stable audit key used to connect target decisions to submitted orders.
    # It is derived from the immutable PIT dates when callers do not provide one.
    plan_id: str = ""

    def __post_init__(self) -> None:
        if not self.plan_id:
            object.__setattr__(
                self,
                "plan_id",
                f"plan-{self.signal_date:%Y%m%d}-{self.asof_date:%Y%m%d}",
            )
        elif not self.plan_id.strip():
            raise ValueError("plan_id cannot be blank")


@dataclass(frozen=True)
class OrderIntent:
    order_id: str
    timestamp: datetime
    security: SecurityId
    side: Side
    target_shares: int
    phase: ExecutionPhase
    max_notional: float | None = None
    # Empty keeps manually-created legacy intents source-compatible.  Runner
    # intents always carry the originating TargetPlan identifier.
    plan_id: str = ""


@dataclass(frozen=True)
class FillEvent:
    order_id: str
    timestamp: datetime
    security: SecurityId
    side: Side
    shares: int
    price: float
    commission: float
    stamp_tax: float
    slippage: float
    transfer_fee: float = 0.0

    @property
    def total_cost(self) -> float:
        return self.commission + self.stamp_tax + self.transfer_fee


@dataclass(frozen=True)
class RejectedOrder:
    order: OrderIntent
    reason: RejectReason
    detail: str = ""


@dataclass(frozen=True)
class Position:
    security: SecurityId
    shares: int
    closeable_shares: int
    average_cost: float
    last_price: float
    acquired_today: int = 0

    @property
    def market_value(self) -> float:
        return self.shares * self.last_price


@dataclass(frozen=True)
class PortfolioState:
    timestamp: datetime
    cash: float
    positions: Mapping[SecurityId, Position]
    corporate_action_receivables: tuple[CorporateActionReceivable, ...] = ()
    tax_liability: float = 0.0
    tax_paid: float = 0.0

    @property
    def receivable_value(self) -> float:
        return sum(item.total_value for item in self.corporate_action_receivables)

    @property
    def total_value(self) -> float:
        return (
            self.cash
            + sum(p.market_value for p in self.positions.values())
            + self.receivable_value
            - self.tax_liability
        )


@dataclass(frozen=True)
class PerformanceMetrics:
    total_return: float
    cagr: float
    max_drawdown: float
    calmar: float
    sharpe: float
    annual_turnover: float
    monthly_win_rate: float
    fill_rate: float
    implementation_shortfall: float
    benchmark_return: float = 0.0
    excess_return: float = 0.0


@dataclass(frozen=True)
class DataSnapshotManifest:
    snapshot_id: str
    created_at: datetime
    sources: tuple[Mapping[str, Any], ...]
    horizon_end: date


@dataclass(frozen=True)
class BacktestResult:
    run_id: str
    snapshot_id: str
    params: StrategyParams
    metrics: PerformanceMetrics
    equity: Sequence[Mapping[str, Any]]
    plans: Sequence[TargetPlan]
    fills: Sequence[FillEvent]
    rejections: Sequence[RejectedOrder]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    corporate_action_applications: Sequence[CorporateActionApplication] = field(
        default_factory=tuple
    )
    order_intents: Sequence[OrderIntent] = field(default_factory=tuple)

    @property
    def orders(self) -> Sequence[OrderIntent]:
        """Compatibility alias used by artifact/report consumers."""
        return self.order_intents
