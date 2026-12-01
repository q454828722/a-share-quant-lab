"""Independent daily cash/holding conservation check (red line).

The checker never trusts the broker's own arithmetic or cash balance: it
replays every cash movement into a private shadow ledger from the underlying
``FillEvent``, ``CorporateActionApplication`` and tax-payment records, then
compares the result with ``PortfolioState`` after the close.  The shadow state
is carried forward day after day; it is never reset to the account balance, so
a persistent small error accumulates and eventually trips the check instead of
being re-absorbed every day.

Ordering and rounding
---------------------
A broker exposes an ordered ``cash_journal()`` of ``(kind, index, amount)``
entries.  The checker uses the journal only for *order* and as a cross-check of
the nominal amount; it recomputes each amount from the event at ``index``.  A
journal entry which references an unknown event, a duplicated/missing event,
or an amount inconsistent with the event is itself a violation.

Hikyuu's ``TradeManager`` uses ``roundEx`` (round-half-away-from-zero with a
small epsilon) after each movement and rounds the check-in/out amount before
applying it; it also rounds the transaction money before subtracting the cost.
The checker replays exactly that protocol, in the broker's actual order, so a
clean Hikyuu path stays at (or extremely near) zero instead of drifting.

Tolerance
---------
The only cash allowance is the fixed ``CASH_TOLERANCE`` = 0.05 CNY.  It does
*not* grow with the number of fills, applications or zero-cash records: a
run of 100 zero-cash applications cannot widen it.  Shares are exact.

Exemptions
----------
There are none: every cash movement available to the runner must be
represented by a ``FillEvent``, a ``CorporateActionApplication``, a recorded
tax payment, or the broker journal must explicitly account for it.  A future
corporate-action type that changes cash without surfacing one of those fields
must extend the contract rather than widen this check.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date
from math import ceil, floor, isclose, isfinite
from typing import TYPE_CHECKING

from contracts.models import (
    CorporateActionApplication,
    FillEvent,
    PortfolioState,
    Position,
    SecurityId,
    Side,
    StrategyParams,
)

if TYPE_CHECKING:
    from adapters.ledger_core import CashJournalEntry

# Fixed cash allowance.  Deliberately independent of the number of movements:
# a per-movement allowance would let many tiny or zero-cash records hide a real
# error.  0.05 CNY covers the residual half-cent effects of replaying Hikyuu's
# per-movement rounding without allowing a 0.009/day drift to pass.
CASH_TOLERANCE = 0.05
# Hikyuu roundEx adds 1e-10 * 10**precision before flooring to avoid binary
# representation ties; reproduce it exactly.
_ROUNDING_EPSILON = 1e-10


class ConservationViolation(AssertionError):
    """The independent shadow ledger does not match the broker account."""


class ConservationChecker:
    def __init__(
        self,
        broker: object,
        params: StrategyParams,
        initial_cash: float,
        record: Callable[..., None] | None = None,
    ) -> None:
        self._broker = broker
        self._params = params
        self._initial_cash = float(initial_cash)
        self._record = record
        self._cash = float(initial_cash)
        self._shares: dict[SecurityId, int] = {}
        self._fills_seen = 0
        self._applications_seen = 0
        self._journal_seen = 0
        self._tax_seen = 0
        self._tax_paid = 0.0
        self._started = False
        self.max_cash_gap = 0.0
        self.last_cash_gap = 0.0
        self._cash_precision: int | None = getattr(broker, "cash_precision", None)

    # ------------------------------------------------------------------ public
    def seed(self, cash: float, positions: Mapping[SecurityId, Position]) -> None:
        """Adopt the account's opening state once (supports preloaded accounts).

        Events which happened before the seed are treated as part of the
        opening balance, not as movements to replay.  A second seed is ignored:
        re-adopting the account every day is exactly the behaviour which used
        to hide cumulative errors, and refusing it must not interrupt a run.
        """
        if self._started:
            return
        self._cash = float(cash)
        self._shares = {
            security: position.shares
            for security, position in positions.items()
            if position.shares
        }
        # Adopt every event already recorded by the broker as part of the
        # opening state.  A caller which preloads an account therefore does not
        # have to replay its history.
        self._fills_seen = len(self._fills())
        self._applications_seen = len(self._applications())
        self._journal_seen = len(self._journal())
        self._tax_seen = len(self._tax_payments())
        self._tax_paid = sum(self._tax_payments())
        self._started = True

    def check(self, day: date, portfolio: PortfolioState) -> None:
        self._started = True
        fills = self._fills()
        applications = self._applications()
        payments = self._tax_payments()
        journal = self._journal()
        if (
            len(fills) < self._fills_seen
            or len(applications) < self._applications_seen
            or len(payments) < self._tax_seen
            or len(journal) < self._journal_seen
        ):
            self._fail(
                day,
                "broker event lists shrank below the already verified frontier",
                fills=len(fills), fills_seen=self._fills_seen,
                applications=len(applications), applications_seen=self._applications_seen,
                tax_payments=len(payments), tax_seen=self._tax_seen,
                journal=len(journal), journal_seen=self._journal_seen,
            )

        expected_fills = set(range(self._fills_seen, len(fills)))
        expected_applications = set(range(self._applications_seen, len(applications)))
        expected_taxes = set(range(self._tax_seen, len(payments)))
        tax_delta = portfolio.tax_paid - self._tax_paid
        self._verify_tax_payments(day, payments, tax_delta)

        seen_fills: set[int] = set()
        seen_applications: set[int] = set()
        seen_taxes: set[int] = set()
        expected_cash = self._cash
        expected_shares = dict(self._shares)

        for entry in journal[self._journal_seen:]:
            kind = entry.kind
            index = entry.index
            recorded_amount = float(entry.amount)
            if not isinstance(kind, str) or not isinstance(index, int):
                self._fail(day, "malformed cash journal entry", entry=repr(entry))
            if kind == "fill":
                if index not in expected_fills or index in seen_fills:
                    self._fail(day, "cash journal references an unknown or duplicate fill",
                               index=index, expected=sorted(expected_fills))
                fill = fills[index]
                gross = fill.price * fill.shares
                costs = fill.commission + fill.stamp_tax + fill.transfer_fee
                nominal = -(gross + costs) if fill.side is Side.BUY else gross - costs
                self._verify_amount(day, "fill", index, recorded_amount, nominal)
                expected_cash = self._replay_fill(expected_cash, fill)
                if fill.side is Side.BUY:
                    expected_shares[fill.security] = expected_shares.get(fill.security, 0) + fill.shares
                else:
                    expected_shares[fill.security] = expected_shares.get(fill.security, 0) - fill.shares
                seen_fills.add(index)
            elif kind == "application":
                if index not in expected_applications or index in seen_applications:
                    self._fail(day, "cash journal references an unknown or duplicate application",
                               index=index, expected=sorted(expected_applications))
                application = applications[index]
                self._verify_amount(
                    day, "application", index, recorded_amount, application.cash_dividend
                )
                expected_cash = self._replay_credit(expected_cash, application.cash_dividend)
                if application.free_shares:
                    expected_shares[application.security] = (
                        expected_shares.get(application.security, 0) + application.free_shares
                    )
                seen_applications.add(index)
            elif kind == "tax":
                if index not in expected_taxes or index in seen_taxes:
                    self._fail(day, "cash journal references an unknown or duplicate tax payment",
                               index=index, expected=sorted(expected_taxes))
                amount = payments[index]
                self._verify_amount(day, "tax", index, recorded_amount, -amount)
                expected_cash = self._replay_tax(expected_cash, amount)
                seen_taxes.add(index)
            else:
                self._fail(day, "cash journal has an unsupported kind", kind=kind, index=index)

        missing_fills = expected_fills - seen_fills
        missing_applications = expected_applications - seen_applications
        missing_taxes = expected_taxes - seen_taxes
        if missing_fills or missing_applications or missing_taxes:
            self._fail(
                day,
                "cash journal does not cover every new cash event",
                missing_fills=sorted(missing_fills),
                missing_applications=sorted(missing_applications),
                missing_taxes=sorted(missing_taxes),
            )

        if not isfinite(expected_cash) or not isfinite(portfolio.cash):
            self._fail(day, "non-finite cash in the conservation check",
                       expected_cash=expected_cash, cash_actual=portfolio.cash)

        cash_gap = portfolio.cash - expected_cash
        self.last_cash_gap = cash_gap
        self.max_cash_gap = max(self.max_cash_gap, abs(cash_gap))
        actual_shares = {
            security: position.shares for security, position in portfolio.positions.items()
        }
        share_gaps = {
            security.code: (expected_shares.get(security, 0), actual_shares.get(security, 0))
            for security in set(expected_shares) | set(actual_shares)
            if expected_shares.get(security, 0) != actual_shares.get(security, 0)
        }
        if abs(cash_gap) > CASH_TOLERANCE or share_gaps:
            self._fail(
                day,
                "cash/holding conservation failed",
                cash_expected=expected_cash,
                cash_actual=portfolio.cash,
                cash_gap=cash_gap,
                share_gaps=share_gaps,
                fills=len(fills) - self._fills_seen,
                applications=len(applications) - self._applications_seen,
                tax_delta=tax_delta,
                tolerance=CASH_TOLERANCE,
            )

        # Commit the independently replayed state for the next session.  There
        # is no adoption of the account balance here: the gap was already
        # bounded, and adopting it would reintroduce cumulative drift.
        self._cash = expected_cash
        self._shares = {security: shares for security, shares in expected_shares.items() if shares}
        self._fills_seen = len(fills)
        self._applications_seen = len(applications)
        self._journal_seen = len(journal)
        self._tax_seen = len(payments)
        self._tax_paid = portfolio.tax_paid

    # --------------------------------------------------------------- arithmetic
    def _round_cash(self, value: float) -> float:
        """Replay Hikyuu's ``roundEx``: half away from zero plus epsilon."""
        precision = self._cash_precision
        if precision is None:
            return value
        factor = 10.0 ** int(precision)
        epsilon = _ROUNDING_EPSILON * factor
        if value >= 0:
            return floor(value * factor + 0.5 + epsilon) / factor
        return ceil(value * factor - 0.5 - epsilon) / factor

    def _replay_fill(self, value: float, fill: FillEvent) -> float:
        gross = fill.price * fill.shares
        costs = fill.commission + fill.stamp_tax + fill.transfer_fee
        if self._cash_precision is None:
            # ReferenceBroker updates cash with one full-precision expression;
            # use the same left-to-right association so the clean path is exact.
            if fill.side is Side.BUY:
                return value - (gross + fill.commission + fill.stamp_tax + fill.transfer_fee)
            return value + (gross - fill.commission - fill.stamp_tax - fill.transfer_fee)
        # Hikyuu: round money to cents, then round the whole balance once.
        money = self._round_cash(gross)
        if fill.side is Side.BUY:
            return self._round_cash(value - money - costs)
        return self._round_cash(value + money - costs)

    def _replay_credit(self, value: float, amount: float) -> float:
        if self._cash_precision is None:
            return value + amount
        # TradeManager.checkin rounds the amount before adding it.
        return self._round_cash(value + self._round_cash(amount))

    def _replay_tax(self, value: float, amount: float) -> float:
        if self._cash_precision is None:
            return value - amount
        # TradeManager.checkout rounds the amount before subtracting it.
        return self._round_cash(value - self._round_cash(amount))

    # ------------------------------------------------------------------ checks
    def _verify_tax_payments(self, day: date, payments: tuple[float, ...], tax_delta: float) -> None:
        if not isfinite(tax_delta) or tax_delta < -1e-9:
            self._fail(day, "tax_paid is invalid or decreased", tax_delta=tax_delta)
        new_payments = payments[self._tax_seen:]
        total = sum(new_payments)
        if not isclose(total, tax_delta, rel_tol=1e-9, abs_tol=1e-6):
            self._fail(
                day,
                "recorded tax payments do not match the tax_paid increment",
                tax_payments=total,
                tax_delta=tax_delta,
                payment_count=len(new_payments),
            )

    def _verify_amount(
        self,
        day: date,
        kind: str,
        index: int,
        recorded: float,
        expected: float,
    ) -> None:
        if not isclose(float(recorded), float(expected), rel_tol=1e-9, abs_tol=1e-7):
            self._fail(
                day,
                "cash journal amount does not match the underlying event",
                kind=kind, index=index, recorded=recorded, expected=expected,
            )

    # ---------------------------------------------------------------- accessors
    def _fills(self) -> tuple[FillEvent, ...]:
        return tuple(self._broker.fills())  # type: ignore[attr-defined]

    def _applications(self) -> tuple[CorporateActionApplication, ...]:
        return tuple(self._broker.corporate_action_applications())  # type: ignore[attr-defined]

    def _journal(self) -> tuple[CashJournalEntry, ...]:
        getter = getattr(self._broker, "cash_journal", None)
        if not callable(getter):
            raise ConservationViolation(
                "broker does not expose cash_journal(); cannot verify cash conservation"
            )
        return tuple(getter())

    def _tax_payments(self) -> tuple[float, ...]:
        getter = getattr(self._broker, "tax_payments", None)
        if not callable(getter):
            raise ConservationViolation(
                "broker does not expose tax_payments(); cannot verify tax conservation"
            )
        return tuple(float(amount) for amount in getter())

    def _fail(self, day: date, reason: str, **details: object) -> None:
        payload = {"day": day.isoformat(), "reason": reason, **details}
        raise ConservationViolation("cash/holding conservation failed: " + repr(payload))
