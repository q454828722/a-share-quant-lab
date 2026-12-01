"""Shared corporate-action and dividend-tax logic for broker adapters.

The core owns every decision: validation, entitlement snapshots, pending
settlement, receivables and duplicate detection.  An adapter only implements
:class:`LedgerPort`, the small set of operations that read or write its own
cash and position store.  Adapter-specific rounding and integrity checks stay
behind that port so merging the logic cannot silently change either account's
arithmetic order.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from adapters.personal_tax import PersonalTaxLedger
from contracts.models import (
    CorporateActionApplication,
    CorporateActionEvent,
    CorporateActionKind,
    CorporateActionReceivable,
    RejectReason,
    SecurityId,
    StrategyParams,
)


class LedgerPort(Protocol):
    """The exact ledger operations the corporate-action core may perform."""

    def _ledger_cash(self) -> float: ...

    def _ledger_holding(self, security: SecurityId) -> int: ...

    def _ledger_is_not_held(self, security: SecurityId, shares: int) -> bool: ...

    def _ledger_credit_cash(self, amount: float) -> None: ...

    def _ledger_credit_shares(
        self,
        security: SecurityId,
        shares: int,
        grant_tax: Callable[[], None],
    ) -> None: ...

    def _ledger_round_shares(self, value: float) -> int: ...

    def _ledger_receivable_mark(self, security: SecurityId) -> float: ...

    def _ledger_broker_reference(self) -> str: ...

    def _ledger_dividend_taxable(self, security: SecurityId) -> bool:
        """Whether distributions/sales belong in the personal dividend-tax ledger."""
        ...

    def _ledger_include_pending_shares(self, security: SecurityId) -> bool:
        """Whether unlisted share receivables also earn later distributions (ETFs)."""
        ...

    def _ledger_adjust_ex_price(
        self,
        security: SecurityId,
        cash_per_share: float,
        share_ratio: float,
    ) -> None:
        """Replace the local mark with the ex-reference price, where supported."""
        ...

    def _ledger_prepare_application(self, event: CorporateActionEvent, effective: date) -> None: ...

    def _ledger_verify_share_credit(
        self,
        security: SecurityId,
        held_before: int,
        free_shares: int,
        held_after: int,
    ) -> None: ...

    def _ledger_verify_conservation(self, security: SecurityId, delta: float) -> None: ...

    def _ledger_collect_tax(self, tax: PersonalTaxLedger) -> None: ...

    def _ledger_before_tax_close(self, day: date) -> None: ...

    def _ledger_unsupported_error(self, message: str) -> Exception: ...

    def _ledger_record_application(
        self,
        index: int,
        application: CorporateActionApplication,
    ) -> None:
        """Append the application to the broker's ordered cash journal.

        The index is the position of *application* in
        ``corporate_action_applications()``.  The conservation checker uses it
        to replay the application in the same order as the broker's actual
        cash movements; zero-cash applications are recorded as well so that
        event coverage can be verified.
        """
        ...


@dataclass(frozen=True, slots=True)
class CashJournalEntry:
    """One ordered cash movement reported by a broker.

    ``kind`` is ``"fill"``, ``"application"`` or ``"tax"``; ``index`` points
    into ``fills()``, ``corporate_action_applications()`` or
    ``tax_payments()`` respectively.  ``amount`` is the unrounded signed
    nominal delta (positive credits the account).  The conservation checker
    treats this only as a cross-check: it recomputes every amount from the
    underlying event and never reads the broker's cash balance.
    """

    kind: str
    index: int
    amount: float


@dataclass
class _Pending:
    event: CorporateActionEvent
    eligible_shares: int
    cash_applied: bool = False
    shares_applied: bool = False
    rights_recorded: bool = True


class CorporateActionCore:
    """One copy of the corporate-action state machine used by both brokers."""

    def __init__(
        self,
        ledger: LedgerPort,
        params: StrategyParams,
        tax: PersonalTaxLedger | None,
    ) -> None:
        self._ledger = ledger
        self._params = params
        self._tax = tax
        self._day: date | None = None
        self._pending: dict[str, _Pending] = {}
        self._completed: set[str] = set()
        self._applications: list[CorporateActionApplication] = []

    @property
    def day(self) -> date | None:
        return self._day

    def applications(self) -> tuple[CorporateActionApplication, ...]:
        return tuple(self._applications)

    def _append_application(self, application: CorporateActionApplication) -> None:
        """Record an application and its position in the broker's cash journal.

        The journal is written after the application snapshot exists but before
        any tax collection that follows it, preserving the account's real cash
        order for the cent-rounded Hikyuu replay.
        """
        index = len(self._applications)
        self._applications.append(application)
        self._ledger._ledger_record_application(index, application)

    def receivables(self) -> tuple[CorporateActionReceivable, ...]:
        return self._corporate_action_receivables()

    def begin_day(self, value: date) -> None:
        self._day = value
        self._settle_pending_corporate_actions()
        self._collect_tax()

    def close_day(self, value: date) -> None:
        self._day = value
        if self._tax is not None:
            self._ledger._ledger_before_tax_close(value)
            self._tax.close_day(value)
            self._collect_tax()

    def _collect_tax(self) -> None:
        if self._tax is not None:
            self._ledger._ledger_collect_tax(self._tax)

    def _grant_tax_shares(self, security: SecurityId, shares: int) -> None:
        if self._tax is not None and self._ledger._ledger_dividend_taxable(security):
            self._tax.grant_shares(security, shares)

    def _withholding_rate(self, security: SecurityId) -> float:
        """Non-taxable instruments (registered ETFs) never pre-withhold tax."""
        if not self._ledger._ledger_dividend_taxable(security):
            return 0.0
        return float(self._params.dividend_withholding_rate)

    def _pending_share_receivable(self, security: SecurityId) -> int:
        """Unlisted shares already earned from earlier events of *security*.

        A registered ETF can have two consecutive events before the first
        distribution is listed.  The later event's entitlement then includes
        those shares; otherwise its cash/share terms would be applied to only
        the older holding while the ex-price adjustment also writes down the
        receivable's mark, breaking NAV conservation.  Stock accounts keep the
        historical behaviour and never include this quantity.
        """
        if not self._ledger._ledger_include_pending_shares(security):
            return 0
        return sum(
            self._ledger._ledger_round_shares(
                pending.eligible_shares
                * (pending.event.bonus_ratio + pending.event.transfer_ratio)
            )
            for pending in self._pending.values()
            if pending.event.security == security and not pending.shares_applied
        )

    @staticmethod
    def _action_id(event: CorporateActionEvent) -> str:
        """Return a stable audit key for legacy events that predate v2 IDs."""
        return event.action_id or f"{event.security.code}:{event.ex_date.isoformat()}"

    @staticmethod
    def _unsupported_kinds(event: CorporateActionEvent) -> frozenset[CorporateActionKind]:
        supported = frozenset({
            CorporateActionKind.CASH_DIVIDEND,
            CorporateActionKind.BONUS_ISSUE,
            CorporateActionKind.CAPITALIZATION,
            CorporateActionKind.RIGHTS_ISSUE,
        })
        return event.kinds - supported

    @staticmethod
    def _event_date(event: CorporateActionEvent, name: str) -> date | None:
        value = getattr(event, name, None)
        if value is None:
            return None
        if not isinstance(value, date):
            raise ValueError(f"corporate action {name} must be a date")
        return value

    def _validate_corporate_action(self, event: CorporateActionEvent) -> date:
        if not event.resolved:
            raise ValueError(f"{RejectReason.UNRESOLVED_CORPORATE_ACTION.value}: {event.security.code}")
        effective = self._event_date(event, "market_effective_date")
        if effective is None:
            raise ValueError(
                f"market effective date is required for corporate action {event.security.code}; "
                "legal ex_date cannot be used as a fallback"
            )
        if effective < event.ex_date:
            raise ValueError(f"market effective date cannot precede legal ex_date for {event.security.code}")
        if event.available_date is None:
            raise ValueError(
                f"trusted available_date is required for corporate action {event.security.code}; "
                "legal ex_date cannot be inferred"
            )
        if event.available_date > event.ex_date:
            raise ValueError(f"available_date cannot be after legal ex_date for {event.security.code}")
        status = getattr(getattr(event, "evidence_status", None), "value", getattr(event, "evidence_status", None))
        # Formal admission may still contain legacy, secondary-corroborated
        # actions after the curated gate has validated their price continuity.
        # The broker rejects missing/conflicting evidence, but must not silently
        # turn every legacy action into an unusable PRIMARY-only event.
        if status not in {"primary_verified", "secondary_corroborated"}:
            raise ValueError(
                f"trusted corporate-action evidence is required for {event.security.code}; "
                f"got {status or 'missing'}"
            )
        reconciliation = getattr(
            getattr(event, "reconciliation_status", None),
            "value",
            getattr(event, "reconciliation_status", None),
        )
        if reconciliation not in {"exact", "rounding_bound", "legacy"}:
            raise ValueError(
                f"corporate action reconciliation is not admissible for {event.security.code}: "
                f"{reconciliation or 'missing'}"
            )
        # Missing settlement dates intentionally remain receivables forever.
        # The curated v4 gate blocks such rows from formal admission; the broker
        # still models them safely if a non-formal caller delivers the event.
        self._event_date(event, "payment_date")
        self._event_date(event, "listing_date")
        return effective

    def apply(self, event: CorporateActionEvent) -> CorporateActionApplication:
        candidate_effective = event.entitlement_session
        if candidate_effective is not None and self._day != candidate_effective:
            raise ValueError(
                f"corporate action must be applied on market effective date/accounting session {candidate_effective.isoformat()}, "
                f"not {self._day.isoformat() if self._day else 'unset'}"
            )
        effective = self._validate_corporate_action(event)
        action_id = self._action_id(event)
        if action_id in self._completed:
            return self._already_applied_application(event)
        if action_id in self._pending:
            settled = self._settle_pending_corporate_action(action_id)
            if settled is not None:
                self._append_application(settled)
                return settled
            return self._pending_application(event, disposition="already_pending")

        self._ledger._ledger_prepare_application(event, effective)
        held_before = self._ledger._ledger_holding(event.security)
        pending_shares = self._pending_share_receivable(event.security)
        entitlement = held_before + pending_shares
        cash_before = self._ledger._ledger_cash()
        unsupported = self._unsupported_kinds(event)
        if entitlement and unsupported:
            names = ", ".join(sorted(kind.value for kind in unsupported))
            raise self._ledger._ledger_unsupported_error(
                f"unsupported corporate action for held security {event.security.code}: {names}"
            )
        if self._ledger._ledger_is_not_held(event.security, held_before) and entitlement == 0:
            application = CorporateActionApplication(
                action_id, event.security, event.ex_date, event.kinds,
                0, 0, cash_before, cash_before, disposition="not_held",
                broker_reference=self._ledger._ledger_broker_reference(),
            )
            self._append_application(application)
            return application

        # Snapshot the record-date entitlement.  Cash and free shares are not
        # credited until their explicit settlement/listing date when supplied.
        # Non-taxable instruments (registered ETFs) stay out of the personal
        # dividend-tax ledger entirely.
        if self._tax is not None and self._ledger._ledger_dividend_taxable(event.security):
            self._tax.entitle(event, entitlement)
        self._pending[action_id] = _Pending(event, entitlement)
        settled = self._settle_pending_corporate_action(action_id)
        application = (
            self._pending_application(event, disposition="pending_settlement")
            if settled is None
            else settled
        )
        # The local mark must follow the ex-reference price immediately, before
        # the close-of-day revaluation.  The adapter decides whether this
        # instrument has native price adjustment (ETFs) or must stay unchanged.
        self._ledger._ledger_adjust_ex_price(
            event.security,
            event.cash_per_share,
            event.bonus_ratio + event.transfer_ratio,
        )
        self._append_application(application)
        self._collect_tax()
        return application

    def _settle_pending_corporate_actions(self) -> None:
        for action_id in tuple(sorted(self._pending)):
            application = self._settle_pending_corporate_action(action_id)
            if application is not None:
                self._append_application(application)

    def _settle_pending_corporate_action(self, action_id: str) -> CorporateActionApplication | None:
        pending = self._pending.get(action_id)
        if pending is None or self._day is None:
            return None
        event = pending.event
        eligible = pending.eligible_shares
        held_before = self._ledger._ledger_holding(event.security)
        cash_before = self._ledger._ledger_cash()
        payment_date = event.cash_credit_date
        listing_date = event.share_credit_date
        cash_due = payment_date is not None and self._day >= payment_date
        shares_due = listing_date is not None and self._day >= listing_date
        cash_dividend = 0.0
        free_shares = 0
        if not pending.cash_applied:
            if cash_due:
                cash_dividend = eligible * event.cash_per_share * (
                    1 - self._withholding_rate(event.security)
                )
                self._ledger._ledger_credit_cash(cash_dividend)
                pending.cash_applied = True
            elif event.cash_per_share == 0:
                pending.cash_applied = True
        if not pending.shares_applied:
            if shares_due:
                free_shares = self._ledger._ledger_round_shares(
                    eligible * (event.bonus_ratio + event.transfer_ratio)
                )
                if free_shares:
                    self._ledger._ledger_credit_shares(
                        event.security,
                        free_shares,
                        lambda: self._grant_tax_shares(event.security, free_shares),
                    )
                pending.shares_applied = True
            elif event.bonus_ratio == 0 and event.transfer_ratio == 0:
                pending.shares_applied = True
        completed = pending.cash_applied and pending.shares_applied
        if completed:
            self._pending.pop(action_id, None)
            self._completed.add(action_id)
        held_after = self._ledger._ledger_holding(event.security)
        self._ledger._ledger_verify_share_credit(event.security, held_before, free_shares, held_after)
        if cash_dividend == 0 and free_shares == 0 and not completed:
            return None
        rights_entitled = (
            self._ledger._ledger_round_shares(eligible * event.rights_ratio)
            if pending.rights_recorded
            else 0
        )
        pending.rights_recorded = False
        cash_after = self._ledger._ledger_cash()
        conservation_delta = cash_after - (cash_before + cash_dividend)
        self._ledger._ledger_verify_conservation(event.security, conservation_delta)
        return CorporateActionApplication(
            action_id, event.security, event.ex_date, event.kinds,
            held_before, held_after, cash_before, cash_after,
            cash_dividend=cash_dividend,
            free_shares=free_shares,
            rights_entitled_shares=rights_entitled,
            rights_subscribed_shares=0,
            rights_declined_shares=rights_entitled,
            rights_cash=0.0,
            disposition="declined_by_policy" if rights_entitled else "applied",
            conservation_delta=conservation_delta,
            broker_reference=self._ledger._ledger_broker_reference(),
        )

    def _corporate_action_receivables(self) -> tuple[CorporateActionReceivable, ...]:
        receivables: list[CorporateActionReceivable] = []
        for action_id in sorted(self._pending):
            pending = self._pending[action_id]
            event = pending.event
            eligible = pending.eligible_shares
            cash_amount = (
                0.0
                if pending.cash_applied
                else eligible * event.cash_per_share * (
                    1 - self._withholding_rate(event.security)
                )
            )
            share_count = (
                0
                if pending.shares_applied
                else self._ledger._ledger_round_shares(eligible * (event.bonus_ratio + event.transfer_ratio))
            )
            if cash_amount == 0 and share_count == 0:
                continue
            receivables.append(
                CorporateActionReceivable(
                    action_id=action_id,
                    security=event.security,
                    cash_amount=cash_amount,
                    share_count=share_count,
                    payment_date=event.payment_date,
                    listing_date=event.listing_date,
                    mark_price=self._ledger._ledger_receivable_mark(event.security),
                )
            )
        return tuple(receivables)

    def _already_applied_application(self, event: CorporateActionEvent) -> CorporateActionApplication:
        held = self._ledger._ledger_holding(event.security)
        cash = self._ledger._ledger_cash()
        return CorporateActionApplication(
            self._action_id(event), event.security, event.ex_date, event.kinds,
            held, held, cash, cash, disposition="already_applied",
            broker_reference=self._ledger._ledger_broker_reference(),
        )

    def _pending_application(
        self,
        event: CorporateActionEvent,
        *,
        disposition: str,
    ) -> CorporateActionApplication:
        held = self._ledger._ledger_holding(event.security)
        eligible = self._pending[self._action_id(event)].eligible_shares
        rights = self._ledger._ledger_round_shares(eligible * event.rights_ratio)
        return CorporateActionApplication(
            self._action_id(event), event.security, event.ex_date, event.kinds,
            held, held, self._ledger._ledger_cash(), self._ledger._ledger_cash(),
            rights_entitled_shares=rights,
            rights_declined_shares=rights,
            disposition=disposition,
            broker_reference=self._ledger._ledger_broker_reference(),
        )
