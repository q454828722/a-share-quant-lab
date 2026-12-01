"""Domestic individual dividend tax lots under Caishui 2012/85 and 2015/101.

Trade quantities are netted daily before FIFO aging. NAV uses an explicitly
conservative liquidation-tax reserve in addition to already payable taxes.
"""
from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass, field
from datetime import date
from math import isfinite

from contracts.models import CorporateActionEvent, SecurityId


@dataclass
class DividendClaim:
    base_per_share: float
    initial_rate: float


@dataclass
class TaxLot:
    shares: int
    acquired: date
    claims: list[DividendClaim] = field(default_factory=list)


def anniversary(day: date, months: int) -> date:
    year, month0 = divmod(day.year * 12 + day.month - 1 + months, 12)
    month = month0 + 1
    return date(year, month, min(day.day, monthrange(year, month)[1]))


def withholding_rate(event: CorporateActionEvent) -> float:
    if event.record_date is None:
        raise ValueError("personal dividend tax requires an evidenced record date")
    if event.record_date < date(2013, 1, 1):
        raise ValueError("pre-2013 personal dividend tax is unsupported")
    if event.record_date == date(2015, 9, 8):
        raise ValueError("2015-09-08 transition record date requires event-specific tax evidence")
    return .05 if event.record_date < date(2015, 9, 8) else 0.


def final_rate(acquired: date, sold: date, initial_rate: float) -> float:
    if sold < acquired:
        raise ValueError("tax disposal date precedes acquisition")
    # Sale on the anniversary includes exactly one month/year through the
    # previous calendar day and remains inside the inclusive tax bracket.
    if sold <= anniversary(acquired, 1):
        return .20
    if sold <= anniversary(acquired, 12):
        return .10
    return initial_rate


class PersonalTaxLedger:
    def __init__(self) -> None:
        self.lots: dict[SecurityId, list[TaxLot]] = {}
        self.daily_net: dict[SecurityId, int] = {}
        self.scheduled: list[tuple[date, float]] = []
        self.payable = 0.
        self.paid = 0.
        self.events: set[str] = set()
        self.day: date | None = None
        self.closed = False

    def begin_day(self, day: date) -> None:
        if self.day is not None and (day <= self.day or not self.closed):
            raise ValueError("personal tax ledger requires monotonic, closed trading days")
        self.day, self.closed = day, False
        self._mature()

    def _mature(self) -> None:
        remaining = []
        for due, amount in self.scheduled:
            if self.day is not None and due <= self.day:
                self.payable += amount
            else:
                remaining.append((due, amount))
        self.scheduled = remaining

    def entitle(self, event: CorporateActionEvent, eligible: int) -> None:
        if self.day is None or self.closed or event.entitlement_session != self.day:
            raise ValueError("personal tax entitlement requires its open accounting session")
        if self.daily_net.get(event.security, 0):
            raise ValueError("dividend entitlement must precede same-day acquisitions or trades")
        action_id = event.action_id or f"{event.security.code}:{event.ex_date}"
        if action_id in self.events:
            raise ValueError("duplicate personal tax entitlement")
        lots = self.lots.get(event.security, [])
        if sum(lot.shares for lot in lots) != eligible:
            raise ValueError("personal tax lots do not match dividend entitlement shares")
        rate = withholding_rate(event)
        stock_base = event.taxable_stock_per_share
        if (event.bonus_ratio or event.transfer_ratio) and stock_base is None:
            raise ValueError("stock distribution requires evidenced taxable base per original share")
        base = event.cash_per_share + (stock_base or 0.)
        due = event.payment_date if event.cash_per_share else event.listing_date
        if due is None and base:
            raise ValueError("personal tax requires an explicit distribution settlement date")
        for lot in lots:
            lot.claims.append(DividendClaim(base, rate))
        if rate and due is not None:
            self.scheduled.append((due, eligible * base * rate))
        self.events.add(action_id)
        self._mature()

    def grant_shares(self, security: SecurityId, shares: int) -> None:
        if self.day is None or shares <= 0:
            raise ValueError("invalid distributed tax lot")
        # Statutory end-of-day netting includes distributed acquisitions.
        self.trade(security, shares)

    def trade(self, security: SecurityId, signed_shares: int) -> None:
        if self.day is None or self.closed:
            raise ValueError("personal tax trades require an open day")
        self.daily_net[security] = self.daily_net.get(security, 0) + signed_shares

    def close_day(self, day: date) -> None:
        if day != self.day or self.closed:
            raise ValueError("personal tax day mismatch or duplicate close")
        for security, net in self.daily_net.items():
            lots = self.lots.setdefault(security, [])
            if net > 0:
                lots.append(TaxLot(net, day))
            elif net < 0:
                remaining = -net
                if remaining > sum(lot.shares for lot in lots):
                    raise ValueError("personal tax disposal exceeds recorded lots")
                for lot in lots:
                    used = min(lot.shares, remaining)
                    self.payable += used * sum(claim.base_per_share *
                        (final_rate(lot.acquired, day, claim.initial_rate) - claim.initial_rate) for claim in lot.claims)
                    lot.shares -= used
                    remaining -= used
                    if not remaining:
                        break
                self.lots[security] = [lot for lot in lots if lot.shares]
        self.daily_net.clear()
        self.closed = True

    def collect(self, available_cash: float) -> float:
        if not isfinite(available_cash):
            raise ValueError("nonfinite personal tax cash")
        amount = min(max(available_cash, 0.), self.payable)
        self.payable -= amount
        self.paid += amount
        return amount

    def liability(self, day: date) -> float:
        contingent = sum(lot.shares * claim.base_per_share *
            (final_rate(lot.acquired, day, claim.initial_rate) - claim.initial_rate)
            for lots in self.lots.values() for lot in lots for claim in lot.claims)
        return self.payable + sum(amount for _, amount in self.scheduled) + contingent
