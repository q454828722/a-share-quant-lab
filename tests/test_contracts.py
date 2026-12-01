from dataclasses import replace
from datetime import date, datetime

import pytest

from contracts.models import (
    CorporateActionEvent,
    CorporateActionKind,
    CorporateActionReceivable,
    PortfolioState,
    RightsIssuePolicy,
    SecurityId,
    StrategyParams,
)


def test_security_normalizes_joinquant_suffix() -> None:
    assert SecurityId("600188.XSHG").code == "600188.SH"
    assert SecurityId("002016.XSHE").code == "002016.SZ"


def test_empty_portfolio_value_is_cash() -> None:
    state = PortfolioState(datetime(2020, 1, 1), 200_000.0, {})
    assert state.total_value == 200_000.0


def test_legacy_corporate_action_constructor_remains_compatible() -> None:
    event = CorporateActionEvent(SecurityId("600000.SH"), date(2020, 1, 2), 0.1, 0.2, 0.3)
    assert event.cash_per_share == 0.1
    assert event.rights_ratio == 0.0
    assert event.kinds == frozenset({
        CorporateActionKind.CASH_DIVIDEND,
        CorporateActionKind.BONUS_ISSUE,
        CorporateActionKind.CAPITALIZATION,
    })


def test_corporate_action_credit_dates_require_explicit_settlement() -> None:
    event = CorporateActionEvent(
        SecurityId("300319.SZ"),
        date(2017, 6, 19),
        cash_per_share=0.1380387,
        transfer_ratio=1.9719819,
        payment_date=date(2017, 6, 20),
        listing_date=date(2017, 6, 21),
        market_effective_date=date(2017, 6, 19),
    )
    assert event.cash_credit_date == date(2017, 6, 20)
    assert event.share_credit_date == date(2017, 6, 21)

    no_listing = replace(event, listing_date=None)
    assert no_listing.cash_credit_date == date(2017, 6, 20)
    assert no_listing.share_credit_date is None

    no_settlement = replace(event, payment_date=None, listing_date=None)
    assert no_settlement.cash_credit_date is None
    assert no_settlement.share_credit_date is None

    later_market_observation = replace(event, market_effective_date=date(2017, 6, 22))
    assert later_market_observation.cash_credit_date == date(2017, 6, 20)
    assert later_market_observation.share_credit_date == date(2017, 6, 21)


def test_corporate_action_settlement_dates_cannot_precede_legal_ex_date() -> None:
    with pytest.raises(ValueError, match="payment_date"):
        CorporateActionEvent(
            SecurityId("300319.SZ"),
            date(2017, 6, 19),
            cash_per_share=0.1,
            payment_date=date(2017, 6, 18),
        )
    with pytest.raises(ValueError, match="listing_date"):
        CorporateActionEvent(
            SecurityId("300319.SZ"),
            date(2017, 6, 19),
            transfer_ratio=1.0,
            listing_date=date(2017, 6, 18),
        )


def test_receivables_are_nav_assets_but_not_spendable_cash() -> None:
    security = SecurityId("300319.SZ")
    receivable = CorporateActionReceivable(
        action_id="300319-20170619",
        security=security,
        cash_amount=13.8,
        share_count=197,
        payment_date=None,
        listing_date=None,
        mark_price=10.0,
    )
    state = PortfolioState(
        datetime(2017, 6, 19),
        100.0,
        {},
        corporate_action_receivables=(receivable,),
    )

    assert state.cash == 100.0
    assert state.receivable_value == pytest.approx(1_983.8)
    assert state.total_value == pytest.approx(2_083.8)


def test_rights_issue_requires_complete_positive_terms() -> None:
    with pytest.raises(ValueError, match="positive ratio"):
        CorporateActionEvent(
            SecurityId("601988.SH"),
            date(2010, 11, 11),
            kinds=frozenset({CorporateActionKind.RIGHTS_ISSUE}),
            available_date=date(2010, 10, 29),
            record_date=date(2010, 11, 2),
        )


def test_formal_rights_policy_is_frozen_to_decline() -> None:
    assert StrategyParams().rights_issue_policy is RightsIssuePolicy.DECLINE
