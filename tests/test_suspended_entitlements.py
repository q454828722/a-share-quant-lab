from datetime import date, datetime

import duckdb
import pytest

from adapters.duckdb.runtime import DuckDBMarketData
from adapters.hikyuu.runtime import HikyuuBroker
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
)


@pytest.mark.parametrize("native", [False, True])
def test_dividend_during_suspension_is_available_before_resumption(tmp_path, native):
    broker = HikyuuBroker(20000, registry_dir=tmp_path) if native else ReferenceBroker(20000)
    security = SecurityId("600701.SH")
    moment = datetime(2017, 8, 21, 10)
    broker.begin_day(moment.date())
    bar = Bar(security, moment, 10, 11, 9, 10, 100000, 1000000)
    state = DailyMarketState(security, moment.date(), False, False, 11, 9, 100000000)
    broker.submit(OrderIntent("buy", moment, security, Side.BUY, 1000, ExecutionPhase.BUY))
    assert broker.process(moment, {security: bar}, {security: state})
    cash = broker.portfolio(moment).cash
    day = date(2017, 8, 28)
    event = CorporateActionEvent(
        security, day, cash_per_share=.023, available_date=date(2017, 8, 22),
        record_date=date(2017, 8, 25), payment_date=day, accounting_date=day,
        market_effective_date=date(2017, 9, 28), evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
        reconciliation_status=ReconciliationStatus.EXACT,
    )
    broker.begin_day(day)
    broker.apply_corporate_action(event)
    portfolio = broker.portfolio(datetime(2017, 8, 28, 9))
    assert portfolio.cash == pytest.approx(cash + 23, abs=.01)
    assert portfolio.receivable_value == 0
    broker.begin_day(date(2017, 9, 28))
    assert broker.portfolio(datetime(2017, 9, 28, 9)).cash == pytest.approx(cash + 23, abs=.01)


def test_accounting_session_cannot_precede_legal_ex_date():
    with pytest.raises(ValueError, match="accounting_date"):
        CorporateActionEvent(SecurityId("600701.SH"), date(2017, 8, 28), accounting_date=date(2017, 8, 25))


def test_adapter_routes_suspended_event_to_exchange_session():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE trade_calendar AS SELECT unnest([DATE '2017-08-28', DATE '2017-09-28']) trade_date")
        con.execute("""CREATE TABLE corporate_actions AS SELECT
            '600701.SH' security_id, DATE '2017-08-28' ex_date,
            DATE '2017-09-28' market_effective_date, .023 cash_per_share,
            0 bonus_ratio, 0 transfer_ratio, DATE '2017-08-22' available_date,
            'issuer' AS source, 'suspended-action' action_id, 'cash_dividend' action_kind,
            DATE '2017-08-22' announcement_date, DATE '2017-08-25' record_date,
            DATE '2017-08-28' payment_date, 0 rights_ratio, 0 rights_price,
            NULL::DATE subscription_start, NULL::DATE subscription_end, NULL::DATE listing_date,
            0 split_ratio, NULL::VARCHAR successor_security, '' source_url, '' source_sha256,
            'primary_verified' evidence_status, 'exact' reconciliation_status
        """)
        adapter = DuckDBMarketData(con, build_views=False)
        events = adapter.corporate_actions(date(2017, 8, 28))
        assert len(events) == 1
        assert events[0].accounting_date == date(2017, 8, 28)
        assert events[0].payment_date == date(2017, 8, 28)
        assert not adapter.corporate_actions(date(2017, 9, 28))
