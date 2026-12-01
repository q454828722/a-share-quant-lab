from datetime import date, datetime

import pytest

from adapters.hikyuu.runtime import HikyuuBroker
from adapters.personal_tax import PersonalTaxLedger, final_rate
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
    StrategyParams,
)

SECURITY = SecurityId("600000.SH")


def dividend(day, **kwargs):
    return CorporateActionEvent(
        SECURITY, day, cash_per_share=1, record_date=day,
        available_date=day, market_effective_date=day, payment_date=day,
        evidence_status=EvidenceStatus.PRIMARY_VERIFIED,
        reconciliation_status=ReconciliationStatus.EXACT, **kwargs,
    )


@pytest.mark.parametrize("sold,rate", [
    (date(2020, 2, 29), .2), (date(2020, 3, 1), .1),
    (date(2021, 1, 31), .1), (date(2021, 2, 1), 0),
])
def test_calendar_holding_boundaries(sold, rate):
    assert final_rate(date(2020, 1, 31), sold, 0) == rate


def test_fifo_partial_sale_daily_net_and_unpaid_tax():
    ledger = PersonalTaxLedger()
    ledger.begin_day(date(2019, 1, 2))
    ledger.trade(SECURITY, 100)
    ledger.close_day(date(2019, 1, 2))
    ledger.begin_day(date(2020, 6, 1))
    ledger.trade(SECURITY, 200)
    ledger.close_day(date(2020, 6, 1))
    ledger.begin_day(date(2020, 6, 2))
    ledger.entitle(dividend(date(2020, 6, 2)), 300)
    ledger.trade(SECURITY, -100)
    ledger.trade(SECURITY, 100)
    ledger.close_day(date(2020, 6, 2))
    assert ledger.payable == 0
    assert ledger.liability(date(2020, 6, 2)) == pytest.approx(40)
    ledger.begin_day(date(2020, 6, 3))
    ledger.trade(SECURITY, -150)
    ledger.close_day(date(2020, 6, 3))
    assert ledger.payable == pytest.approx(10)
    assert ledger.collect(3) == 3
    assert ledger.payable == pytest.approx(7)
    assert ledger.liability(date(2020, 6, 3)) == pytest.approx(37)


def test_old_regime_initial_withholding_and_additional_sale_tax():
    ledger = PersonalTaxLedger()
    ledger.begin_day(date(2014, 6, 1))
    ledger.trade(SECURITY, 100)
    ledger.close_day(date(2014, 6, 1))
    ledger.begin_day(date(2014, 6, 2))
    ledger.entitle(dividend(date(2014, 6, 2)), 100)
    assert ledger.collect(100) == 5
    ledger.trade(SECURITY, -100)
    ledger.close_day(date(2014, 6, 2))
    assert ledger.collect(100) == pytest.approx(15)
    assert ledger.paid == pytest.approx(20)
    assert ledger.liability(date(2014, 6, 2)) == 0


def test_missing_stock_tax_basis_fails_before_recording_entitlement():
    ledger = PersonalTaxLedger()
    ledger.begin_day(date(2020, 6, 1))
    ledger.trade(SECURITY, 100)
    ledger.close_day(date(2020, 6, 1))
    ledger.begin_day(date(2020, 6, 2))
    with pytest.raises(ValueError, match="taxable base"):
        ledger.entitle(dividend(date(2020, 6, 2), transfer_ratio=.1), 100)
    assert not ledger.events
    assert not ledger.lots[SECURITY][0].claims


def test_distributed_shares_and_sales_are_netted_at_day_end():
    ledger = PersonalTaxLedger()
    ledger.begin_day(date(2020, 6, 1))
    ledger.trade(SECURITY, 1000)
    ledger.close_day(date(2020, 6, 1))
    ledger.begin_day(date(2020, 6, 2))
    ledger.entitle(dividend(date(2020, 6, 2)), 1000)
    ledger.grant_shares(SECURITY, 100)
    ledger.trade(SECURITY, -100)
    ledger.close_day(date(2020, 6, 2))
    assert ledger.payable == 0
    assert ledger.lots[SECURITY][0].shares == 1000
    assert ledger.lots[SECURITY][0].acquired == date(2020, 6, 1)


def test_sale_before_payment_retains_scheduled_initial_tax():
    from dataclasses import replace

    ledger = PersonalTaxLedger()
    ledger.begin_day(date(2014, 6, 1))
    ledger.trade(SECURITY, 100)
    ledger.close_day(date(2014, 6, 1))
    ledger.begin_day(date(2014, 6, 2))
    ledger.entitle(replace(dividend(date(2014, 6, 2)), payment_date=date(2014, 6, 5)), 100)
    ledger.trade(SECURITY, -100)
    ledger.close_day(date(2014, 6, 2))
    assert ledger.collect(100) == pytest.approx(15)
    assert ledger.liability(date(2014, 6, 2)) == pytest.approx(5)
    ledger.begin_day(date(2014, 6, 5))
    assert ledger.collect(100) == pytest.approx(5)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("year", [2014, 2020])
def test_broker_dividend_sale_and_nav_tax_accounting(tmp_path, native, year):
    params = StrategyParams(account_tax_model="cn_individual_fifo", slippage_rate=0)
    broker = HikyuuBroker(20000, params, registry_dir=tmp_path) if native else ReferenceBroker(20000, params)

    def trade(day, side):
        moment = datetime(year, 6, day, 10)
        bar = Bar(SECURITY, moment, 10, 11, 9, 10, 100000, 1000000)
        state = DailyMarketState(SECURITY, moment.date(), False, False, 11, 9, 100000000)
        broker.submit(OrderIntent(str(day), moment, SECURITY, side, 1000, ExecutionPhase.BUY if side is Side.BUY else ExecutionPhase.SELL))
        assert broker.process(moment, {SECURITY: bar}, {SECURITY: state})

    broker.begin_day(date(year, 6, 1))
    trade(1, Side.BUY)
    broker.close_day(date(year, 6, 1))
    cash = broker.portfolio(datetime(year, 6, 1, 15)).cash
    broker.begin_day(date(year, 6, 2))
    broker.apply_corporate_action(dividend(date(year, 6, 2)))
    broker.close_day(date(year, 6, 2))
    portfolio = broker.portfolio(datetime(year, 6, 2, 15))
    initial = 50 if year == 2014 else 0
    assert portfolio.cash == pytest.approx(cash + 1000 - initial, abs=.01)
    assert portfolio.tax_liability == pytest.approx(200 - initial)
    # No close-of-day re-mark here: the position sits at the ex-reference price
    # 10 - 1 = 9, so the holder is down exactly the 200 of dividend tax.
    assert portfolio.total_value == pytest.approx(cash + 9800, abs=.01)
    broker.begin_day(date(year, 6, 3))
    trade(3, Side.SELL)
    broker.close_day(date(year, 6, 3))
    portfolio = broker.portfolio(datetime(year, 6, 3, 15))
    assert portfolio.tax_liability == 0
    sale = broker.fills()[-1]
    assert portfolio.cash == pytest.approx(cash + 10800 - sale.commission - sale.stamp_tax - sale.transfer_fee, abs=.01)
