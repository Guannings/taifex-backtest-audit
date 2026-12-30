"""When the rules act, and on what: the day new positions are written, the day everything is sold, and the account
value the positions are sized on.

The engine is the real one. The market and the state of each day are set by hand: one table of prices per contract,
with no change of contract month and every day opening where the day before settled, and for each day the numbers
the state is read from. That makes the arithmetic small enough to do in the head: one gold contract at 20,000 is
worth the NT$2,000,000 the account starts with, so a fall of 1% in gold is a fall of 1% in the account.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from taifex_backtest.backtest.engine import BacktestEngine, Market, Prepared
from taifex_backtest.config import StrategyConfig
from taifex_backtest.data.contracts import CONTRACT_SPECS, margin_required
from taifex_backtest.strategy.regime import TAIEXRegimeClassifier

# What a day's state is read from (see `TAIEXRegimeClassifier.get_regime`; the volatility line is the default, 0.25).
STATES = {
    'QUIET': dict(ml_prob=0.50, above=True, realized_vol=0.10, momentum_21d=0.00),
    'TRENDING': dict(ml_prob=0.80, above=True, realized_vol=0.10, momentum_21d=0.10),
    'VOLATILE': dict(ml_prob=0.50, above=True, realized_vol=0.27, momentum_21d=0.00),
    'CRASH': dict(ml_prob=0.30, above=False, realized_vol=0.35, momentum_21d=-0.12),
}


def table(days, settlements):
    """One contract's rows as `daily.continuous` makes them, for settlement prices given by hand. The month never
    changes, and each day opens at the settlement of the day before."""
    settle = pd.Series(np.asarray(settlements, dtype=float), index=days)
    opens = settle.shift(1).fillna(settle.iloc[0])
    return pd.DataFrame({
        'month': '209912', 'open': opens, 'high': np.maximum(opens, settle), 'low': np.minimum(opens, settle), 'close': settle,
        'settlement': settle, 'volume': 1000.0, 'open_interest': 500.0, 'next_settlement': settle, 'next_volume': 1000.0, 'rolled': False,
        'adj_settlement': settle, 'adj_open': opens, 'pts_settlement': settle, 'pts_open': opens,
    }, index=days)


def drive(prices, states, config=None, start='2024-01-01'):
    """Run the engine over `prices` ({contract: a settlement for every day}) with each day's state given: a name
    from `STATES`, or the numbers themselves. Returns (the day-by-day records, the engine)."""
    config = config or StrategyConfig()
    n = len(next(iter(prices.values())))
    days = pd.bdate_range(start, periods=n, name='date')
    states = [states] * n if isinstance(states, (str, dict)) else list(states)
    rows = [dict(STATES[s]) if isinstance(s, str) else dict(s) for s in states]
    features = pd.DataFrame([{k: v for k, v in row.items() if k not in ('ml_prob', 'above')} for row in rows], index=days)
    for name in ('institutional_flow', 'put_call_ratio', 'momentum_5d'):
        if name not in features:
            features[name] = 0.0
    prepared = Prepared(
        prices=pd.Series(20000.0, index=days), features=features, returns=pd.Series(dtype=float),
        above_sma=pd.Series([row['above'] for row in rows], index=days),
        classifier=TAIEXRegimeClassifier(config), ml_probs=pd.Series([row['ml_prob'] for row in rows], index=days),
    )
    engine = BacktestEngine(config)
    market = Market({symbol: table(days, values) for symbol, values in prices.items()})
    records = engine.run(market, start_date=days[0].strftime('%Y-%m-%d'), end_date=days[-1].strftime('%Y-%m-%d'), prepared=prepared)
    return records, engine


def written_on(records, symbol='TGF'):
    """The days (counted from 0) on which targets were written for the next open."""
    return [i for i, value in enumerate(records['target_' + symbol]) if not np.isnan(value)]


GOLD = 20000.0      # one gold contract (NT$100 a point until July 2026) is then worth the account's NT$2,000,000


# ---------------------------------------------------------------- when new positions are written

def test_with_nothing_happening_new_positions_are_written_every_18_trading_days():
    records, engine = drive({'TGF': [GOLD] * 60}, 'QUIET')
    assert written_on(records) == [0, 18, 36, 54], 'on the first day, and then as soon as 18 trading days have passed: not on the 17th, not on the 19th'
    assert list(records['pos_TGF'].iloc[:3]) == [0, 1, 1], "the first day's order is filled at the second day's open"
    assert len(engine.fills) == 1, 'and the later targets are the same one contract: nothing more is traded'
    assert (StrategyConfig().min_rebalance_days, StrategyConfig().max_rebalance_days) == (10, 18)


@pytest.mark.parametrize('changes_on, written', [
    (9, [0, 18, 36, 54]),      # inside the wait: not acted on that day, and not on the day the wait ends either
    (10, [0, 10, 28, 46]),     # the tenth trading day after the last positions: acted on
    (13, [0, 13, 31, 49]),
    (17, [0, 17, 35, 53]),
])
def test_a_change_of_state_is_acted_on_from_the_tenth_day_and_only_on_the_day_it_happens(changes_on, written):
    records, _ = drive({'TGF': [GOLD] * 60}, ['QUIET'] * changes_on + ['VOLATILE'] * (60 - changes_on))
    assert list(records['regime'].iloc[[changes_on - 1, changes_on]]) == ['QUIET', 'VOLATILE']
    assert written_on(records) == written


def test_a_state_that_changes_and_changes_back_inside_the_wait_leaves_the_days_as_they_were():
    states = ['QUIET'] * 4 + ['VOLATILE'] * 3 + ['QUIET'] * 53
    records, _ = drive({'TGF': [GOLD] * 60}, states)
    assert written_on(records) == [0, 18, 36, 54]


@pytest.mark.parametrize('falls_on, to, written, why', [
    (12, 19100.0, [0, 12, 22, 32, 42, 52], '4.5% below the high once the wait is over: that day, and again every tenth day while it stands there'),
    (5, 19100.0, [0, 10, 20, 30, 40, 50], 'a fall inside the wait is acted on when the wait ends, because the account still stands below its high'),
    (12, 19300.0, [0, 18, 36, 54], '3.5% below the high is not enough'),
])
def test_equity_more_than_4_per_cent_below_its_high_brings_new_positions_once_the_wait_is_over(falls_on, to, written, why):
    records, _ = drive({'TGF': [GOLD] * falls_on + [to] * (60 - falls_on)}, 'QUIET')
    lost = 100 * (GOLD + 0.5 - to) + 20 + 0.0000025 * 100 * GOLD       # the points lost on one contract, the fee and the tax of buying it
    assert records['equity'].iloc[falls_on] == pytest.approx(2_000_000 - lost)
    assert written_on(records) == written, why
    assert (records['pos_TGF'].iloc[1:] == 1).all(), 'neither is a stop: the contract is held throughout'


def test_the_high_is_the_highest_the_account_has_stood_at_not_what_it_began_with():
    """Gold rises 10% and then gives back 5% of that. The account is still above the NT$2,000,000 it began with,
    and 5% below its high: new positions as soon as the wait is over."""
    records, _ = drive({'TGF': [GOLD] * 4 + [22000.0] * 8 + [20900.0] * 48}, 'QUIET')
    high, now = records['equity'].iloc[11], records['equity'].iloc[12]
    assert high == pytest.approx(2_000_000 + 100 * (22000.0 - GOLD - 0.5) - 25) and now > 2_000_000
    assert now / high - 1 == pytest.approx(-0.05, abs=1e-4)
    assert written_on(records) == [0, 12, 22, 32, 42, 52]
    # and a fall of 8.6% from that high is a stop, though the account ends above where it began
    records, _ = drive({'TGF': [GOLD] * 4 + [22000.0] * 2 + [20100.0] * 6}, 'QUIET')
    assert records['equity'].iloc[6] > 2_000_000 and records['equity'].iloc[6] / records['equity'].iloc[5] - 1 == pytest.approx(-0.0864, abs=1e-4)
    assert records['target_TGF'].iloc[6] == 0 and records['pos_TGF'].iloc[7] == 0


def test_the_rule_at_its_edges():
    """`_should_rebalance` asked directly, one condition at a time."""
    ask = BacktestEngine(StrategyConfig())._should_rebalance
    account = lambda equity: SimpleNamespace(equity=equity)
    calm = dict(regime='QUIET', prev_regime='QUIET', regime_days=7, ml_prob=0.5, last_rebalance_ml_prob=0.5, portfolio=account(2_000_000.0), peak_equity=2_000_000.0)
    changed = {**calm, 'regime': 'VOLATILE', 'regime_days': 1}
    fallen = lambda equity: {**calm, 'portfolio': account(equity)}

    assert not ask(days_since_rebalance=9, **changed) and not ask(days_since_rebalance=9, **fallen(1_000_000.0)), 'on the ninth day nothing is acted on'
    assert ask(days_since_rebalance=10, **changed), 'on the tenth a change of state is'
    assert not ask(days_since_rebalance=10, **{**changed, 'regime_days': 2}), 'but only on the day of the change'
    assert not ask(days_since_rebalance=10, **{**calm, 'regime_days': 1}), 'and a first day in the same state is no change'
    assert not ask(days_since_rebalance=17, **calm) and ask(days_since_rebalance=18, **calm) and ask(days_since_rebalance=40, **calm)

    assert not ask(days_since_rebalance=12, **fallen(1_920_000.0)), 'exactly 4% below the high is not more than 4%'
    assert ask(days_since_rebalance=12, **fallen(1_919_999.0)) and not ask(days_since_rebalance=12, **fallen(1_921_000.0))
    assert not ask(days_since_rebalance=12, **{**calm, 'portfolio': account(2_100_000.0)}), 'above the high there is no fall'

    moved = {**calm, 'ml_prob': 0.95, 'last_rebalance_ml_prob': 0.05}
    assert not ask(days_since_rebalance=12, **moved), "the model changing its mind is not one of the three triggers: that one is switched off"
    assert StrategyConfig().ml_prob_change_threshold == 1.0, 'a probability cannot move by more than 1'
    assert BacktestEngine(StrategyConfig(ml_prob_change_threshold=0.5))._should_rebalance(days_since_rebalance=12, **moved), 'it is there, for a setting under 1'


# ---------------------------------------------------------------- the stop

def test_everything_is_sold_at_the_next_open_when_equity_has_fallen_more_than_8_per_cent_from_its_high():
    records, engine = drive({'TGF': [GOLD] * 6 + [18300.0] * 54}, 'QUIET')
    assert records['equity'].iloc[6] == pytest.approx(2_000_000 - 100 * (GOLD + 0.5 - 18300.0) - 25), '8.5% below the high at the close of day 6'
    assert records['target_TGF'].iloc[6] == 0 and records['pos_TGF'].iloc[6] == 1, 'the order to sell is written at that close'
    assert list(records['pos_TGF'].iloc[7:23]) == [0] * 16, 'and filled at the next open'
    sale = engine.fills[1]
    assert (sale['date'], sale['contracts'], sale['kind']) == (records.index[7], -1, 'order')
    assert sale['price'] == 18300.0 and sale['points'] == 18300.0 - CONTRACT_SPECS['TGF'].tick_size, 'at the opening price, one tick worse'


def test_after_a_stop_the_high_is_the_equity_at_the_stop_and_the_wait_begins_again():
    """The stop falls on day 6, five days after the contract was bought. New positions come 17 trading days after
    it (the stop's own day is the first of the 18). Were the wait not begun again they would come on day 18; were
    the high still the old one, the account would stand 8.5% below it on the tenth day and be given positions then,
    only to be stopped again the day after."""
    prices = [GOLD] * 6 + [18300.0] * 24 + [17750.0] * 30
    records, engine = drive({'TGF': prices}, 'QUIET')
    assert written_on(records) == [0, 6, 23, 41, 59]
    assert list(records['target_TGF'].iloc[[0, 6, 23, 41, 59]]) == [1, 0, 1, 1, 1]
    assert list(records['pos_TGF'].iloc[[6, 7, 23, 24, 59]]) == [1, 0, 0, 1, 1]
    # from day 30 the account stands 3% below its new high and 11% below the old one: neither the 4% nor a stop
    new_high, later = records['equity'].iloc[6], records['equity'].iloc[30]
    assert later / new_high - 1 == pytest.approx(-0.0301, abs=2e-4) and later / 2_000_000 - 1 < -0.11
    assert [f['contracts'] for f in engine.fills] == [1, -1, 1], 'bought, stopped out, bought again, and held'


@pytest.mark.parametrize('volatility, fall, stopped', [
    (0.10, 0.075, False), (0.10, 0.085, True),      # at or under 15% volatility the stop is 8%
    (0.05, 0.075, False), (0.05, 0.085, True),      # ... and never narrower than that
    (0.225, 0.11, False), (0.225, 0.13, True),      # at one and a half times 15%, one and a half times 8%: 12%
    (0.30, 0.15, False), (0.30, 0.17, True),        # at twice 15%, 16%
    (0.60, 0.15, False), (0.60, 0.17, True),        # ... and never wider
])
def test_the_stop_widens_with_volatility_up_to_twice_and_never_narrows(volatility, fall, stopped):
    state = dict(ml_prob=0.5, above=True, realized_vol=volatility, momentum_21d=0.0)
    records, _ = drive({'TGF': [GOLD] * 6 + [GOLD * (1 - fall)] * 6}, state)
    assert records['pos_TGF'].iloc[6] == 1, 'one gold contract, whatever the state'
    assert records['equity'].iloc[6] / 2_000_000 - 1 == pytest.approx(-fall, abs=1e-4)
    if stopped:
        assert records['target_TGF'].iloc[6] == 0 and records['pos_TGF'].iloc[7] == 0
    else:
        assert np.isnan(records['target_TGF'].iloc[6]) and records['pos_TGF'].iloc[7] == 1


# ---------------------------------------------------------------- what the positions are sized on

def test_positions_are_sized_on_what_the_account_is_worth_that_day_not_on_what_it_began_with():
    """The index future stands still and gold doubles in seventeen days, so the account doubles. On day 18 a gold
    contract needs NT$538,400 of margin: more than a quarter of the NT$2,000,000 the account began with, less than
    a quarter of the NT$4,000,000 it is worth. And a tenth of the account now buys the margin of five mini index
    contracts where it bought two."""
    gold = [GOLD + GOLD * min(day, 17) / 17 for day in range(40)]
    records, _ = drive({'MTX': [20000.0] * 40, 'TGF': gold}, 'TRENDING')
    assert written_on(records, 'MTX') == [0, 18, 36]
    assert dict(records[['target_MTX', 'target_TGF']].iloc[0]) == {'target_MTX': 1, 'target_TGF': 1}
    assert records['equity'].iloc[18] == pytest.approx(4_000_000, rel=1e-3)
    assert margin_required('TGF', 40000.0, records.index[18]) == pytest.approx(538_400) and 2_000_000 * 0.25 < 538_400 < records['equity'].iloc[18] * 0.25
    assert records['target_TGF'].iloc[18] == 1, 'the limit of a quarter is a quarter of the account as it stands'
    assert records['target_MTX'].iloc[18] == 2, 'and the index leg is counted from the account as it stands: half of five contracts, where it was half of two'


def test_the_margin_all_positions_may_take_together_is_three_quarters_of_the_account_as_it_stands():
    """The same doubling, with a sector future at 100,000 beside it (NT$622,000 of margin a contract). On day 18 the
    rules ask for two index contracts, one of gold and two of the sector: NT$1,936,400 of margin. That is within
    three quarters of NT$4,000,000 and over three quarters of the NT$2,000,000 the account began with, where all
    three would be scaled down together and the index leg would come out at one."""
    gold = [GOLD + GOLD * min(day, 17) / 17 for day in range(40)]
    records, _ = drive({'MTX': [20000.0] * 40, 'TGF': gold, 'XIF': [100000.0] * 40}, 'TRENDING')
    targets = ['target_MTX', 'target_TGF', 'target_XIF']
    asked = 2 * margin_required('MTX', 20000.0, '2024-01-25') + margin_required('TGF', 40000.0, '2024-01-25') + 2 * margin_required('XIF', 100000.0, '2024-01-25')
    assert asked == pytest.approx(1_936_400) and 2_000_000 * 0.75 < asked < records['equity'].iloc[18] * 0.75
    assert list(records[targets].iloc[0]) == [1, 1, 0], 'at the start one sector contract is over a quarter of the account'
    assert list(records[targets].iloc[18]) == [2, 1, 1], 'nothing is scaled down; the second sector contract alone is over the quarter one position may take'


def test_how_long_a_state_has_lasted_is_what_it_has_lasted():
    """In a crash the rules ask for three gold contracts, scaled by a conviction that grows with the days the state
    has lasted. On its first day that makes two; once it has lasted ten days and more, three."""
    records, _ = drive({'TGF': [6000.0] * 40}, 'CRASH')
    assert set(records['regime']) == {'CRASH'} and written_on(records) == [0, 18, 36]
    first_day = 0.40 * 0.4 + 0.25 * 1.0 + 0.20 * 0.1           # the model 0.2 from one half, the fall, one day of ten
    lasted = 0.40 * 0.4 + 0.25 * 1.0 + 0.20 * 1.0
    assert int(3 * (0.75 + 0.5 * first_day)) == 2 and int(3 * (0.75 + 0.5 * lasted)) == 3
    assert list(records['target_TGF'].iloc[[0, 18, 36]]) == [2, 3, 3]


def test_margin_is_that_of_the_contract_as_it_is_that_day():
    """Gold at 40,000 and the sector future at 90,000. Until 3 July 2026 one contract of either needs more margin
    than a quarter of the account, and none is held. From 6 July each contract is a tenth of the size."""
    records, _ = drive({'TGF': [40000.0] * 30, 'XIF': [90000.0] * 30}, 'QUIET', start='2026-06-22')
    assert [str(d.date()) for d in records.index[[0, 9, 10, 18]]] == ['2026-06-22', '2026-07-03', '2026-07-06', '2026-07-16']
    assert written_on(records) == [0, 18]
    assert margin_required('TGF', 40000.0, '2026-06-22') == pytest.approx(538_400) and margin_required('XIF', 90000.0, '2026-06-22') == pytest.approx(559_800)
    assert dict(records[['target_TGF', 'target_XIF']].iloc[0]) == {'target_TGF': 0, 'target_XIF': 0}, 'each over the NT$500,000 one position may take'
    assert dict(records[['target_TGF', 'target_XIF']].iloc[18]) == {'target_TGF': 1, 'target_XIF': 1}, 'a tenth of that each: held'
    assert records['margin_util'].iloc[-1] == pytest.approx((53_840 + 55_980) / records['equity'].iloc[-1]), 'and booked at a tenth as well'


def test_the_21_day_return_is_the_one_the_rules_read():
    """With the 21-day return up and the 5-day return down, a trending market is followed up. With the 21-day
    return down 12% and volatility high it is a crash, whatever the last five days did."""
    up = dict(ml_prob=0.8, above=True, realized_vol=0.10, momentum_21d=0.08, momentum_5d=-0.08)
    records, _ = drive({'MTX': [20000.0] * 5}, up)
    assert records['regime'].iloc[0] == 'TRENDING' and records['momentum_21d'].iloc[0] == 0.08 and records['target_MTX'].iloc[0] == 1
    down = dict(ml_prob=0.5, above=True, realized_vol=0.35, momentum_21d=-0.12, momentum_5d=0.02)
    records, _ = drive({'MTX': [20000.0] * 5}, down)
    assert records['regime'].iloc[0] == 'CRASH' and records['momentum_21d'].iloc[0] == -0.12 and records['target_MTX'].iloc[0] == -1


def test_a_day_the_model_says_nothing_about_is_read_with_a_probability_of_one_half():
    """Before the model's first window there is no probability. Such a day is read as one half: above the average
    and calm, that is QUIET, where any probability over 0.55 would make it TRENDING."""
    no_model = dict(ml_prob=np.nan, above=True, realized_vol=0.10, momentum_21d=0.0)
    records, _ = drive({'MTX': [20000.0] * 5, 'TGF': [GOLD] * 5}, no_model)
    assert (records['ml_prob'] == 0.5).all() and set(records['regime']) == {'QUIET'}
    assert records['target_TGF'].iloc[0] == 1 and np.isnan(records['target_MTX'].iloc[0]), 'one gold contract; nothing is asked of the index leg'
    assert (records['pos_MTX'] == 0).all() and list(records['pos_TGF']) == [0, 1, 1, 1, 1], 'no index position without a probability above 0.55'
    trending = dict(ml_prob=0.56, above=True, realized_vol=0.10, momentum_21d=0.0)
    assert set(drive({'MTX': [20000.0] * 5, 'TGF': [GOLD] * 5}, trending)[0]['regime']) == {'TRENDING'}


# ---------------------------------------------------------------- every contract a multiple of the index future

def test_a_contract_priced_as_a_multiple_of_the_index_future_takes_every_price_from_it():
    days = pd.bdate_range('2024-01-01', periods=6, name='date')
    rng = np.random.default_rng(0)
    prices = ['open', 'high', 'low', 'close', 'settlement', 'next_settlement', 'adj_settlement', 'adj_open', 'pts_settlement', 'pts_open']
    index = pd.DataFrame({name: 20000.0 + rng.normal(0, 100, 6) for name in prices}, index=days)
    index['month'], index['rolled'], index['volume'], index['open_interest'], index['next_volume'] = '202402', [False, True] * 3, 70000.0, 90000.0, 800.0
    own = pd.DataFrame({name: 6000.0 + rng.normal(0, 30, 6) for name in prices}, index=days)
    own['month'], own['rolled'], own['volume'], own['open_interest'], own['next_volume'] = '202404', False, 130.0, 900.0, 3.0
    market = Market({'TX': index, 'TGF': own, 'XIF': own.copy()})
    flat = market.as_index_multiples({'TGF': 0.3})
    for name in prices:
        np.testing.assert_allclose(flat.series['TGF'][name], index[name] * 0.3, err_msg=name)
    assert list(flat.series['TGF']['rolled']) == list(index['rolled']) and (flat.series['TGF']['month'] == '202402').all(), "and the index future's changes of month with them"
    pd.testing.assert_frame_equal(flat.series['TX'], index)
    pd.testing.assert_frame_equal(flat.series['XIF'], own)        # a contract that was not named keeps its own prices
    pd.testing.assert_frame_equal(market.series['TGF'], own)      # and the market it was made from is as it was
