"""The backtest's bookkeeping: when an order is filled and at what price, what a day's move is worth, what a trade
costs, and the limits positions are cut to. All on invented prices."""
import numpy as np
import pandas as pd
import pytest

from invented import around, market, put_files
from taifex_backtest.backtest.engine import BacktestEngine, Market
from taifex_backtest.backtest.portfolio import PortfolioTracker
from taifex_backtest.config import StrategyConfig
from taifex_backtest.data.contracts import CONTRACT_SPECS, contract_value, margin_required
from taifex_backtest.strategy.risk import RiskManager


@pytest.fixture
def run(small_config, invented_market):
    """One backtest on the invented market: (the market, the engine after its run, the day-by-day records)."""
    def go(config=None, **how):
        m = invented_market(**how)
        days = m.index_prices.index
        engine = BacktestEngine(config or small_config)
        records = engine.run(m, start_date=days[-700].strftime('%Y-%m-%d'), end_date=days[-1].strftime('%Y-%m-%d'), train_start=days[430].strftime('%Y-%m-%d'))
        return m, engine, records
    return go


# ---------------------------------------------------------------- contracts

def test_a_contract_is_worth_its_price_times_what_a_point_is_worth_that_day():
    assert CONTRACT_SPECS['MTX'].multiplier_on('2020-01-02') == 50 and CONTRACT_SPECS['TX'].multiplier_on('2020-01-02') == 200
    for symbol in ['XIF', 'TGF']:
        spec = CONTRACT_SPECS[symbol]
        assert [spec.multiplier_on(d) for d in ['2015-01-05', '2026-07-03', '2026-07-06', '2026-12-28']] == [100, 100, 10, 10]
    assert contract_value('MTX', 20000, '2024-01-02', contracts=-3) == 50 * 20000 * 3
    assert margin_required('MTX', 20000, '2024-01-02', 2) == pytest.approx(0.0770 * 50 * 20000 * 2)
    assert margin_required('XIF', 16078, '2026-08-12') == pytest.approx(10_000, rel=0.002), "the exchange's own amount on the day of its table"
    assert margin_required('TGF', 16345, '2026-07-06') == pytest.approx(22_000, rel=0.002)
    assert margin_required('TX', 45516, '2026-08-12') == pytest.approx(701_000, rel=0.002)


# ---------------------------------------------------------------- the book

def book(day='2024-03-01'):
    p = PortfolioTracker(StrategyConfig()); p.start_day(day); return p


def test_profit_is_points_times_what_a_point_is_worth_and_fees_come_off():
    p = book()
    p.record_fill('MTX', 'B', 2, fill_price=20000, real_price=20100, fee=45)
    p.update_prices({'MTX': 20130}, {'MTX': 20230})
    assert p.equity == 2_000_000 + 2 * 130 * 50 - 45
    assert p.positions['MTX'].notional == 50 * 20230 * 2, 'contract value is counted on the real price'
    assert p.total_margin_used == pytest.approx(0.0770 * 50 * 20230 * 2)
    p.record_fill('MTX', 'S', 2, fill_price=20100, real_price=20200, fee=45)
    assert p.positions == {} and p.realized_pnl == 2 * 100 * 50 and p.equity == 2_000_000 + 10_000 - 90


def test_adding_averages_the_entry_and_closing_part_books_that_part():
    p = book()
    p.record_fill('MTX', 'B', 1, 20000, 20000)
    p.record_fill('MTX', 'B', 3, 20400, 20400)
    assert p.positions['MTX'].quantity == 4 and p.positions['MTX'].avg_entry_price == 20300
    p.record_fill('MTX', 'S', 1, 20500, 20500)
    assert p.realized_pnl == 200 * 50 and p.positions['MTX'].quantity == 3 and p.positions['MTX'].avg_entry_price == 20300
    p.update_prices({'MTX': 20500}, {'MTX': 20500})
    assert p.equity == 2_000_000 + 200 * 50 + 3 * 200 * 50


def test_selling_through_zero_closes_the_long_and_opens_a_short_at_the_fill():
    p = book()
    p.record_fill('MTX', 'B', 2, 20000, 20000)
    p.record_fill('MTX', 'S', 5, 19900, 19900)
    assert p.realized_pnl == -100 * 2 * 50
    assert p.positions['MTX'].quantity == -3 and p.positions['MTX'].avg_entry_price == 19900
    p.update_prices({'MTX': 19800}, {'MTX': 19800})
    assert p.equity == 2_000_000 - 10_000 + 3 * 100 * 50, 'a short gains when the price falls'
    p.record_fill('MTX', 'B', 3, 19850, 19850)
    assert p.positions == {} and p.realized_pnl == -10_000 + 3 * 50 * 50


def test_when_the_exchange_cuts_a_contract_to_a_tenth_a_position_becomes_ten_times_as_many_worth_the_same():
    p = book('2026-07-03')
    p.record_fill('XIF', 'S', 2, 16000, 16000)
    p.update_prices({'XIF': 16100}, {'XIF': 16100})
    before = (p.equity, p.total_margin_used, p.positions['XIF'].notional)
    p.start_day('2026-07-06')
    assert p.positions['XIF'].quantity == -20 and p.positions['XIF'].multiplier == 10
    assert (p.equity, p.total_margin_used, p.positions['XIF'].notional) == pytest.approx(before)
    p.update_prices({'XIF': 16000}, {'XIF': 16000})
    assert p.equity == 2_000_000, 'back at the entry price, nothing made or lost'
    p.record_fill('XIF', 'B', 20, 15900, 15900)
    assert p.realized_pnl == 100 * 20 * 10


# ---------------------------------------------------------------- the limits

def test_positions_are_cut_to_the_share_one_may_take_and_then_to_what_all_may_take():
    risk = RiskManager(StrategyConfig())     # one position: 25% of capital in margin; all together: 75%
    margins = {'MTX': 150_000, 'TGF': 220_000, 'XIF': 100_000}
    capital = 2_000_000
    assert risk.fit({'MTX': 2, 'TGF': -1, 'XIF': 3}, margins, capital) == {'MTX': 2, 'TGF': -1, 'XIF': 3}, 'within both limits: untouched'
    assert risk.fit({'MTX': 9, 'TGF': -1, 'XIF': 0}, margins, capital) == {'MTX': 3, 'TGF': -1, 'XIF': 0}, 'three contracts are 450,000 of the 500,000 one position may take'
    assert risk.fit({'MTX': -9, 'TGF': 0, 'XIF': 0}, margins, capital) == {'MTX': -3, 'TGF': 0, 'XIF': 0}
    cut = risk.fit({'MTX': 3, 'TGF': 2, 'XIF': 5, 'A': 0}, {**margins, 'A': 1.0}, 1_000_000)
    assert cut == {'MTX': 1, 'TGF': 1, 'XIF': 2, 'A': 0}
    assert risk.check(cut, {**margins, 'A': 1.0}, 1_000_000, 1_000_000).approved
    tight = RiskManager(StrategyConfig(max_margin_utilization=0.30))
    assert tight.fit({'MTX': 3, 'TGF': 2, 'XIF': 5}, margins, capital) == {'MTX': 1, 'TGF': 0, 'XIF': 2}, 'all scaled by 600,000 over 1,390,000 and rounded towards zero: 1.3, 0.9 and 2.2'
    assert risk.fit({'TGF': 4}, {'TGF': 900_000}, capital) == {'TGF': 0}, 'one contract already over the share: none'


def test_the_check_names_what_is_over():
    risk = RiskManager(StrategyConfig())
    report = risk.check({'MTX': 9, 'TGF': 5}, {'MTX': 150_000, 'TGF': 220_000}, 2_000_000, 2_000_000)
    assert not report.approved and report.margin_utilization == pytest.approx(1.225)
    assert any('Margin utilization' in v for v in report.violations) and any(v.startswith('MTX') for v in report.violations) and any(v.startswith('TGF') for v in report.violations)
    assert risk.check({}, {}, 2_000_000, 2_000_000).approved


# ---------------------------------------------------------------- the engine

def test_an_order_is_filled_at_the_next_open_never_on_the_day_that_decided_it(run):
    m, engine, records = run()
    fills = pd.DataFrame(engine.fills)
    orders = fills[fills['kind'] == 'order']
    assert len(orders) > 20 and set(orders.symbol) == {'MTX', 'TGF', 'XIF'} and set(fills['kind']) == {'order', 'carry'}
    assert records.iloc[0][['pos_MTX', 'pos_TGF', 'pos_XIF']].abs().sum() == 0, 'nothing is held on the first day: its orders wait for the second'
    assert fills.date.min() == records.index[1]
    for symbol in ['MTX', 'TGF', 'XIF']:
        table = m.series[symbol]
        assert (table['open'] != table['settlement']).mean() > 0.99 and ((table['pts_open'] - table['pts_settlement']).abs() > 2).mean() > 0.5, \
            'in these files a day does not open where it settles, or this test could not tell the two apart'
    for f in orders.itertuples():
        row = m.series[f.symbol].loc[f.date]
        tick = CONTRACT_SPECS[f.symbol].tick_size
        assert f.points == pytest.approx(row['pts_open'] + (tick if f.contracts > 0 else -tick)), 'the opening price, one tick worse'
        assert f.price == row['open']
        written = records['target_' + f.symbol].loc[:f.date].iloc[:-1].dropna()
        assert len(written) > 0 and written.index[-1] < f.date, 'and the target it trades towards was written on an earlier day'


def test_a_trade_costs_the_fee_per_contract_and_the_tax_on_its_value(run):
    m, engine, records = run()
    for f in engine.fills:
        spec = CONTRACT_SPECS[f['symbol']]
        n = abs(f['contracts'])
        assert f['multiplier'] == spec.multiplier_on(f['date'])
        assert f['fee'] == pytest.approx(20.0 * n + spec.tax_rate * f['multiplier'] * f['price'] * n), f['kind']
    assert records['fees'].iloc[-1] == pytest.approx(sum(f['fee'] for f in engine.fills))
    assert records['fees'].is_monotonic_increasing


def test_carrying_a_position_into_the_next_month_is_two_trades_and_is_charged_as_two(run):
    m, engine, records = run()
    fills = pd.DataFrame(engine.fills)
    carries = fills[fills['kind'] == 'carry']
    assert len(carries) >= 20 and set(carries.symbol) == {'MTX', 'TGF', 'XIF'}
    days = list(records.index)
    seen = 0
    for symbol in ['MTX', 'TGF', 'XIF']:
        table, spec = m.series[symbol], CONTRACT_SPECS[symbol]
        for day in records.index[1:]:
            mine = carries[(carries.symbol == symbol) & (carries.date == day)]
            yesterday = days[days.index(day) - 1]
            held = int(records.loc[yesterday, 'pos_' + symbol]) * int(round(spec.multiplier_on(yesterday) / spec.multiplier_on(day)))
            target = records.loc[yesterday, 'target_' + symbol]          # what today's open trades towards, if anything was written
            if not bool(table.loc[day, 'rolled']) or held == 0:
                assert len(mine) == 0, f'{symbol} {day.date()}: nothing to carry'
                continue
            stays = abs(held)
            if not np.isnan(target):
                target = int(round(target * spec.multiplier_on(yesterday) / spec.multiplier_on(day)))
                stays = min(abs(held), abs(target)) if target != 0 and (target > 0) == (held > 0) else 0
            if stays == 0:
                assert len(mine) == 0, f'{symbol} {day.date()}: what is sold today anyway is not carried first'
                continue
            seen += 1
            assert len(mine) == 2 and sorted(mine['contracts']) == [-stays, stays], f'{symbol} {day.date()}: out of the old month and into the new'
            before = table.loc[yesterday]
            out_leg = mine[mine['contracts'] == (-stays if held > 0 else stays)].iloc[0]
            in_leg = mine[mine['contracts'] == (stays if held > 0 else -stays)].iloc[0]
            tick = spec.tick_size
            assert out_leg['points'] == pytest.approx(before['pts_settlement'] - (tick if held > 0 else -tick)), "yesterday's settlement, a tick worse"
            assert in_leg['points'] == pytest.approx(before['pts_settlement'] + (tick if held > 0 else -tick))
            assert out_leg['price'] == before['settlement'] and in_leg['price'] == before['next_settlement'], 'tax on each month at its own price'
            lost = stays * out_leg['multiplier'] * abs(in_leg['points'] - out_leg['points'])
            assert lost == pytest.approx(stays * spec.multiplier_on(day) * 2 * tick), 'the move itself costs the two ticks, nothing more'
    assert seen >= 10
    assert set(records.index[records.index.isin(carries.date)]) == set(carries.date), 'every carry is on a day of the run'


def test_an_order_whose_contract_does_not_open_waits_for_the_next_day(small_config, invented_market):
    def go(**how):
        m = invented_market(**how)
        days = m.index_prices.index
        engine = BacktestEngine(small_config)
        records = engine.run(m, start_date=days[-700].strftime('%Y-%m-%d'), end_date=days[-1].strftime('%Y-%m-%d'), train_start=days[430].strftime('%Y-%m-%d'))
        return m, records, pd.DataFrame(engine.fills)
    m, records, fills = go()
    plain = fills[(fills['kind'] == 'order') & (fills['symbol'] == 'XIF')]
    quiet_day = plain['date'].iloc[5]                               # a day on which the sector future was traded
    yesterday = records.index[records.index.get_loc(quiet_day) - 1]
    target = records.loc[yesterday, 'target_XIF']
    assert not np.isnan(target)

    m2, records2, fills2 = go(no_open_on=[quiet_day])
    assert np.isnan(m2.series['XIF'].loc[quiet_day, 'open']) and m2.series['XIF'].loc[quiet_day, 'settlement'] > 0, 'no trade that day, but a settlement'
    orders = fills2[(fills2['kind'] == 'order') & (fills2['symbol'] == 'XIF')]
    assert quiet_day not in set(orders['date']), 'nothing can be traded at an opening price that does not exist'
    next_day = records2.index[records2.index.get_loc(quiet_day) + 1]
    assert records2.loc[quiet_day, 'pos_XIF'] == records2.loc[yesterday, 'pos_XIF'] == records.loc[yesterday, 'pos_XIF'], 'the position stays as it was for a day'
    assert next_day in set(orders['date']) and records2.loc[next_day, 'pos_XIF'] == target, 'and the order is filled at the next opening price there is'
    others = fills2[(fills2['date'] == quiet_day) & (fills2['symbol'] != 'XIF') & (fills2['kind'] == 'order')]
    same_day = fills[(fills['date'] == quiet_day) & (fills['symbol'] != 'XIF') & (fills['kind'] == 'order')]
    assert list(others['contracts']) == list(same_day['contracts']), 'the other contracts are traded on the day as before'


def test_the_equity_of_every_day_can_be_rebuilt_from_the_trades_and_the_prices(run):
    m, engine, records = run()
    assert records.index[0] < pd.Timestamp('2026-07-06') < records.index[-1], 'the run goes through the change of contract size'
    fills = pd.DataFrame(engine.fills)
    paid = 0.0      # what the trades so far cost at their fill prices, in NT$ (a sale counts negative)
    by_day = {d: g for d, g in fills.groupby('date')}
    worst = 0.0
    for day, record in records.iterrows():
        for f in by_day.get(day, pd.DataFrame()).itertuples():
            paid += f.contracts * f.multiplier * f.points
        held = sum(record[f'pos_{s}'] * CONTRACT_SPECS[s].multiplier_on(day) * m.series[s].loc[day, 'pts_settlement'] for s in ['MTX', 'TGF', 'XIF'])
        rebuilt = 2_000_000 + held - paid - record['fees']
        worst = max(worst, abs(rebuilt - record['equity']))
    assert worst < 1e-3, f'rebuilt equity is off by up to NT${worst:,.4f}'
    assert records['equity'].std() > 10_000


def test_positions_and_waiting_orders_are_carried_through_the_change_of_contract_size(tmp_path):
    # new targets every day and no stop, so that gold is held, and an order is waiting, over the weekend of the change
    config = StrategyConfig(xgb_n_estimators=12, walk_forward_initial_years=3, min_rebalance_days=1, max_rebalance_days=1, stop_loss_drawdown=10.0)
    index = around(market(days=2300, start='2018-06-01'), 15000)
    put_files(tmp_path, index, 'TX'); put_files(tmp_path, index, 'MTX')
    wave = pd.Series(9000 + 300 * np.sin(np.arange(len(index)) / 9.0), index=index.index)     # gold near 9,000: one contract stays affordable
    put_files(tmp_path, wave, 'TGF'); put_files(tmp_path, wave * 1.5, 'XIF')
    m = Market.from_folder(tmp_path, ['MTX', 'TGF', 'XIF'])
    days = index.index
    engine = BacktestEngine(config)
    records = engine.run(m, start_date=days[-700].strftime('%Y-%m-%d'), end_date=days[-1].strftime('%Y-%m-%d'), train_start=days[430].strftime('%Y-%m-%d'))
    before, after = records.loc[:'2026-07-03'].iloc[-1], records.loc['2026-07-06':].iloc[0]
    assert before.name == pd.Timestamp('2026-07-03') and after.name == pd.Timestamp('2026-07-06')
    assert before['pos_TGF'] != 0, 'gold is held into the weekend'
    traded = {f['symbol']: f for f in engine.fills if f['date'] == after.name and f['kind'] == 'order'}
    for s in ['TGF', 'XIF']:
        assert after[f'pos_{s}'] % 10 == 0, f'{s}: orders written in the old contracts are filled as ten times as many new ones'
        if s not in traded:
            assert after[f'pos_{s}'] == 10 * before[f'pos_{s}']
        else:
            assert traded[s]['multiplier'] == 10 and after[f'pos_{s}'] == 10 * before[f'pos_{s}'] + traded[s]['contracts']
    assert abs(after['pos_TGF']) >= 10
    step = abs(after['equity'] - before['equity'])
    assert step < 0.05 * before['equity'], 'and the account does not jump'


def test_after_the_stop_everything_is_sold_at_the_next_open(small_config, invented_market):
    prices = around(market(days=2300, start='2018-06-01'), 15000)
    fall = prices.copy()
    cut = prices.index[-120]
    fall[fall.index > cut] = float(prices.loc[cut]) * np.exp(-0.012 * np.arange(1, (fall.index > cut).sum() + 1))   # 1.2% down every day
    m = invented_market(fall)
    days = m.index_prices.index
    engine = BacktestEngine(small_config)
    records = engine.run(m, start_date=days[-400].strftime('%Y-%m-%d'), end_date=days[-1].strftime('%Y-%m-%d'), train_start=days[430].strftime('%Y-%m-%d'))
    peak, stops = 2_000_000.0, []
    held = records[['pos_MTX', 'pos_TGF', 'pos_XIF']].abs().sum(axis=1)
    feats = engine.feature_engineer.compute_features(m.index_prices)['realized_vol']
    for i, (day, r) in enumerate(records.iterrows()):
        peak = max(peak, r['equity'])
        limit = small_config.stop_loss_drawdown * max(1.0, min(2.0, feats.get(day, 0.15) / 0.15))
        if (r['equity'] - peak) / peak < -limit and held.iloc[i] > 0 and i + 1 < len(records):
            stops.append(i); peak = r['equity']
    assert stops, 'the invented fall does set the stop off'
    for i in stops:
        assert held.iloc[i] > 0 and held.iloc[i + 1] == 0, f'{records.index[i].date()}: stopped at the close, flat from the next open'


def test_with_every_contract_a_multiple_of_the_index_all_series_move_as_one(invented_market):
    m = invented_market()
    same = m.as_index_multiples({'MTX': 1.0, 'TGF': 0.1, 'XIF': 0.5})
    base = m.series['TX']['adj_settlement'].pct_change().dropna()
    for symbol, ratio in [('TGF', 0.1), ('XIF', 0.5)]:
        assert np.allclose(same.series[symbol]['adj_settlement'].pct_change().dropna(), base)
        assert np.allclose(same.series[symbol]['pts_settlement'], m.series['TX']['pts_settlement'] * ratio)
        assert not np.allclose(m.series[symbol]['adj_settlement'].pct_change().dropna(), base), 'while its own prices do not'


def test_a_contract_with_no_files_is_an_error_that_says_how_to_fetch_them(tmp_path):
    with pytest.raises(FileNotFoundError, match='python -m taifex_backtest.data.daily TGF'):
        Market.from_folder(tmp_path, ['TGF'], index_symbol='TGF')


def test_a_leg_whose_contract_is_not_in_the_market_is_left_out(small_config, tmp_path):
    from invented import put_files
    index = market(days=1500, start='2018-06-01')
    put_files(tmp_path, index, 'TX'); put_files(tmp_path, index, 'MTX')
    m = Market.from_folder(tmp_path, ['MTX'])
    days = index.index
    records = BacktestEngine(small_config).run(m, start_date=days[-300].strftime('%Y-%m-%d'), end_date=days[-1].strftime('%Y-%m-%d'), train_start=days[430].strftime('%Y-%m-%d'))
    assert 'pos_MTX' in records and 'pos_TGF' not in records and records['pos_MTX'].abs().max() > 0


# ---------------------------------------------------------------- the model's inputs from the files

def test_the_day_files_in_the_folder_feed_the_inputs_they_stand_for(small_config, invented_market):
    from taifex_backtest.data.features import rolling_z
    m = invented_market()
    assert sorted(m.extra) == ['put_call', 'usdtwd']
    days = m.index_prices.index
    features = BacktestEngine(small_config).prepare(m, train_start=days[430].strftime('%Y-%m-%d')).features
    index = m.series['TX']
    for day in [features.index[0], features.index[700], features.index[-1]]:
        assert features.loc[day, 'put_call_ratio'] == pytest.approx(rolling_z(m.extra['put_call']).loc[day])
        assert features.loc[day, 'term_structure_slope'] == pytest.approx(rolling_z(index['next_settlement'] - index['settlement']).loc[day])
        assert features.loc[day, 'fx_momentum'] == pytest.approx(np.clip(m.extra['usdtwd'].pct_change(21).loc[day], -0.1, 0.1))
        assert features.loc[day, 'gold_momentum'] == pytest.approx(np.clip(m.series['TGF']['adj_settlement'].pct_change(21).loc[day], -0.2, 0.2))
    assert (features['institutional_flow'] == 0).all(), 'nothing fetches that one'
    assert features.index[0] == days[430], 'the inputs are all there from the first training day, gaps in the files or not'
    assert index['next_settlement'].isna().sum() > 50, 'and the files of this market do have the gap'
    assert all(features[c].std() > 0 for c in features.columns if c != 'institutional_flow')


def test_without_the_day_files_those_inputs_are_zero_and_the_backtest_still_runs(small_config, invented_market):
    m = invented_market(day_files=False)
    assert m.extra == {}
    days = m.index_prices.index
    engine = BacktestEngine(small_config)
    prepared = engine.prepare(m, train_start=days[430].strftime('%Y-%m-%d'))
    assert (prepared.features[['put_call_ratio', 'fx_momentum', 'institutional_flow']] == 0).all().all()
    records = engine.run(m, start_date=days[-300].strftime('%Y-%m-%d'), end_date=days[-1].strftime('%Y-%m-%d'), prepared=prepared)
    assert records['num_positions'].max() > 0


def test_an_input_named_in_the_settings_is_held_at_zero_and_the_others_are_untouched(small_config, invented_market):
    from dataclasses import replace
    m = invented_market()
    train_start = m.index_prices.index[430].strftime('%Y-%m-%d')
    fed = BacktestEngine(small_config).prepare(m, train_start=train_start)
    out = ('put_call_ratio', 'term_structure_slope')
    held = BacktestEngine(replace(small_config, inputs_left_out=out)).prepare(m, train_start=train_start)
    assert (held.features[list(out)] == 0).all().all() and (fed.features[list(out)].abs().max() > 0).all()
    others = [c for c in fed.features.columns if c not in out]
    pd.testing.assert_frame_equal(fed.features[others], held.features[others])
    assert (fed.ml_probs.dropna() != held.ml_probs.dropna()).any(), 'the model does read them'


# ---------------------------------------------------------------- from signals to contract counts

def sized(signals, held, capital=2_000_000, margins=None):
    from taifex_backtest.strategy.optimizer import PositionOptimizer
    return PositionOptimizer(StrategyConfig()).optimize(signals, held, capital, 'QUIET', margins or {'MTX': 100_000.0, 'TGF': 50_000.0, 'XIF': 80_000.0})


def asks(symbol, contracts):
    from taifex_backtest.strategy.signals import Direction, Signal
    direction = Direction.LONG if contracts > 0 else Direction.SHORT if contracts < 0 else Direction.FLAT
    return Signal(symbol, 'x', direction, 0.5 if contracts else 0.0, contracts, 'a test')


def test_the_new_targets_have_the_whole_margin_budget_whatever_is_held_already():
    signals = [asks('MTX', 10), asks('TGF', -4)]                   # NT$1.2M of margin, within the 75% of NT$2M allowed
    assert sized(signals, {}) == {'MTX': 10, 'TGF': -4}
    assert sized(signals, {'MTX': 10, 'TGF': -4}) == {'MTX': 10, 'TGF': -4}, 'holding the targets already must not shrink them: they replace what is held'
    assert sized(signals, {'MTX': 14, 'XIF': 3}) == {'MTX': 10, 'TGF': -4, 'XIF': 0}, 'and what no signal asks for is sold'


def test_targets_that_need_more_margin_than_allowed_are_scaled_down_together():
    got = sized([asks('MTX', 20), asks('TGF', 4)], {})             # NT$2.2M asked, NT$1.5M allowed: 15/22 of each, rounded down
    assert got == {'MTX': 13, 'TGF': 2}
    assert 13 * 100_000 + 2 * 50_000 <= 0.75 * 2_000_000
    # NT$4.13M asked: each is scaled by 1.5/4.13 but keeps at least one contract (14, 1, 1); then, in the order
    # of the signals, one that no longer fits in what is left of the NT$1.5M is cut to one contract or dropped
    assert sized([asks('MTX', 40), asks('TGF', 1), asks('XIF', 1)], {}) == {'MTX': 14, 'TGF': 1, 'XIF': 0}
    assert sized([asks('TGF', 1), asks('XIF', 1), asks('MTX', 40)], {}) == {'TGF': 1, 'XIF': 1, 'MTX': 1}
    assert sized([asks('MTX', 0), asks('TGF', 0)], {'MTX': 2}) == {'MTX': 0}, 'with no signal at all, everything is sold'
    assert sized([asks('MTX', 3)], {}, capital=0) == {}


# ---------------------------------------------------------------- what a run made

def test_the_sharpe_ratio_and_the_largest_drawdown_counted_by_hand():
    from taifex_backtest.backtest.evaluate import compute_max_drawdown, compute_sharpe_ratio
    equity = pd.Series([100.0, 102.0, 101.0, 104.0, 103.0], index=pd.bdate_range('2024-01-01', periods=5))
    r = np.array([102 / 100, 101 / 102, 104 / 101, 103 / 104]) - 1
    daily_rate = 0.015 / 252
    assert compute_sharpe_ratio(equity, 0.015) == pytest.approx((r.mean() - daily_rate) / r.std(ddof=1) * np.sqrt(252))
    assert compute_sharpe_ratio(equity, 0.0) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert compute_sharpe_ratio(equity, 0.015) < compute_sharpe_ratio(equity, 0.0), 'a return has to clear the risk-free rate first'
    assert compute_sharpe_ratio(equity) == compute_sharpe_ratio(equity, StrategyConfig().risk_free_rate), 'the default rate is the one in the settings'
    assert compute_sharpe_ratio(pd.Series(100.0, index=equity.index)) == 0.0, 'a curve that never moved'
    assert compute_sharpe_ratio(equity.iloc[:2]) == 0.0, 'one return is not enough for a ratio'
    assert compute_max_drawdown(pd.Series([100.0, 120.0, 90.0, 110.0, 80.0])) == pytest.approx(80 / 120 - 1), 'from the high of 120 down to 80'
    assert compute_max_drawdown(pd.Series([100.0, 110.0, 120.0])) == 0.0


# ---------------------------------------------------------------- the rules

def test_the_state_of_the_market_is_read_in_this_order():
    from taifex_backtest.strategy.regime import TAIEXRegimeClassifier
    read = TAIEXRegimeClassifier(StrategyConfig()).get_regime
    line = dict(vol_threshold=0.25)
    assert read(0.90, True, 0.35, -0.06, **line) == 'CRASH', 'down more than 5% in 21 days with volatility above 30%, whatever the model says'
    assert read(0.90, True, 0.35, -0.05, **line) == 'TRENDING', 'exactly 5% down is not more than 5%'
    assert read(0.90, True, 0.30, -0.06, **line) == 'TRENDING', 'exactly 30% is not above 30%'
    assert read(0.60, True, 0.10, 0.00, **line) == 'TRENDING', 'above the 200-day average and a probability above 0.55'
    assert read(0.55, True, 0.10, 0.00, **line) == 'QUIET', 'exactly 0.55 is not above it'
    assert read(0.60, False, 0.10, 0.00, **line) == 'QUIET', 'below the average there is no TRENDING'
    assert read(0.50, True, 0.26, 0.00, **line) == 'VOLATILE', "volatility above the day's line"
    assert read(0.50, True, 0.25, 0.00, **line) == 'QUIET'
    assert read(0.44, False, 0.10, 0.00, **line) == 'VOLATILE', 'below the average with a probability under 0.45'
    assert read(0.44, True, 0.10, 0.00, **line) == 'QUIET' and read(0.45, False, 0.10, 0.00, **line) == 'QUIET'


def test_each_state_asks_for_these_positions():
    """The rules as the contest left them, counted by hand. NT$2M and a margin of NT$10,000 allow the index leg 20
    contracts at most; the conviction here scales every count by 0.9125 (rounded down, never below one)."""
    from taifex_backtest.strategy.signals import Direction, SignalGenerator
    def asked(regime, ml_prob=0.5, momentum=0.05, flow=0.0, regime_days=10):
        signals = SignalGenerator(StrategyConfig()).generate(
            regime=regime, ml_prob=ml_prob, taiex_price=20000.0, momentum_21d=momentum, realized_vol=0.2, institutional_flow=flow,
            put_call_ratio=0.0, capital=2_000_000.0, margins={'MTX': 10_000.0, 'TGF': 50_000.0, 'XIF': 50_000.0}, regime_days=regime_days)
        assert [s.symbol for s in signals] == ['MTX', 'TGF', 'XIF']
        return {s.symbol: s.target_contracts for s in signals}, {s.symbol: s.direction for s in signals}
    counts, sides = asked('TRENDING')
    assert counts == {'MTX': 4, 'TGF': 1, 'XIF': 1}, 'with the trend: long'
    counts, sides = asked('TRENDING', momentum=-0.05)
    assert counts == {'MTX': -4, 'TGF': 1, 'XIF': -1}, 'against a falling trend: short the index and the sector, gold still long'
    counts, sides = asked('CRASH')
    assert counts == {'MTX': -5, 'TGF': 2, 'XIF': -1}, 'short the index and the sector, more gold'
    counts, sides = asked('VOLATILE')
    assert counts == {'MTX': -3, 'TGF': 1, 'XIF': 0} and sides['XIF'] == Direction.FLAT, 'institutions not net buyers: short the index; nothing in the sector'
    counts, sides = asked('VOLATILE', flow=0.6)
    assert counts['MTX'] == 3, 'institutions net buyers: long the index'
    counts, sides = asked('QUIET')
    assert counts == {'MTX': 0, 'TGF': 1, 'XIF': 1} and sides['MTX'] == Direction.FLAT, 'no index position unless the probability is above 0.55'
    counts, sides = asked('QUIET', ml_prob=0.6)
    assert counts == {'MTX': 2, 'TGF': 1, 'XIF': 1}
    low, _ = asked('CRASH', ml_prob=0.5, momentum=0.0, regime_days=1)       # conviction 0.02: every count times 0.76
    high, _ = asked('CRASH', ml_prob=1.0, momentum=0.2, flow=2.0)           # conviction 1: every count times 1.25
    assert low == {'MTX': -4, 'TGF': 2, 'XIF': -1} and high == {'MTX': -7, 'TGF': 3, 'XIF': -1}


def test_each_contract_changes_month_by_its_own_rule(invented_market):
    from invented import third_wednesday, third_weekday_from_the_end
    from taifex_backtest.data import daily
    assert CONTRACT_SPECS['TGF'].held_until is daily.the_20th
    assert all(CONTRACT_SPECS[s].held_until is daily.third_wednesday for s in ['TX', 'MTX', 'XIF'])
    m = invented_market()
    for symbol in ['TX', 'MTX', 'XIF']:
        first_days = m.series[symbol].index[m.series[symbol]['rolled']]
        assert len(first_days) > 100 and all(d == third_wednesday(d.year, d.month) for d in first_days), f'{symbol}: the new month from the old one\'s last day'
    gold = m.series['TGF']
    first_days = gold.index[gold['rolled']]
    assert len(first_days) > 100 and all(20 <= d.day <= 22 for d in first_days), 'gold: the new month from the first trading day on or after the 20th'
    assert all(d < third_weekday_from_the_end(d.year, d.month) for d in first_days), 'which is before the day the invented gold month stops trading'
    held_on_last_day = [d for d, month in gold['month'].items() if d == third_weekday_from_the_end(int(month[:4]), int(month[4:]))]
    assert held_on_last_day == [], 'so no gold month is held on its last day, though the file prints a settlement for it'
