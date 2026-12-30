"""The study's own arithmetic, on an invented market: one training serving several periods and first days, the five
ways a variant is run, and the files it writes."""
import json
import pathlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from conftest import write_market
from invented import around, market
from taifex_backtest import study
from taifex_backtest.backtest.engine import BacktestEngine, Market
from taifex_backtest.backtest.evaluate import compute_max_drawdown, compute_sharpe_ratio
from taifex_backtest.config import StrategyConfig


def day(index, i):
    return index[i].strftime('%Y-%m-%d')


def test_one_training_over_the_whole_history_gives_each_period_the_figures_of_a_training_that_stops_at_its_end(small_config, invented_market):
    m = invented_market()
    days = m.index_prices.index
    train_start = day(days, 430)
    engine = BacktestEngine(small_config)
    prepared = engine.prepare(m, train_start=train_start)
    for first, last in [(day(days, -700), day(days, -400)), (day(days, -300), day(days, -1)), (day(days, -1200), day(days, -900))]:
        alone = BacktestEngine(small_config).run(m, start_date=first, end_date=last, train_start=train_start)
        shared = engine.run(m, start_date=first, end_date=last, train_start=train_start, prepared=prepared)
        assert len(alone) > 250 and alone['num_positions'].max() > 0
        pd.testing.assert_frame_equal(alone, shared)


FIRST_DAYS = 3
SEEDS = [((42, 123, 7), 99), ((5, 6, 7), 8)]


@pytest.fixture(scope='module')
def written(tmp_path_factory):
    """The study run small: two training starts, two sets of seeds, three periods, three first days, all five ways."""
    index = around(market(days=2300, start='2018-06-01'), 15000)
    folder = write_market(tmp_path_factory.mktemp('market'), index)
    m = Market.from_folder(folder, ['MTX', 'TGF', 'XIF'])
    days = m.index_prices.index
    periods = [
        (day(days, 760), day(days, 1100), 'before', 'before the model predicts anything, and a year or more into the data'),
        (day(days, -700), day(days, -400), 'first', 'an earlier stretch'),
        (day(days, -300), None, 'second', 'up to the last day'),
    ]
    starts = [day(days, 451), day(days, 430)]      # the later one first
    config = StrategyConfig(xgb_n_estimators=12, walk_forward_initial_years=3)
    out = tmp_path_factory.mktemp('results')
    summary = study.run(m, out, periods=periods, train_starts=starts, seed_sets=SEEDS, config=config, how_many_first_days=FIRST_DAYS)
    return m, out, summary, periods, starts, config, folder


def three(values):
    return {'min': values.min(), 'median': values.median(), 'max': values.max()}


def test_every_variant_is_run_every_way_over_every_period_from_every_first_day_and_written_down(written):
    m, out, summary, periods, starts, config, folder = written
    days = m.index_prices.index
    variants = pd.read_csv(out / 'variants.csv')
    assert len(variants) == 3 * 4 * FIRST_DAYS * 5, 'three periods, four variants, three first days, five ways'
    assert set(variants['run']) == set(study.RUNS) == set(summary['runs']) and set(variants['period']) == {'before', 'first', 'second'}
    assert (variants.groupby(['run', 'period']).size() == 4 * FIRST_DAYS).all()
    assert (variants.groupby(['run', 'period', 'train_start', 'seeds']).size() == FIRST_DAYS).all()
    assert set(variants['train_start']) == set(starts) and set(variants['seeds']) == {'42 123 7', '5 6 7'} and set(variants['start']) == {0, 1, 2}
    assert summary['variants'] == {'train_starts': starts, 'seed_sets': 2, 'count': 4, 'first_days': FIRST_DAYS}
    assert json.loads((out / 'summary.json').read_text()) == json.loads(json.dumps(summary))
    for first, last, label, _ in periods:
        begin_at = days[days >= first][:FIRST_DAYS]
        for name in study.RUNS:
            mine = variants[(variants['period'] == label) & (variants['run'] == name)]
            for number, begins in enumerate(begin_at):
                assert set(mine[mine['start'] == number]['first_day']) == {begins.strftime('%Y-%m-%d')}, 'the period\'s own first trading day and the ones after it'
            got = summary['periods'][label]['runs'][name]
            for column in ['sharpe', 'return', 'max_drawdown']:
                assert got[column] == pytest.approx(three(mine[column]), abs=1e-9), 'the lowest, the middle and the highest of all the runs, as the rows have them'
            assert got['runs'] == 4 * FIRST_DAYS
            figures = mine.drop(columns=['run', 'period', 'train_start', 'seeds', 'tree_seed', 'start', 'first_day'])
            assert got['different_runs'] == len(figures.drop_duplicates()) == study.different_runs(mine), 'rows equal in every figure are one run'
            assert got['runs_with_a_gain'] == (mine['return'] > 0).sum()
            assert got['runs_ahead_of_the_index_future'] == (mine['return'] > mine['index_future']).sum()
            contest = mine[(mine['train_start'] == starts[0]) & (mine['seeds'] == '42 123 7')]
            assert len(contest) == FIRST_DAYS
            for column in ['sharpe', 'return', 'max_drawdown']:
                assert got['contest_settings'][column] == pytest.approx(three(contest[column]), abs=1e-9), "the contest's own settings, over the first days"
            assert got['contest_settings']['runs'] == FIRST_DAYS and got['contest_settings']['runs_with_a_gain'] == (contest['return'] > 0).sum()
            assert got['contest_settings']['runs_ahead_of_the_index_future'] == (contest['return'] > contest['index_future']).sum()
            own_day = mine[mine['start'] == 0]
            seeds_alone, starts_alone = own_day[own_day['train_start'] == starts[0]]['sharpe'], own_day[own_day['seeds'] == '42 123 7']['sharpe']
            assert len(seeds_alone) == 2 and len(starts_alone) == 2
            assert got['sharpe_over_the_seeds_alone'] == pytest.approx(three(seeds_alone), abs=1e-9)
            assert got['sharpe_over_the_starts_alone'] == pytest.approx(three(starts_alone), abs=1e-9)
            assert got['sharpe_over_the_first_days_alone'] == pytest.approx(three(contest['sharpe']), abs=1e-9)
            assert [d['first_day'] for d in got['by_first_day']] == [d.strftime('%Y-%m-%d') for d in begin_at]
            for number, by_day in enumerate(got['by_first_day']):
                that_day = mine[mine['start'] == number]
                assert by_day['sharpe'] == pytest.approx(three(that_day['sharpe']), abs=1e-9) and by_day['runs'] == 4
                assert by_day['runs_with_a_gain'] == (that_day['return'] > 0).sum()
                assert by_day['runs_ahead_of_the_index_future'] == (that_day['return'] > that_day['index_future']).sum()
    study_rows = variants[variants['run'] == 'study']
    assert study_rows['sharpe'].nunique() > 6, 'the runs do differ'
    # before the model predicts anything the four variants make one and the same run from each first day: twelve rows, three runs
    assert summary['periods']['before']['runs']['study']['different_runs'] == FIRST_DAYS < 4 * FIRST_DAYS
    assert max(summary['periods'][label]['runs']['study']['different_runs'] for label in ('first', 'second')) > FIRST_DAYS, 'and later they are not all one'
    assert study_rows[study_rows['period'] != 'before'].groupby(['period', 'train_start', 'seeds'])['return'].nunique().min() >= 2, \
        'and so do the runs of one variant that begin on different days'
    assert summary['periods']['second']['last_day'] == days[-1].strftime('%Y-%m-%d') == summary['data']['last_day']
    assert summary['data']['contracts'] == ['MTX', 'TGF', 'TX', 'XIF'] and summary['data']['day_files'] == ['put_call', 'usdtwd']


def test_the_days_a_period_is_run_from():
    days = pd.bdate_range('2024-01-01', '2024-03-29')
    assert [d.strftime('%m-%d') for d in study.first_days(days, '2024-01-06', '2024-12-31', 4)] == ['01-08', '01-09', '01-10', '01-11'], \
        'from the first trading day on or after the day named'
    assert len(study.first_days(days, '2024-03-27', '2024-03-28', 10)) == 2, 'no more than the period has'
    assert study.first_days(days, '2025-01-01', '2025-12-31', 10) == []
    assert study.FIRST_DAYS == 10


def test_the_periods_and_the_variants_are_the_ones_the_readme_names():
    labels = {label: (first, last) for first, last, label, _ in study.PERIODS}
    assert labels == {
        '2018-19': ('2018-01-01', '2019-12-31'), '2020': ('2020-01-01', '2020-12-31'), '2021': ('2021-01-01', '2021-12-31'),
        '2022': ('2022-01-01', '2022-12-31'), '2023': ('2023-01-01', '2023-12-31'), '2024-25': ('2024-01-01', '2025-12-31'),
        '2026 to 25 Jun': ('2026-01-01', '2026-06-25'), 'since 26 Jun 2026': ('2026-06-26', None), '2020 to the end': ('2020-01-01', None),
    }
    chosen_on = [label for _, _, label, what in study.PERIODS if 'settings were chosen on' in what and 'not chosen' not in what]
    assert chosen_on == ['2020', '2022', '2024-25']
    assert study.TRAIN_STARTS[0] == '2015-01-01' == max(study.TRAIN_STARTS) and len(study.TRAIN_STARTS) == 6
    assert study.SEED_SETS[0] == ((42, 123, 7), 99) and len(study.SEED_SETS) == 10 and len({seeds for seeds, _ in study.SEED_SETS}) == 10


def test_the_first_variant_is_the_strategy_as_set_and_its_figures_are_those_of_a_plain_run(written):
    m, out, summary, periods, starts, config, folder = written
    first, last, label, _ = periods[1]
    engine = BacktestEngine(config)
    records = engine.run(m, start_date=first, end_date=last, train_start=starts[0])
    got = summary['periods'][label]['runs']['study']['first_variant']
    orders = [f for f in engine.fills if f['kind'] == 'order']
    assert got['days'] == len(records) and got['trades'] == len(orders) > 0
    assert got['carries'] == (len(engine.fills) - len(orders)) / 2 > 0, 'a carry is two trades, counted once'
    assert got['sharpe'] == compute_sharpe_ratio(records['equity'], config.risk_free_rate)
    assert got['return'] == round(records['equity'].iloc[-1] / 2_000_000 - 1, 6)
    assert got['max_drawdown'] == round(compute_max_drawdown(records['equity']), 6)
    index = m.index_prices[(m.index_prices.index >= first) & (m.index_prices.index <= last)]
    assert got['index_future'] == round(index.iloc[-1] / index.iloc[0] - 1, 6)
    assert got['index_future_sharpe'] == compute_sharpe_ratio(index, config.risk_free_rate)
    assert got['fees'] == round(records['fees'].iloc[-1], 2)
    assert got['contract_value_to_equity'] == round((records['notional'] / records['equity']).mean(), 4)

    # the same variant begun a day later is a plain run begun a day later, set against the index future from that day
    variants = pd.read_csv(out / 'variants.csv')
    later = variants[(variants['run'] == 'study') & (variants['period'] == label) & (variants['train_start'] == starts[0])
                     & (variants['seeds'] == '42 123 7') & (variants['start'] == 1)].iloc[0]
    second_day = m.index_prices.index[m.index_prices.index >= first][1]
    records = BacktestEngine(config).run(m, start_date=second_day.strftime('%Y-%m-%d'), end_date=last, train_start=starts[0])
    assert later['first_day'] == second_day.strftime('%Y-%m-%d') and later['days'] == len(records) == got['days'] - 1
    assert later['return'] == round(records['equity'].iloc[-1] / 2_000_000 - 1, 6)
    assert later['index_future'] == round(index.iloc[-1] / index.iloc[1] - 1, 6)


def test_the_trees_seed_changes_none_of_the_models_answers_and_the_other_seeds_change_them(small_config, invented_market):
    """A set of seeds has a fourth number, for the model's decision tree. The README says it is not one of the things
    varied: with it changed the model gives every day the probability it gave before. The three seeds of the boosted
    model do change what it says."""
    from dataclasses import replace
    m = invented_market()
    start = day(m.index_prices.index, 451)
    probabilities = lambda **how: BacktestEngine(replace(small_config, **how)).prepare(m, train_start=start).ml_probs
    as_set = probabilities()
    assert as_set.notna().sum() > 500
    pd.testing.assert_series_equal(as_set, probabilities(tree_seed=small_config.tree_seed + 12345), check_exact=True)
    other = probabilities(xgb_seeds=(5, 6, 7))
    assert (other.dropna() != as_set.dropna()).mean() > 0.9, 'other seeds, other answers on nearly every day'


def test_every_variants_predictions_begin_on_the_same_day(written):
    m, out, summary, periods, starts, config, folder = written
    first_prediction = pd.Timestamp(summary['first_prediction'])
    own = BacktestEngine(config).prepare(m, train_start=starts[0])
    earlier = BacktestEngine(config).prepare(m, train_start=starts[1])
    assert own.classifier.window_dates[0] == first_prediction, "the first variant's own first window"
    assert earlier.classifier.window_dates[0] < first_prediction, 'left alone, training from an earlier day predicts earlier'
    assert pd.Timestamp(periods[0][1]) < first_prediction
    variants = pd.read_csv(out / 'variants.csv')
    before = variants[variants['period'] == 'before']
    with_model = before[before['run'] != 'index_multiples']
    assert with_model['trades'].min() > 0, 'the rules trade without a model'
    for column in ['sharpe', 'return', 'max_drawdown', 'trades', 'fees']:
        assert (with_model.groupby('start')[column].nunique() == 1).all(), \
            f'before the first prediction no variant and no way of training can differ from another begun the same day, but {column} does'
    assert before[before['run'] == 'index_multiples']['return'].iloc[0] != with_model['return'].iloc[0]
    skill = pd.read_csv(out / 'model.csv')
    assert (pd.to_datetime(skill['first_day']) == first_prediction).all()
    assert len(skill) == 16 and (pd.to_datetime(skill['predicts_from']) == first_prediction).all(), \
        'the first day with a probability, in every variant and every way of training'


def test_the_latest_start_has_to_come_first(written, tmp_path):
    m, out, summary, periods, starts, config, folder = written
    with pytest.raises(ValueError, match='latest start first'):
        study.run(m, None, periods=periods[1:2], train_starts=starts[::-1], seed_sets=SEEDS[:1], config=config, runs=('study',), how_many_first_days=1)


def test_each_way_is_the_study_with_one_thing_changed(written):
    m, out, summary, periods, starts, config, folder = written
    first, last, label, _ = periods[1]
    variants = pd.read_csv(out / 'variants.csv')
    def row(name):
        mine = variants[(variants['run'] == name) & (variants['period'] == label) & (variants['train_start'] == starts[0])
                        & (variants['seeds'] == '42 123 7') & (variants['start'] == 0)]
        assert len(mine) == 1
        return mine.iloc[0]

    for name, changed in [('no_gap', dict(label_gap_days=0)), ('inputs_at_zero', dict(inputs_left_out=('put_call_ratio', 'term_structure_slope')))]:
        cfg = replace(config, **changed)
        engine = BacktestEngine(cfg)
        records = engine.run(m, start_date=first, end_date=last, train_start=starts[0])
        assert row(name)['return'] == round(records['equity'].iloc[-1] / 2_000_000 - 1, 6), name

    engine = BacktestEngine(config)
    prepared = engine.prepare(m, train_start=starts[0])
    flat = study.index_multiples(m, first)
    records = engine.run(flat, start_date=first, end_date=last, train_start=starts[0], prepared=prepared)
    assert row('index_multiples')['return'] == round(records['equity'].iloc[-1] / 2_000_000 - 1, 6)
    # a run begun on a later day has its levels set on that day, not on the period's first
    later = variants[(variants['run'] == 'index_multiples') & (variants['period'] == label) & (variants['train_start'] == starts[0])
                     & (variants['seeds'] == '42 123 7') & (variants['start'] == 2)].iloc[0]
    assert later['first_day'] > first
    by_hand = {}
    for levels_of in (later['first_day'], first):
        records = engine.run(study.index_multiples(m, levels_of), start_date=later['first_day'], end_date=last, train_start=starts[0], prepared=prepared)
        by_hand[levels_of] = round(records['equity'].iloc[-1] / 2_000_000 - 1, 6)
    assert later['return'] == by_hand[later['first_day']], 'the levels of the day the run begins'
    assert by_hand[first] != by_hand[later['first_day']], "and the levels of another day give another run, so the line above can tell them apart"
    side_by_side = variants[variants['period'] != 'before'].pivot_table(index=['period', 'train_start', 'seeds', 'start'], columns='run', values='return')
    for name in ['no_gap', 'inputs_at_zero', 'index_multiples']:
        differ = int((side_by_side[name] != side_by_side['study']).sum())
        assert differ >= 6, f'{name} gives the same return as the study in {len(side_by_side) - differ} of {len(side_by_side)} runs: is it the study over again?'
    start = m.index_prices.index[m.index_prices.index >= first][0]
    for symbol in ['TGF', 'XIF']:
        assert flat.series[symbol].loc[start, 'settlement'] == pytest.approx(m.series[symbol].loc[start, 'settlement']), 'the same level on the first day'
        moves = flat.series[symbol]['settlement'].pct_change().dropna()
        assert np.allclose(moves, flat.series['TX']['settlement'].pct_change().dropna()), "and from then on the index future's moves"
        ratio = m.series[symbol].loc[start, 'settlement'] / m.series['TX'].loc[start, 'settlement']
        for column in ['open', 'high', 'low', 'close', 'settlement', 'next_settlement', 'adj_settlement', 'adj_open', 'pts_settlement', 'pts_open']:
            both = pd.concat([flat.series[symbol][column], m.series['TX'][column] * ratio], axis=1).dropna()
            assert len(both) > 1000 and np.allclose(both.iloc[:, 0], both.iloc[:, 1]), f'{column}: the index future\'s, times the multiple'
        assert (flat.series[symbol]['month'] == m.series['TX']['month']).all(), 'and it changes month when the index future does'
    assert study.index_multiples(m, '2100-01-01') is None


def test_priced_as_index_multiples_the_mini_contract_leaves_its_own_prices_too(tmp_path):
    """The invented mini index future has the large one's prices, so a mini contract left on its own prices would
    not show in the test above. Here it is given a path of its own."""
    from conftest import INDEX_STEP
    from invented import month_levels, opening, put_files
    index = around(market(days=700, start='2019-01-01'), 15000)
    folder = write_market(tmp_path / 'files', index)
    own = around(market(days=700, seed=9, start='2019-01-01'), 15400)
    put_files(folder, own, 'MTX', levels=month_levels(own, INDEX_STEP), listed=2, opens=opening(own))
    m = Market.from_folder(folder, ['MTX', 'TGF', 'XIF'])
    first = day(m.index_prices.index, 300)
    start = pd.Timestamp(first)
    moves = lambda table: table['settlement'][table.index >= start].pct_change().dropna()
    assert not np.allclose(moves(m.series['MTX']), moves(m.series['TX'])), 'here the mini contract has moves of its own'
    flat = study.index_multiples(m, first)
    for symbol in ['MTX', 'TGF', 'XIF']:
        assert flat.series[symbol].loc[start, 'settlement'] == pytest.approx(m.series[symbol].loc[start, 'settlement']), 'its own level on the first day'
        assert np.allclose(moves(flat.series[symbol]), moves(flat.series['TX'])), "and from then on the index future's moves"
    assert flat.series['MTX'].loc[start, 'settlement'] != pytest.approx(flat.series['TX'].loc[start, 'settlement']), 'a level of its own, not the index future over again'


def plain(value):
    """Two places as a table gives them: a zero carries no sign."""
    text = f'{value:.2f}'
    return '0.00' if text == '-0.00' else text


def signed(value):
    """A signed percentage as a table gives it: a zero carries no sign."""
    text = f'{value:+.1%}'
    return '0.0%' if text in ('-0.0%', '+0.0%') else text


def spread_of(s, f):
    return f"{f(s['min'])} / {f(s['median'])} / {f(s['max'])}"


def test_the_tables_say_what_the_summary_says(written):
    m, out, summary, periods, starts, config, folder = written
    text = (out / 'tables.md').read_text()
    assert text == study.tables(summary)
    blocks = text.split('\n\n')
    assert [b.splitlines()[0] for b in blocks] == ['<!-- contest settings -->', '<!-- all runs -->', '<!-- by first day: before -->', '<!-- one thing alone -->',
                                                   '<!-- one thing put back at a time -->', '<!-- model -->', '<!-- one label -->']
    assert f'of {FIRST_DAYS} first days |' in blocks[0].splitlines()[1] and f'highest of {4 * FIRST_DAYS} runs |' in blocks[1].splitlines()[1]
    assert blocks[1].splitlines()[1].endswith(f'| Ahead of the index future | Runs among the {4 * FIRST_DAYS} that differ from one another |')
    for label, p in summary['periods'].items():
        s = p['runs']['study']
        c, own = s['contest_settings'], s['first_variant']
        assert (f"| {label} | {own['days']} | {spread_of(c['sharpe'], plain)} | {spread_of(c['return'], signed)} | {signed(c['max_drawdown']['min'])} | "
                f"{c['runs_with_a_gain']} of {FIRST_DAYS} | {signed(own['index_future'])} | {plain(own['index_future_sharpe'])} |") in blocks[0]
        assert (f"| {label} | {spread_of(s['sharpe'], plain)} | {spread_of(s['return'], signed)} | "
                f"{s['runs_with_a_gain']} of {4 * FIRST_DAYS} | {s['runs_ahead_of_the_index_future']} of {4 * FIRST_DAYS} | {s['different_runs']} |") in blocks[1]
        cells = [spread_of(r['sharpe'], plain) for r in (p['runs'][n] for n in ('study',) + study.PUT_BACK)]
        assert f'| {label} | ' + ' | '.join(cells) + ' |' in blocks[4]
    s = summary['periods']['before']['runs']['study']
    assert blocks[2].splitlines()[1] == '| before: the run begins on | Sharpe: lowest / middle / highest of 4 variants | With a gain | Ahead of the index future |'
    assert blocks[2].splitlines()[3:] == [f"| {d['first_day']} | {spread_of(d['sharpe'], plain)} | {d['runs_with_a_gain']} of 4 | {d['runs_ahead_of_the_index_future']} of 4 |"
                                          for d in s['by_first_day']]
    both = lambda x: f"{plain(x['min'])} / {plain(x['max'])}"
    assert summary['curves']['period'] == 'before'
    assert blocks[3].splitlines()[1] == '| before: what is varied, the other two as the contest had them | Runs | Sharpe: lowest / highest |'
    assert blocks[3].splitlines()[3:] == [
        f"| The seeds of the model | 2 | {both(s['sharpe_over_the_seeds_alone'])} |",
        f"| The month the training data starts in | 2 | {both(s['sharpe_over_the_starts_alone'])} |",
        f"| The day the run begins | {FIRST_DAYS} | {both(s['sharpe_over_the_first_days_alone'])} |",
    ]
    assert blocks[4].splitlines()[1] == '| Period | The study | Every contract a multiple of the index | No gap before prediction | Two inputs at zero |'
    assert 'Unchanged counts as up' not in blocks[5], 'the model table is about the study and the three things put back'
    for name, model in summary['model'].items():
        if name == 'ties_count_as_up':
            continue
        a, u = model['accuracy'], model['auc']
        assert (f"| {study.RUN_TITLES[name]} | {model['first_variant']['days']} | {a['min']:.1%} / {a['median']:.1%} / {a['max']:.1%} | "
                f"{model['commoner_answer']['median']:.1%} | {plain(u['min'])} / {plain(u['median'])} / {plain(u['max'])} |") in blocks[5]


def test_the_table_of_first_days_is_for_the_two_periods_named_when_they_are_there(written):
    import copy
    m, out, summary, periods, starts, config, folder = written
    renamed = copy.deepcopy(summary)
    renamed['periods'] = {'2020': renamed['periods']['first'], 'other': renamed['periods']['before'], '2020 to the end': renamed['periods']['second']}
    renamed['ties'] = {}
    renamed['curves']['period'] = '2020 to the end'
    heads = [b.splitlines()[0] for b in study.tables(renamed).split('\n\n')]
    assert heads[2:4] == ['<!-- by first day: 2020 -->', '<!-- by first day: 2020 to the end -->'] and '<!-- one thing alone -->' in heads
    assert '| 2020 to the end: what is varied, the other two as the contest had them |' in study.tables(renamed)


def test_the_table_of_one_label_puts_each_figure_in_its_own_column():
    """Hand-made, with the two ways far apart, so that a column in the wrong place shows."""
    spread = lambda low, mid, high: {'min': low, 'median': mid, 'max': high}
    run_of = lambda low, mid, high: {'sharpe': spread(low, mid, high), 'return': spread(0.01, 0.02, 0.03), 'max_drawdown': spread(-0.3, -0.2, -0.1),
                                     'first_variant': {'days': 100, 'sharpe': mid, 'return': 0.02, 'max_drawdown': -0.2, 'index_future': 0.5, 'index_future_sharpe': 1.0},
                                     'contest_settings': {'sharpe': spread(low, mid, high), 'return': spread(0.01, 0.02, 0.03), 'max_drawdown': spread(-0.3, -0.2, -0.1),
                                                          'runs_with_a_gain': 1, 'runs_ahead_of_the_index_future': 0, 'runs': 1},
                                     'sharpe_over_the_seeds_alone': spread(low, mid, high), 'sharpe_over_the_starts_alone': spread(low, mid, high),
                                     'sharpe_over_the_first_days_alone': spread(low, mid, high),
                                     'by_first_day': [{'first_day': '2020-01-02', 'sharpe': spread(low, mid, high), 'runs_with_a_gain': 1, 'runs_ahead_of_the_index_future': 0, 'runs': 1}],
                                     'runs_with_a_gain': 1, 'runs_ahead_of_the_index_future': 0, 'runs': 7}
    summary = {
        'variants': {'train_starts': ['2015-01-01'], 'seed_sets': 1, 'count': 1, 'first_days': 1},
        'runs': {'study': '', 'ties_count_as_up': ''}, 'model': {},
        'periods': {'early': {'runs': {'study': run_of(0.12, 0.23, 0.34), 'ties_count_as_up': run_of(0.12, 0.23, 0.34)}},
                    'late': {'runs': {'study': run_of(0.11, 0.22, 0.33), 'ties_count_as_up': run_of(0.44, 0.55, 0.66)}}},
        'ties': {'periods': {'early': {'runs_with_another_return': 0, 'runs': 7, 'largest_change': {'return': 0.014, 'return_turned': 0.014}},
                             'late': {'runs_with_another_return': 5, 'runs': 7, 'largest_change': {'return': -0.389, 'return_turned': 0.914}}}},
    }
    last = study.tables(summary).strip().split('\n\n')[-1].splitlines()
    assert last[0] == '<!-- one label -->'
    assert last[1] == '| Period | Sharpe as labelled: lowest / middle / highest | With the label turned | Runs that come out differently | The one that moves most: return |'
    assert last[3] == '| early | 0.12 / 0.23 / 0.34 | 0.12 / 0.23 / 0.34 | 0 of 7 | none moves |', 'where no run comes out differently none is shown as the one that moves most'
    assert last[4] == '| late | 0.11 / 0.22 / 0.33 | 0.44 / 0.55 / 0.66 | 5 of 7 | -38.9% to +91.4% |'


def test_a_figure_in_a_table_is_its_row_rounded_once():
    """The lowest, middle and highest of a column were kept to four places and then printed to a tenth of a per
    cent: +34.5513% became 0.3455 and then +34.5%."""
    from taifex_backtest.report import pct
    rows = pd.Series([0.345513, -0.189501, 0.032511, 0.032514])
    got = study.spread(rows)
    assert got == {'min': -0.189501, 'median': 0.0325125, 'max': 0.345513}, 'as the rows have them, the middle of an even number of rows too'
    assert [pct(got['max']), pct(got['min']), pct(got['median'])] == ['+34.6%', '-19.0%', '+3.3%']


def test_sharpe_ratios_are_rounded_only_for_display(monkeypatch):
    from taifex_backtest.report import two

    # These are on opposite sides of rounding boundaries. Even an eight-place intermediate can cross one.
    values = {'equity': 1.2349999999, 'index': -1.005001}
    monkeypatch.setattr(study, 'compute_sharpe_ratio', lambda series, rate: values[series.name])
    records = pd.DataFrame({'equity': [100, 110], 'index': [100, 95], 'fees': 0, 'notional': 100})
    row = study.measure(records, [], StrategyConfig())
    assert row['sharpe'] == values['equity'] and row['index_future_sharpe'] == values['index']
    assert two(row['index_future_sharpe']) == '-1.01'
    ratios = pd.Series([row['sharpe'], 1.235])
    summary = study.spread(ratios)
    assert summary == three(ratios)
    assert [two(summary[k]) for k in ('min', 'median', 'max')] == ['1.23', '1.23', '1.24']


def test_a_zero_in_a_table_carries_no_sign(written):
    """A Sharpe ratio of -0.0004 is 0.00 to two places; printed as "-0.00" it reads as a slip."""
    import copy
    from taifex_backtest import report
    assert report.two(-0.0004) == '0.00' == report.two(0.0004) == report.two(0.0) and report.two(-0.006) == '-0.01' and report.two(1.234) == '1.23'
    assert report.pct(-0.0004) == '0.0%' == report.pct(0.0004) == report.pct(0.0) and report.pct(-0.0006) == '-0.1%' and report.pct(0.0006) == '+0.1%'
    m, out, summary, periods, starts, config, folder = written
    nudged = copy.deepcopy(summary)
    label = next(iter(nudged['periods']))
    contest = nudged['periods'][label]['runs']['study']['contest_settings']
    contest['sharpe'] = {'min': -0.0004, 'median': -0.0004, 'max': 0.0004}
    contest['return'] = {'min': -0.0004, 'median': 0.0004, 'max': 0.0004}
    row = next(line for line in study.tables(nudged).split('\n\n')[0].splitlines() if line.startswith(f'| {label} |'))
    assert row.split('|')[3:5] == [' 0.00 / 0.00 / 0.00 ', ' 0.0% / 0.0% / 0.0% '], row


def test_the_tables_and_the_charts_can_be_made_again_from_what_was_written_without_a_run(written, tmp_path, capsys):
    """The wording of a table and the look of the chart are not part of the fingerprint, so there is a way to make
    both again: from the summary and from the day-by-day table of the longest period."""
    pytest.importorskip('matplotlib')
    m, out, summary, periods, starts, config, folder = written
    again = tmp_path / 'again'
    again.mkdir()
    for name in ['summary.json', 'curves.csv']:
        (again / name).write_text((out / name).read_text())
    capsys.readouterr()
    study.main(['--out', str(again), '--tables', '--folder', str(tmp_path / 'no such folder')])
    assert (again / 'tables.md').read_text() == (out / 'tables.md').read_text()
    assert capsys.readouterr().out == (out / 'tables.md').read_text() + '\n'
    assert sorted(p.name for p in again.iterdir()) == ['curves.csv', 'equity-dark.png', 'equity.png', 'summary.json', 'tables.md'], 'no price is read'
    for name in ['equity.png', 'equity-dark.png']:
        assert (again / name).read_bytes() == (out / name).read_bytes(), f'{name}: the same picture as the run drew'

    only_tables = tmp_path / 'only-tables'
    only_tables.mkdir()
    (only_tables / 'summary.json').write_text((out / 'summary.json').read_text())
    study.main(['--out', str(only_tables), '--tables'])
    assert sorted(p.name for p in only_tables.iterdir()) == ['summary.json', 'tables.md'], 'without the day-by-day table, the tables alone'


def test_the_plain_command_runs_the_whole_study_into_the_folder_named(tmp_path, monkeypatch, capsys):
    index = around(market(days=2300, start='2018-06-01'), 15000)
    folder = write_market(tmp_path / 'market', index)
    called = {}
    def stand_in(market_, out, **how):
        called.update(out=out, market=market_, **how)
        pathlib.Path(out).mkdir(parents=True)
        (pathlib.Path(out) / 'tables.md').write_text('the tables\n')
        return {}
    monkeypatch.setattr(study, 'run', stand_in)
    study.main(['--folder', str(folder), '--out', str(tmp_path / 'results'), '--until', '2026-12-29', '--workers', '3'])
    assert called['out'] == tmp_path / 'results' and called['until'] == '2026-12-29' and called['workers'] == 3 and called['folder'] == folder
    assert sorted(called['market'].series) == ['MTX', 'TGF', 'TX', 'XIF'], "the contracts of the strategy's legs, and the index future"
    assert capsys.readouterr().out == 'the tables\n\n'


def test_the_model_is_scored_only_where_a_label_and_a_prediction_both_exist(written):
    m, out, summary, periods, starts, config, folder = written
    skill = pd.read_csv(out / 'model.csv')
    assert len(skill) == 4 * 4 and set(skill['run']) == {'study', 'no_gap', 'inputs_at_zero', 'ties_count_as_up'}, 'a model is trained four ways; the fifth way reuses the first'
    for row in skill.itertuples():
        assert 0 <= row.accuracy <= 1 and 0 <= row.auc <= 1
        assert row.commoner_answer == pytest.approx(max(row.share_labelled_up, 1 - row.share_labelled_up), abs=1e-9) and row.commoner_answer >= 0.5
        for share in (row.accuracy, row.share_labelled_up, row.commoner_answer):
            assert share == pytest.approx(round(share * row.days) / row.days, abs=5.1e-7), 'a share of whole days, to six places'
        assert pd.Timestamp(row.last_day) <= m.index_prices.index[-43], 'the last 42 days have no label yet'
    assert skill['days'].nunique() == 1, 'every model is scored on the same days'
    assert set(summary['model']) == {'study', 'no_gap', 'inputs_at_zero', 'ties_count_as_up'}
    first = skill[(skill['train_start'] == starts[0]) & (skill['seeds'] == '42 123 7')].set_index('run')['auc']
    assert first[['study', 'no_gap', 'inputs_at_zero']].nunique() == 3, 'three trainings, three models'

    # the same score, counted by hand for the first variant
    from taifex_backtest.strategy.regime import forward_labels
    prepared = BacktestEngine(config).prepare(m, train_start=starts[0])
    labels = forward_labels(prepared.returns)
    both = pd.concat([prepared.ml_probs.rename('p'), labels.rename('y')], axis=1).dropna()
    both = both[both.index >= pd.Timestamp(summary['first_prediction'])]
    got = summary['model']['study']['first_variant']
    assert got['days'] == len(both)
    assert got['accuracy'] == round(((both['p'] > 0.5) == (both['y'] == 1)).mean(), 6)
    assert got['share_labelled_up'] == round(both['y'].mean(), 6)
    assert got['commoner_answer'] == round(max(both['y'].mean(), 1 - both['y'].mean()), 6)
    pairs = [(a, b) for a in both['p'][both['y'] == 1] for b in both['p'][both['y'] == 0]]
    assert got['auc'] == pytest.approx(np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs]), abs=1e-4), \
        'AUC: how often a day that was up got a higher probability than a day that was not'


def test_the_longest_period_is_kept_day_by_day_as_the_range_of_all_its_runs(written):
    m, out, summary, periods, starts, config, folder = written
    band = pd.read_csv(out / 'curves.csv', index_col='date', parse_dates=['date'])
    first, last, label, _ = periods[0]
    assert summary['curves']['period'] == label == 'before' and summary['curves']['runs'] == 4 * FIRST_DAYS
    assert list(band.columns) == ['lowest', 'lower_quarter', 'middle', 'upper_quarter', 'highest', 'contest', 'index_future']
    assert (band['lowest'] <= band['lower_quarter'] + 1e-9).all() and (band['lower_quarter'] <= band['middle'] + 1e-9).all()
    assert (band['middle'] <= band['upper_quarter'] + 1e-9).all() and (band['upper_quarter'] <= band['highest'] + 1e-9).all()
    assert ((band['lowest'] <= band['contest'] + 1e-9) & (band['contest'] <= band['highest'] + 1e-9)).all(), "the contest's own run is one of them"
    records = BacktestEngine(config).run(m, start_date=first, end_date=last, train_start=starts[0])
    assert list(band.index) == list(records.index)
    assert np.allclose(band['contest'], records['equity'] / 2_000_000, atol=6e-6) and np.allclose(band['index_future'], records['index'] / records['index'].iloc[0], atol=6e-6)
    assert band['index_future'].iloc[0] == 1.0 and (band.iloc[0][['lowest', 'middle', 'highest', 'contest']] == 1.0).all()
    assert summary['curves']['ends'] == {name: float(band[name].iloc[-1]) for name in band.columns}
    assert summary['curves']['first_day'] == first and summary['curves']['last_day'] == last


def test_the_range_of_runs_counted_by_hand():
    days = pd.bdate_range('2024-01-01', periods=4)
    curve = lambda values, index=days: pd.DataFrame({'equity': [v * 100.0 for v in values], 'index': [50.0, 55.0, 60.0, 65.0][-len(values):]}, index=index[-len(values):])
    curves = {('a', '1', 0): curve([1.0, 1.1, 1.2, 1.3]), ('a', '1', 1): curve([1.0, 0.9, 0.8]), ('a', '1', 2): curve([1.0, 2.0]),
              ('b', '1', 0): curve([1.0, 1.0, 1.0, 0.5]), ('b', '1', 1): curve([1.0, 1.5, 1.0])}
    band = study.envelope(curves, 100.0, ('a', '1', 0))
    assert band.attrs['runs'] == 5
    assert list(band['lowest']) == [1.0, 1.0, 0.9, 0.5] and list(band['highest']) == [1.0, 1.1, 1.5, 2.0], 'a run that begins later stands at 1 until it does'
    assert list(band['middle']) == [1.0, 1.0, 1.0, 1.0] and list(band['upper_quarter']) == [1.0, 1.0, 1.2, 1.3] and list(band['lower_quarter']) == [1.0, 1.0, 1.0, 0.8]
    assert list(band['contest']) == [1.0, 1.1, 1.2, 1.3] and list(band['index_future']) == [1.0, 1.1, 1.2, 1.3]


def test_the_chart_is_drawn_for_a_light_page_and_for_a_dark_one(written):
    pytest.importorskip('matplotlib')
    m, out, summary, periods, starts, config, folder = written
    for name in ['equity.png', 'equity-dark.png']:
        raw = (out / name).read_bytes()
        assert raw[:8] == b'\x89PNG\r\n\x1a\n' and len(raw) > 20_000, name
    assert (out / 'equity.png').read_bytes() != (out / 'equity-dark.png').read_bytes()


def test_the_chart_draws_the_range_as_a_band_and_the_two_named_lines_on_top(tmp_path, monkeypatch):
    plt = pytest.importorskip('matplotlib.pyplot')
    days = pd.bdate_range('2024-01-01', periods=50)
    steps = np.arange(50)
    band = pd.DataFrame({'lowest': 1 - 0.004 * steps, 'lower_quarter': 1 - 0.002 * steps, 'middle': 1 + 0.001 * steps, 'upper_quarter': 1 + 0.004 * steps,
                         'highest': 1 + 0.008 * steps, 'contest': 1 + 0.002 * steps, 'index_future': 1 + 0.02 * steps}, index=days)
    band.attrs['runs'] = 600
    seen = {}
    monkeypatch.setattr(plt, 'close', lambda fig: seen.update(fig=fig))
    assert study.draw(band, tmp_path / 'chart.png', theme='dark') is True
    ax = seen['fig'].axes[0]
    lines = [l for l in ax.lines if len(l.get_xdata()) == 50]
    thin, thick = [l for l in lines if l.get_linewidth() < 1.5], [l for l in lines if l.get_linewidth() >= 1.5]
    assert len(thin) == 1 and np.allclose(thin[0].get_ydata(), band['middle']), 'the middle run, thin'
    assert {l.get_color() for l in thick} == {study.THEMES['dark']['first'], study.THEMES['dark']['held']} and len(thick) == 2
    own = next(l for l in thick if l.get_color() == study.THEMES['dark']['first'])
    assert np.allclose(own.get_ydata(), band['contest']), "the highlighted line is the contest's own variant"
    held = next(l for l in thick if l.get_color() == study.THEMES['dark']['held'])
    assert np.allclose(held.get_ydata(), band['index_future']), 'and the other the index future'
    bands = [collection for collection in ax.collections if len(collection.get_paths()) == 1 and len(collection.get_paths()[0].vertices) > 90]
    assert len(bands) == 2, 'the whole range, and the middle half of it'
    reach = sorted((float(b.get_paths()[0].vertices[:, 1].min()), float(b.get_paths()[0].vertices[:, 1].max())) for b in bands)
    assert reach[0] == pytest.approx((band['lowest'].min(), band['highest'].max())) and reach[1] == pytest.approx((band['lower_quarter'].min(), band['upper_quarter'].max()))
    assert ax.get_yscale() == 'log'
    labels = [t.get_text() for t in seen['fig'].legends[0].get_texts()]
    assert labels == ["the contest's own variant", 'all 600 runs, lowest to highest (middle half darker)', 'the index future, held and rolled']
    ends = sorted(float(t.get_text()) for t in ax.texts)
    assert ends == sorted(round(float(band[name].iloc[-1]), 2) for name in ['lowest', 'highest', 'contest', 'index_future']), 'each end says where it is'
    titles = [t.get_text() for t in seen['fig'].texts]
    assert 'What NT$1 became, January 2024 to March 2024' in titles and 'logarithmic scale' in titles
    plt.close('all')


def test_a_quick_run_prints_the_first_table_and_writes_nothing(tmp_path, capsys):
    index = around(market(days=2300, start='2018-06-01'), 15000)
    folder = write_market(tmp_path / 'market', index)
    out = tmp_path / 'results'
    study.main(['--folder', str(folder), '--out', str(out), '--quick'])
    printed = capsys.readouterr().out.strip().splitlines()
    assert printed[0] == '<!-- contest settings -->' and printed[1].startswith('| Period | Trading days | Sharpe: lowest / middle / highest of 10 first days |')
    assert [line.split('|')[1].strip() for line in printed[3:]] == [label for _, _, label, _ in study.PERIODS]
    assert not out.exists()

    # The invented exchange trades on both 1 and 2 January. Only the first day allows a two-day run.
    study.main(['--folder', str(folder), '--out', str(out), '--quick', '--until', '2026-01-02'])
    printed = capsys.readouterr().out.strip().splitlines()
    assert 'highest of up to 10 first days |' in printed[1]
    short = next(line for line in printed if line.startswith('| 2026 to 25 Jun |'))
    assert short.split('|')[2].strip() == '2' and ' of 1 |' in short
    assert not out.exists()


def test_a_cutoff_limits_fixed_periods_and_counts_only_starts_with_a_second_day(written, caplog):
    m, _, _, _, starts, config, _ = written
    days = m.index_prices.index
    cutoff = day(days, -300)
    periods = [
        (day(days, -340), day(days, -329), 'complete', ''),
        (day(days, -301), day(days, -40), 'short', ''),
        (day(days, -299), day(days, -1), 'future', ''),
    ]
    summary = study.run(m, None, periods=periods, train_starts=starts[:1], seed_sets=SEEDS, config=config,
                        runs=('study',), how_many_first_days=3, until=cutoff)
    assert 'No data in backtest period' not in caplog.text
    assert list(summary['periods']) == ['complete', 'short']
    assert summary['curves']['period'] == 'complete'
    short = summary['periods']['short']
    assert short['last_day'] == cutoff
    assert short['runs']['study']['first_variant']['days'] == 2
    assert short['runs']['study']['contest_settings']['runs'] == 1
    assert short['runs']['study']['runs'] == 2
    contest, all_runs, *_ = study.tables(summary).split('\n\n')
    assert 'highest of up to 3 first days |' in contest
    assert 'highest of up to 6 runs |' in all_runs and 'among the 6' not in all_runs

    # A report containing only the short period must use its actual count throughout.
    table = study.tables(dict(summary, periods={'short': short}, curves={}))
    assert 'highest of 1 first day |' in table and 'highest of 2 runs |' in table
    assert '| The day the run begins | 1 |' in table


def test_the_data_can_be_ended_on_a_day_and_the_run_is_then_the_run_of_files_that_end_there(written):
    """After more has been downloaded, a study can be made again as it was: `until` names its last day."""
    m, out, summary, periods, starts, config, folder = written
    days = m.index_prices.index
    until = day(days, -120)
    how = dict(periods=periods[1:], train_starts=starts[:1], seed_sets=SEEDS[:1], config=config, runs=('study',), how_many_first_days=2)
    ended = study.run(m, None, until=until, **how)
    assert ended['data']['last_day'] == until == ended['periods']['second']['last_day']
    whole = study.run(m, None, **how)
    assert ended['periods']['first'] == whole['periods']['first'], 'a period that ends before that day is as it was'
    assert ended['periods']['second']['runs']['study']['first_variant']['days'] == whole['periods']['second']['runs']['study']['first_variant']['days'] - 119
    engine = BacktestEngine(config)
    records = engine.run(m, start_date=periods[2][0], end_date=until, train_start=starts[0])
    assert ended['periods']['second']['runs']['study']['first_variant']['return'] == round(records['equity'].iloc[-1] / 2_000_000 - 1, 6)


def test_every_variant_predicts_from_the_same_day_wherever_the_data_end(written, tmp_path):
    """The day from which every variant predicts is the first variant's first. That must hold for data that end
    on that very day, or a few days or months after it, as it does for the whole files; and a period that lies
    before it must then be the period of the whole files, for the variant that trains from an earlier day too."""
    m, out, summary, periods, starts, config, folder = written
    days = m.index_prices.index
    first_prediction = pd.Timestamp(summary['first_prediction'])
    assert BacktestEngine(config).prepare(m, train_start=starts[1]).classifier.window_dates[0] < first_prediction, \
        'left alone, the variant that trains from the earlier day predicts earlier'
    after = days[days > first_prediction]
    whole = pd.read_csv(out / 'variants.csv')
    for number, last in enumerate([first_prediction, after[0], after[59], after[200]]):
        target = tmp_path / f'ended{number}'
        ended = study.run(m, target, periods=periods[:1], train_starts=starts, seed_sets=SEEDS, config=config, runs=('study', 'no_gap'),
                          how_many_first_days=FIRST_DAYS, until=last.strftime('%Y-%m-%d'))
        assert ended['data']['last_day'] == last.strftime('%Y-%m-%d') and ended['first_prediction'] == summary['first_prediction']
        skill = pd.read_csv(target / 'model.csv')
        assert len(skill) == 4 * 2 and (pd.to_datetime(skill['predicts_from']) == first_prediction).all(), \
            'the first day with a probability, in every variant and both ways of training'
        rows = pd.read_csv(target / 'variants.csv')
        same = whole[(whole['period'] == 'before') & whole['run'].isin(['study', 'no_gap'])]
        key = ['run', 'period', 'train_start', 'seeds', 'start']
        pd.testing.assert_frame_equal(rows.sort_values(key).reset_index(drop=True), same.sort_values(key).reset_index(drop=True), check_exact=True)


def test_data_that_end_before_the_first_prediction_stop_the_study_with_a_sentence(written, tmp_path):
    """With data that end before the first variant's first window, that variant has no prediction, and a variant
    that trains from an earlier day may have one already. The study used to run on: the later variants were then
    handed no common day and kept the predictions of their own windows, so that a period came out otherwise than
    on the whole files (and, further back, the summary stopped on an empty table). Nothing is run now, and the
    sentence says what is needed."""
    m, out, summary, periods, starts, config, folder = written
    days = m.index_prices.index
    first_prediction = pd.Timestamp(summary['first_prediction'])
    day_before = days[days < first_prediction][-1]
    earlier = BacktestEngine(config).prepare(m, train_start=starts[1], end_date=day_before.strftime('%Y-%m-%d'))
    own = BacktestEngine(config).prepare(m, train_start=starts[0], end_date=day_before.strftime('%Y-%m-%d'))
    assert earlier.classifier.window_dates and earlier.ml_probs.notna().sum() > 5 and own.classifier.window_dates == [], \
        'on that day the variant that trains from the earlier day has a model and the first variant has none'
    how = dict(periods=periods[:1], train_starts=starts, seed_sets=SEEDS[:1], config=config, runs=('study',), how_many_first_days=1)
    for last in [day_before, days[days < first_prediction][-15], days[900]]:
        with pytest.raises(study.DataEndTooEarly) as stopped:
            study.run(m, tmp_path / 'nothing', until=last.strftime('%Y-%m-%d'), **how)
        first_input = own.features.index[0]
        assert str(stopped.value) == (f"The study needs data up to the first variant's first prediction, which comes no earlier than "
                                      f"{summary['first_prediction']} (3 years after {first_input:%Y-%m-%d}, its first day with inputs); "
                                      f"the data given end on {last:%Y-%m-%d}.")
        assert not (tmp_path / 'nothing').exists(), 'and nothing is written'
    assert first_input + pd.DateOffset(years=3) == first_prediction, 'here the date is a day the invented exchange is open'
    # data that end before the first variant has a single day with inputs: the other sentence
    before_inputs = days[days < first_input][-1]
    with pytest.raises(study.DataEndTooEarly) as none_yet:
        study.run(m, tmp_path / 'nothing', until=before_inputs.strftime('%Y-%m-%d'), **how)
    assert str(none_yet.value) == (f"The study needs data up to the first variant's first prediction, and trained from {starts[0]} that "
                                   f"variant has no day with inputs in data that end on {before_inputs:%Y-%m-%d}.")
    assert not (tmp_path / 'nothing').exists(), 'and nothing is written then either'
    # the first day with data is enough: the study then runs
    assert study.run(m, None, until=summary['first_prediction'], **how)['first_prediction'] == summary['first_prediction']
    # and data that are to end before the files begin are told so as well
    with pytest.raises(study.DataEndTooEarly, match=f'before the first day in the files \\({days[0]:%Y-%m-%d}\\)'):
        study.run(m, tmp_path / 'nothing', until='2000-01-01', **how)
    assert isinstance(stopped.value, ValueError) and not (tmp_path / 'nothing').exists()


@pytest.mark.parametrize('text', ['invalid', '2023-02-29', '2024-13-01', '2024-2-1', '20240229', '2024-W09-4', 'NaT'])
def test_bad_until_dates_stop_at_argument_parsing(text, tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        study.main(['--folder', str(tmp_path / 'absent'), '--out', str(tmp_path / 'results'), '--until', text])
    printed = capsys.readouterr()
    assert stopped.value.code == 2 and printed.out == ''
    assert '--until' in printed.err and 'YYYY-MM-DD' in printed.err and 'Traceback' not in printed.err
    assert not (tmp_path / 'results').exists()


@pytest.mark.parametrize('start, anniversary', [('2020-12-02', '2023-12-02'), ('2020-12-03', '2023-12-03')])
def test_weekend_message_distinguishes_the_anniversary_from_the_friday(written, start, anniversary):
    m, _, _, _, _, config, _ = written
    with pytest.raises(study.DataEndTooEarly) as stopped:
        study.run(m, None, train_starts=[start], seed_sets=SEEDS[:1], config=config, until='2023-11-30')
    assert f'no earlier than 2023-12-01 (the Friday before {anniversary}' in str(stopped.value)
    assert f'3 years after its first day with inputs on {start}' in str(stopped.value)


def test_the_command_says_that_sentence_and_no_more(written, tmp_path, capsys, caplog):
    m, out, summary, periods, starts, config, folder = written
    days = m.index_prices.index
    # the command runs the strategy as set: five years before the first window, training from January 2015
    for options in (['--workers', '1'], ['--quick']):
        caplog.clear()
        with pytest.raises(SystemExit, match='has no day with inputs'):
            study.main(['--folder', str(folder), '--out', str(tmp_path / 'results'), '--until', day(days, 0)] + options)
        assert not caplog.records and capsys.readouterr() == ('', '')
        with pytest.raises(SystemExit) as stopped:
            study.main(['--folder', str(folder), '--out', str(tmp_path / 'results'), '--until', days[1200].strftime('%Y-%m-%d')] + options)
        said = str(stopped.value)
        assert said.startswith("The study needs data up to the first variant's first prediction, which comes no earlier than ") and \
            said.endswith(f'the data given end on {days[1200]:%Y-%m-%d}.') and '5 years after ' in said and '\n' not in said
        assert stopped.value.code == said, 'the sentence is what the command leaves with: it goes to the error stream, and the exit status is 1'
    with pytest.raises(SystemExit, match='The study needs a day to run on, and the data are to end on 2001-02-03, before the first day in the files'):
        study.main(['--folder', str(folder), '--out', str(tmp_path / 'results'), '--until', '2001-02-03'])
    assert not (tmp_path / 'results').exists() and capsys.readouterr().out == '', 'nothing is written and no table is printed'


def test_a_share_of_the_days_scored_is_kept_to_six_places_and_so_printed_once():
    """787 days right of 1,655 are 47.553%. Kept to four places that is 0.4755, which a table then printed as 47.5%:
    a figure rounded twice. Kept to six it is 0.475529, and prints as 47.6%."""
    from types import SimpleNamespace
    from taifex_backtest.report import tables
    from taifex_backtest.strategy.regime import forward_labels
    scored, right = 1655, 787
    days = pd.bdate_range('2020-01-03', periods=scored + 42)
    returns = pd.Series(np.random.default_rng(3).normal(0.0, 0.01, len(days)), index=days)
    labels = forward_labels(returns)
    assert labels.notna().sum() == scored and 0.2 < labels.mean() < 0.8
    agrees = pd.Series(np.arange(len(days)) < right, index=days)           # the first 787 days it is right, then wrong
    probability = pd.Series(np.where(agrees == (labels == 1.0), 0.9, 0.1), index=days)
    got = study.model_skill(SimpleNamespace(ml_probs=probability, returns=returns), days[0])
    assert got['days'] == scored and got['accuracy'] == 0.475529 == round(right / scored, 6)
    assert f"{got['accuracy']:.1%}" == f'{right / scored:.1%}' == '47.6%' and f'{round(right / scored, 4):.1%}' == '47.5%'
    up = int(labels.sum())
    assert got['share_labelled_up'] == round(up / scored, 6) and got['commoner_answer'] == round(max(up, scored - up) / scored, 6)
    assert round(got['auc'], 4) == got['auc'], 'the area under the curve is kept to four places and printed to two'
    # and in the table of the model that share is the cell
    spread = lambda value: {'min': value, 'median': value, 'max': value}
    summary = {'variants': {'count': 1, 'first_days': 1, 'seed_sets': 1, 'train_starts': ['2015-01-01']}, 'periods': {}, 'runs': {'study': ''},
               'model': {'study': {'first_variant': got, 'accuracy': study.spread(pd.Series([got['accuracy']])), 'auc': spread(got['auc']),
                                   'commoner_answer': spread(got['commoner_answer'])}}}
    assert '| The study | 1655 | 47.6% / 47.6% / 47.6% |' in tables(summary)


def test_run_in_several_processes_the_study_writes_the_same_files(written, tmp_path, monkeypatch):
    """Each of the processes is started afresh ("spawn"), whatever the system's own way is. Started as a copy of the
    running process ("fork", which is Linux's way), it waits for ever at the model's first fit: on GitHub's Linux
    runner this test never ended, and the study itself would have stood still after its first variant."""
    import concurrent.futures
    started = []

    class Seen(concurrent.futures.ProcessPoolExecutor):
        def __init__(self, *args, **kwargs):
            how_started = kwargs.get('mp_context')
            started.append(how_started.get_start_method() if how_started is not None else "the system's own way")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', Seen)
    m, out, summary, periods, starts, config, folder = written
    how = dict(periods=periods[1:], train_starts=starts, seed_sets=SEEDS, config=config, runs=('study', 'index_multiples'), how_many_first_days=2)
    study.run(m, tmp_path / 'one', **how)
    assert started == [], 'one process: no others are started'
    study.run(m, tmp_path / 'three', workers=3, folder=folder, **how)
    assert started == ['spawn'], 'the other processes are started afresh on every system'
    for name in ['variants.csv', 'model.csv', 'curves.csv', 'tables.md']:
        assert (tmp_path / 'one' / name).read_bytes() == (tmp_path / 'three' / name).read_bytes(), name
    one, three = json.loads((tmp_path / 'one' / 'summary.json').read_text()), json.loads((tmp_path / 'three' / 'summary.json').read_text())
    assert one == three and len(pd.read_csv(tmp_path / 'one' / 'variants.csv')) == 2 * 4 * 2 * 2


def all_fills(m, periods, starts, config, label):
    first, last = next((f, l) for f, l, name, _ in periods if name == label)
    days = m.index_prices.index
    fills = []
    for start in starts:
        for seeds, tree in SEEDS:
            engine = BacktestEngine(replace(config, xgb_seeds=seeds, tree_seed=tree))
            prepared = engine.prepare(m, train_start=start)
            for begins in days[days >= first][:FIRST_DAYS]:
                engine.run(m, start_date=begins.strftime('%Y-%m-%d'), end_date=last, train_start=start, prepared=prepared)
                fills += engine.fills
    return pd.DataFrame(fills), first, last


def test_each_trade_is_set_against_what_the_contract_traded(written):
    m, out, summary, periods, starts, config, folder = written
    assert summary['liquidity']['period'] == 'before', 'the longest of the three periods'
    fills, first, last = all_fills(m, periods, starts, config, 'before')
    orders = fills[fills['kind'] == 'order']
    carries = fills[(fills['kind'] == 'carry') & (fills['contracts'] > 0)]
    assert len(carries) * 2 == (fills['kind'] == 'carry').sum() > 0, 'a carry is two trades, counted once'
    got = summary['liquidity']['contracts']
    assert set(got) == set(orders['symbol']) and len(got) >= 2
    for symbol, mine in orders.groupby('symbol'):
        assert len(got[symbol]) == 1, 'one stretch: the contract had one size all through this period'
        stretch = got[symbol][0]
        volume = m.series[symbol]['volume']
        shares = [abs(c) / volume.loc[d] for d, c in zip(mine['date'], mine['contracts'])]
        assert stretch['orders_counted'] == len(mine)
        assert stretch['share_of_the_day_largest'] == round(max(shares), 4)
        assert stretch['share_of_the_day_median'] == pytest.approx(np.median(shares), abs=6e-5)
        assert stretch['contracts_a_day_median'] == round(volume[(volume.index >= first) & (volume.index <= last)].median(), 1)
        moved = carries[carries['symbol'] == symbol]
        new_month_the_day_before = m.series[symbol]['next_volume'].shift(1)
        carry_shares = np.array([abs(c) / new_month_the_day_before.loc[d] for d, c in zip(moved['date'], moved['contracts'])])
        assert stretch['carries_counted'] == len(moved) > 0
        assert stretch['carry_share_largest'] == round(np.nanmax(carry_shares), 4) and stretch['carry_share_median'] == pytest.approx(np.nanmedian(carry_shares), abs=6e-5)
        assert stretch['carries_above_a_quarter'] == int((carry_shares > 0.25).sum())


def test_the_trades_are_set_against_the_trading_of_the_longest_period_from_its_first_day_to_its_last(written, monkeypatch):
    """The invented contracts trade the same number every day, so the test above cannot tell which days the middle day
    is taken over. This one looks at the days asked for."""
    m, out, summary, periods, starts, config, folder = written
    asked, real = [], study.liquidity
    def noted(market, fills, first, last):
        asked.append((first, last))
        return real(market, fills, first, last)
    monkeypatch.setattr(study, 'liquidity', noted)
    again = study.run(m, None, periods=periods, train_starts=starts[:1], seed_sets=SEEDS[:1], config=config, runs=('study',), how_many_first_days=1)
    first, last, label, _ = periods[0]
    assert again['liquidity']['period'] == label == 'before' and asked == [(first, last)], "the longest period's own first and last day, not the data's"
    assert first > day(m.index_prices.index, 0)


def test_trades_are_measured_against_their_own_day_and_a_contract_cut_in_size_is_two_stretches():
    days = pd.bdate_range('2026-06-29', periods=10)            # the gold future was cut to a tenth on 6 July 2026, the sixth of these days
    cut = pd.Timestamp('2026-07-06')
    assert days[5] == cut
    series = pd.DataFrame({'volume': [100.0, 400.0, 50.0, 0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0],
                           'next_volume': [10.0, 20.0, 4.0, 8.0, 2.0, 80.0, 90.0, 100.0, np.nan, 120.0]}, index=days)
    quiet_then_busy = Market({'TX': pd.DataFrame({'volume': [1.0] * 10, 'next_volume': [1.0] * 10}, index=days), 'TGF': series})
    fills = pd.DataFrame([
        {'date': days[0], 'symbol': 'TGF', 'kind': 'order', 'contracts': -10},      # 10 of 100
        {'date': days[1], 'symbol': 'TGF', 'kind': 'order', 'contracts': 20},       # 20 of 400
        {'date': days[2], 'symbol': 'TGF', 'kind': 'order', 'contracts': 20},       # 20 of 50
        {'date': days[2], 'symbol': 'TGF', 'kind': 'carry', 'contracts': -5},       # the old month's half of a carry: not counted
        {'date': days[2], 'symbol': 'TGF', 'kind': 'carry', 'contracts': 5},        # 5 of the 20 the new month traded the day before
        {'date': days[3], 'symbol': 'TGF', 'kind': 'order', 'contracts': 3},        # nothing traded that day: no share
        {'date': days[4], 'symbol': 'TGF', 'kind': 'carry', 'contracts': 6},        # 6 of 8
        {'date': days[6], 'symbol': 'TGF', 'kind': 'order', 'contracts': -300},     # after the cut: 300 of 3000
        {'date': days[7], 'symbol': 'TGF', 'kind': 'carry', 'contracts': 9},        # 9 of 90
        {'date': days[9], 'symbol': 'TGF', 'kind': 'carry', 'contracts': 9},        # the new month had no figure the day before
    ])
    before, after = study.liquidity(quiet_then_busy, fills, '2026-06-29', '2026-07-10')['TGF']
    assert before == {'first_day': '2026-06-29', 'last_day': '2026-07-03', 'point_value': 100.0, 'contracts_a_day_median': 100.0,
                      'orders_counted': 4, 'share_of_the_day_median': 0.1, 'share_of_the_day_largest': 0.4,
                      'carries_counted': 2, 'carry_share_median': 0.5, 'carry_share_largest': 0.75, 'carries_above_a_quarter': 1,
                      'carries_with_no_trading_to_set_against': 0}
    assert after == {'first_day': '2026-07-06', 'last_day': '2026-07-10', 'point_value': 10.0, 'contracts_a_day_median': 4000.0,
                     'orders_counted': 1, 'share_of_the_day_median': 0.1, 'share_of_the_day_largest': 0.1,
                     'carries_counted': 2, 'carry_share_median': 0.1, 'carry_share_largest': 0.1, 'carries_above_a_quarter': 0,
                     'carries_with_no_trading_to_set_against': 1}
    whole = study.liquidity(quiet_then_busy, fills, '2026-07-06', '2026-07-10')['TGF']
    assert len(whole) == 1 and whole[0]['point_value'] == 10.0, 'a period that begins on the day of the cut has one stretch'


def test_the_results_carry_a_fingerprint_of_the_code_that_made_them(written, tmp_path):
    m, out, summary, periods, starts, config, folder = written
    assert summary['code'] == study.code_digest() and len(summary['code']) == 16
    import shutil
    import taifex_backtest
    copy = tmp_path / 'taifex_backtest'
    shutil.copytree(pathlib.Path(taifex_backtest.__file__).parent, copy, ignore=shutil.ignore_patterns('__pycache__'))
    def digest_of(folder):
        import hashlib
        d = hashlib.sha256()
        for path in sorted(folder.rglob('*.py')):
            if path.relative_to(folder).as_posix() == 'report.py':
                continue
            d.update(path.relative_to(folder).as_posix().encode()); d.update(path.read_bytes().replace(b'\r\n', b'\n'))
        return d.hexdigest()[:16]
    assert digest_of(copy) == study.code_digest(copy) == summary['code'], 'counted again here, and on a copy, the same'

    # the file that only lays the results out is the one file left out: its wording may change without a new run
    layout = copy / 'report.py'
    layout.write_text(layout.read_text().replace("'The study'", "'The study itself'"))
    assert "'The study itself'" in layout.read_text() and study.code_digest(copy) == summary['code']

    # every other file counts: a changed rule, a changed setting, a file moved to another folder, a new file
    for name in sorted(p.relative_to(copy).as_posix() for p in copy.rglob('*.py')):
        if name == 'report.py':
            continue
        path = copy / name
        before = path.read_text()
        path.write_text(before + '\n# a line more\n')
        assert study.code_digest(copy) != summary['code'], f'{name} changed and the fingerprint did not'
        path.write_text(before)
    assert study.code_digest(copy) == summary['code']
    rules = copy / 'strategy' / 'signals.py'
    changed = rules.read_text().replace("direction = Direction.SHORT\n            strength = 0.8", "direction = Direction.LONG\n            strength = 0.8")
    assert changed != rules.read_text()
    rules.write_text(changed)
    assert study.code_digest(copy) != summary['code'] and digest_of(copy) == study.code_digest(copy), 'one changed rule and the fingerprint is another'
    rules.write_text(rules.read_text().replace("direction = Direction.LONG\n            strength = 0.8", "direction = Direction.SHORT\n            strength = 0.8"))
    assert study.code_digest(copy) == summary['code']
    (copy / 'strategy' / 'signals.py').rename(copy / 'signals.py')
    assert study.code_digest(copy) != summary['code'], 'the same file in another folder is another fingerprint'


def test_the_way_that_turns_the_label_of_an_unchanged_span(written):
    """The invented prices never end a span exactly where they began (they have four decimals), so here no label
    turns and that way has to come out as the study itself; the summary says how many labels turned."""
    m, out, summary, periods, starts, config, folder = written
    assert summary['ties']['days_whose_label_turns'] == []
    from taifex_backtest.strategy.regime import forward_labels
    returns = BacktestEngine(config).feature_engineer.compute_returns(m.index_prices)
    labels = forward_labels(returns)
    assert summary['ties']['labelled_days'] == int(labels[labels.index >= starts[0]].notna().sum()) > 1000, "the days the first variant has a label for"
    assert summary['ties']['labelled_days_from_the_earliest_start'] == int(labels[labels.index >= min(starts)].notna().sum()) > summary['ties']['labelled_days']
    variants = pd.read_csv(out / 'variants.csv')
    side = variants.pivot_table(index=['period', 'train_start', 'seeds', 'start'], columns='run', values='return')
    assert (side['ties_count_as_up'] == side['study']).all()
    for label, t in summary['ties']['periods'].items():
        assert t['runs_with_another_return'] == 0 and t['runs'] == 4 * FIRST_DAYS
    assert '<!-- one label -->' in (out / 'tables.md').read_text()


def test_turning_one_label_is_counted_and_shown(tmp_path):
    """The same on prices in whole numbers, where one span does end where it began."""
    from conftest import write_market
    index = around(market(days=2300, start='2018-06-01'), 15000).round(0)
    days = index.index
    at = 1500
    index.iloc[at + 10] = index.iloc[at]                      # ten days on, exactly the same price
    index.iloc[at + 42] = index.iloc[at] + 300                 # and higher after forty-two: only the ten-day span is unchanged
    m = Market.from_folder(write_market(tmp_path / 'market', index), ['MTX', 'TGF', 'XIF'])
    config = StrategyConfig(xgb_n_estimators=12, walk_forward_initial_years=3)
    summary = study.run(m, tmp_path / 'out', periods=[(day(days, -700), None, 'late', 'x')], train_starts=[day(days, 451)],
                        seed_sets=SEEDS, config=config, runs=('study', 'ties_count_as_up'), how_many_first_days=3)
    turned = summary['ties']['days_whose_label_turns']
    assert day(days, at) in turned and len(turned) <= 3, 'that day, and no more than a stray other'
    row = summary['ties']['periods']['late']
    assert row['runs'] == 6 and set(row['largest_change']) == {'train_start', 'seeds', 'first_day', 'return', 'return_turned', 'sharpe', 'sharpe_turned'}
    variants = pd.read_csv(tmp_path / 'out' / 'variants.csv')
    side = variants.pivot_table(index=['train_start', 'seeds', 'first_day'], columns='run', values='return')
    moved = (side['ties_count_as_up'] - side['study']).abs()
    assert row['runs_with_another_return'] == int((moved > 0).sum()) > 0
    c = row['largest_change']
    assert (c['train_start'], c['seeds'], c['first_day']) == moved.idxmax(), 'the run that moves most, not the one that moves least'
    assert c['return'] == side.loc[moved.idxmax(), 'study'] and c['return_turned'] == side.loc[moved.idxmax(), 'ties_count_as_up']
    text = study.tables(summary)
    assert f"| {row['runs_with_another_return']} of 6 | {signed(c['return'])} to {signed(c['return_turned'])} |" in text
