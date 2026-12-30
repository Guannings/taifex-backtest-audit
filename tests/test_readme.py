"""The README against the study's results and the code: a figure in the text has to be the figure that was computed.

`results/` is what `python -m taifex_backtest.study` wrote on the exchange's real files. These tests read it; they do
not run the study and they fetch nothing.
"""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from taifex_backtest import study
from taifex_backtest.config import StrategyConfig
from taifex_backtest.data.contracts import CONTRACT_SPECS

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / 'README.md').read_text()
RESULTS = ROOT / 'results'
SUMMARY = json.loads((RESULTS / 'summary.json').read_text())
VARIANTS = pd.read_csv(RESULTS / 'variants.csv', float_precision='round_trip')
TEXT = ' '.join(README.split())       # the README with its line breaks taken out, for sentences that wrap
LONG = '2020 to the end'


def pct(value):
    text = f'{value:+.1%}'
    return '0.0%' if text in ('-0.0%', '+0.0%') else text.replace('-', '−')       # the README writes a real minus sign in its prose


def num(value):
    text = f'{value:.2f}'
    return '0.00' if text == '-0.00' else text.replace('-', '−')       # a zero carries no sign


def day(text):
    d = pd.Timestamp(text)
    return f'{d.day} {d:%B %Y}'


def three(values):
    return {'min': values.min(), 'median': values.median(), 'max': values.max()}


def study_of(period):
    return SUMMARY['periods'][period]['runs']['study']


# ---------------------------------------------------------------- the results are the study's, as the code defines it

def test_the_results_were_made_by_the_code_they_sit_next_to():
    assert SUMMARY['code'] == study.code_digest(), \
        'the package has changed since results/ was written: run `python -m taifex_backtest.study` again, then refill the README'


def test_the_results_were_made_by_the_study_as_the_code_now_defines_it():
    assert SUMMARY['variants'] == {'train_starts': study.TRAIN_STARTS, 'seed_sets': len(study.SEED_SETS), 'count': 60, 'first_days': study.FIRST_DAYS}
    assert list(SUMMARY['periods']) == [label for _, _, label, _ in study.PERIODS]
    assert SUMMARY['runs'] == {name: what for name, (what, _) in study.RUNS.items()}
    assert SUMMARY['data']['contracts'] == ['MTX', 'TGF', 'TX', 'XIF'] and SUMMARY['data']['day_files'] == ['put_call', 'usdtwd']
    assert len(VARIANTS) == 60 * 10 * 5 * len(study.PERIODS) and (VARIANTS.groupby(['run', 'period']).size() == 600).all()
    assert (VARIANTS.groupby(['run', 'period', 'train_start', 'seeds']).size() == 10).all() and set(VARIANTS['start']) == set(range(10))
    assert set(VARIANTS['train_start']) == set(study.TRAIN_STARTS)
    assert set(VARIANTS['seeds']) == {' '.join(str(s) for s in seeds) for seeds, _ in study.SEED_SETS}
    for first, last, label, _ in study.PERIODS:
        days = sorted(VARIANTS[VARIANTS['period'] == label]['first_day'].unique())
        assert len(days) == 10 and days[0] >= first and (last is None or days[-1] < last), f'{label}: ten first days, all inside the period'


def test_the_summary_is_what_the_rows_add_up_to():
    for label, period in SUMMARY['periods'].items():
        for name, got in period['runs'].items():
            mine = VARIANTS[(VARIANTS['period'] == label) & (VARIANTS['run'] == name)]
            for column in ['sharpe', 'return', 'max_drawdown']:
                assert got[column] == pytest.approx(three(mine[column]), abs=1e-9), (label, name, column)
            assert got['runs'] == 600 and got['runs_with_a_gain'] == (mine['return'] > 0).sum()
            figures = mine.drop(columns=['run', 'period', 'train_start', 'seeds', 'tree_seed', 'start', 'first_day'])
            assert got['different_runs'] == len(figures.drop_duplicates()), (label, name, 'rows equal in every figure are one run')
            assert got['runs_ahead_of_the_index_future'] == (mine['return'] > mine['index_future']).sum()
            contest = mine[(mine['train_start'] == study.TRAIN_STARTS[0]) & (mine['seeds'] == '42 123 7')]
            first = contest[contest['start'] == 0].iloc[0]
            for column in ('sharpe', 'index_future_sharpe', 'return'):
                assert got['first_variant'][column] == first[column]
            assert got['contest_settings']['sharpe'] == pytest.approx(three(contest['sharpe']), abs=1e-9) and got['contest_settings']['runs'] == 10
            assert got['contest_settings']['return'] == pytest.approx(three(contest['return']), abs=1e-9)
            assert got['contest_settings']['runs_with_a_gain'] == (contest['return'] > 0).sum()
            own_day = mine[mine['start'] == 0]
            assert got['sharpe_over_the_seeds_alone'] == pytest.approx(three(own_day[own_day['train_start'] == study.TRAIN_STARTS[0]]['sharpe']), abs=1e-9)
            assert got['sharpe_over_the_starts_alone'] == pytest.approx(three(own_day[own_day['seeds'] == '42 123 7']['sharpe']), abs=1e-9)
            assert got['sharpe_over_the_first_days_alone'] == pytest.approx(three(contest['sharpe']), abs=1e-9)
            for number, by_day in enumerate(got['by_first_day']):
                that_day = mine[mine['start'] == number]
                assert by_day['first_day'] == that_day['first_day'].iloc[0] and by_day['runs'] == 60
                assert by_day['sharpe'] == pytest.approx(three(that_day['sharpe']), abs=1e-9) and by_day['runs_with_a_gain'] == (that_day['return'] > 0).sum()
    model = pd.read_csv(RESULTS / 'model.csv')
    assert (model['predicts_from'] == SUMMARY['first_prediction']).all(), "every variant's first prediction is for the same day"
    for name, got in SUMMARY['model'].items():
        mine = model[model['run'] == name]
        assert len(mine) == 60
        for column in ['accuracy', 'auc', 'commoner_answer']:
            assert got[column] == pytest.approx(three(mine[column]), abs=1e-9), (name, column)


def test_the_tables_file_is_made_from_the_summary():
    assert (RESULTS / 'tables.md').read_text() == study.tables(SUMMARY)


def test_a_share_of_days_in_the_model_table_is_the_count_it_stands_for_rounded_once():
    """A row of model.csv gives each share of days to six places beside the number of days scored, so the count
    behind it is known exactly: 0.475529 of 1,655 days is 787 days. The table and the opening paragraph have to give
    what those counts are to a tenth of a per cent. Kept to four places, 787 of 1,655 (47.553%) stood as 0.4755 and
    was printed as 47.5%: a figure rounded twice."""
    model = pd.read_csv(RESULTS / 'model.csv')
    table = next(block for block in (RESULTS / 'tables.md').read_text().strip().split('\n\n') if block.startswith('<!-- model -->'))
    for name in ('study', 'no_gap', 'inputs_at_zero'):
        mine = model[model['run'] == name]
        days = int(mine['days'].iloc[0])
        assert (mine['days'] == days).all() and days > 1000
        exact = {}
        for column in ('accuracy', 'commoner_answer', 'share_labelled_up'):
            counts = (mine[column] * days).round()
            assert ((mine[column] - counts / days).abs() < 5.1e-7).all(), f'{name}, {column}: each row is a share of whole days, kept to six places'
            exact[column] = counts / days
        right, commoner = exact['accuracy'], exact['commoner_answer']
        cells = f"| {study.RUN_TITLES[name]} | {days} | {right.min():.1%} / {right.median():.1%} / {right.max():.1%} | {commoner.median():.1%} |"
        assert cells in table, f'the table does not give {cells}'
        if name == 'study':
            assert (f"on {right.min():.1%} to {right.max():.1%} of days, where always giving the commoner answer would be right on "
                    f"{commoner.median():.1%}.") in TEXT


# ---------------------------------------------------------------- the README says what the results say

def test_the_readmes_tables_are_the_studys_own_line_for_line():
    blocks = (RESULTS / 'tables.md').read_text().strip().split('\n\n')
    assert [block.splitlines()[0] for block in blocks] == [
        '<!-- contest settings -->', '<!-- all runs -->', '<!-- by first day: 2020 -->', '<!-- by first day: 2020 to the end -->', '<!-- one thing alone -->',
        '<!-- one thing put back at a time -->', '<!-- model -->', '<!-- one label -->']
    for block in blocks:
        assert block in README, f'the table under {block.splitlines()[0]} is not in the README as the study wrote it'


def test_the_chart_in_the_readme_is_the_picture_of_the_day_by_day_table(tmp_path):
    for name in ['equity.png', 'equity-dark.png']:
        assert f'results/{name}' in README and (RESULTS / name).read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
    band = pd.read_csv(RESULTS / 'curves.csv', index_col='date', parse_dates=['date'])
    assert SUMMARY['curves']['ends'] == {name: float(band[name].iloc[-1]) for name in band.columns} and SUMMARY['curves']['runs'] == 600
    assert band.index[0].strftime('%Y-%m-%d') == SUMMARY['curves']['first_day'] and band.index[-1].strftime('%Y-%m-%d') == SUMMARY['data']['last_day']
    whole = study_of(LONG)
    assert band['contest'].iloc[-1] == pytest.approx(1 + whole['first_variant']['return'], abs=6e-6)
    assert band['index_future'].iloc[-1] == pytest.approx(1 + whole['first_variant']['index_future'], abs=6e-6)
    assert band['lowest'].iloc[-1] == pytest.approx(1 + whole['return']['min'], abs=6e-6) and band['highest'].iloc[-1] == pytest.approx(1 + whole['return']['max'], abs=6e-6), \
        'the two ends of the band are the lowest and the highest return of all the runs (the day-by-day table keeps five places)'
    matplotlib = pytest.importorskip('matplotlib')
    band.attrs['runs'] = 600
    other_version = []
    for name, theme in [('equity.png', 'light'), ('equity-dark.png', 'dark')]:
        study.draw(band, tmp_path / name, theme=theme)
        drawn, kept = (tmp_path / name).read_bytes(), (RESULTS / name).read_bytes()
        assert drawn[:8] == kept[:8] and drawn[16:24] == kept[16:24], f'{name}: drawn again, it is not a PNG of the same width and height'
        # A PNG that matplotlib writes names the version that drew it. Under that version the picture drawn again is
        # the kept one byte for byte; another version sets a letter a little otherwise, and only the size is compared.
        if f'Matplotlib version{matplotlib.__version__},'.encode() in kept:
            from matplotlib.image import imread
            # Dot for dot, not byte for byte (the same dots can be packed otherwise), and asked as one yes or no: to
            # show where two files of 150,000 bytes differ, pytest works for hours.
            a, b = imread(tmp_path / name), imread(RESULTS / name)
            same = a.shape == b.shape and bool((a == b).all())
            assert same, (f'{name} is not the picture of results/curves.csv as matplotlib {matplotlib.__version__} draws it here: '
                          f'make it again with --tables (another build of the same version can set a letter otherwise)')
        else:
            other_version.append(name)
    if other_version:
        pytest.skip(f"matplotlib {matplotlib.__version__} is not the version that drew {' and '.join(other_version)}: drawn again and compared in size, not dot for dot")


def test_every_file_the_readme_names_is_there():
    named = set(re.findall(r'`((?:taifex_backtest|tests|results|data)/[\w./-]+\.(?:py|md|json|csv|png|yml|txt))`', README))
    named |= {f'taifex_backtest/{n}' for n in re.findall(r'^  ((?:data|strategy|backtest)/\w+\.py|study\.py|report\.py)', README, flags=re.M)}
    assert len(named) >= 8
    for path in sorted(named):
        assert (ROOT / path).exists(), path


def test_the_opening_paragraphs_give_the_studys_figures():
    whole, model = study_of(LONG), SUMMARY['model']['study']
    first, contest = whole['first_variant'], whole['contest_settings']
    whole_period = SUMMARY['periods'][LONG]
    assert (f"From {pd.Timestamp(whole_period['first_day']):%B %Y} to {pd.Timestamp(whole_period['last_day']):%B %Y} the strategy's Sharpe ratio lies between "
            f"{num(whole['sharpe']['min'])} and {num(whole['sharpe']['max'])} across the 600 runs, with {num(whole['sharpe']['median'])} in the middle, and it ends "
            f"with a gain in {whole['runs_with_a_gain']} of them.") in TEXT
    assert f"has a Sharpe ratio of {num(first['index_future_sharpe'])}, and " in TEXT
    ahead = whole['runs_ahead_of_the_index_future']
    assert ('none of the 600 runs ends ahead of it' if ahead == 0 else f'{ahead} of the 600 runs end ahead of it') in TEXT
    assert (f"The training start and seeds the strategy was first written with, begun on each of 10 neighbouring days, give between "
            f"{num(contest['sharpe']['min'])} and {num(contest['sharpe']['max'])}.") in TEXT
    opening, origin, results = TEXT.index('This repository is the check of a backtest.'), TEXT.index('## Where the strategy came from'), TEXT.index('## Results')
    assert opening < origin < results and 'contest' not in TEXT[:TEXT.index('**What came out.**')], \
        'the README opens with what the repository is; where the strategy came from is told after the opening and before the results that name it'
    assert (f"on {model['accuracy']['min']:.1%} to {model['accuracy']['max']:.1%} of days, where always giving the commoner answer "
            f"would be right on {model['commoner_answer']['median']:.1%}.") in TEXT
    by_day = study_of('2020')['by_first_day']
    later = [d['sharpe']['median'] for d in by_day[1:]]
    assert (f"For 2020 the 60 variants have a middle Sharpe ratio between {num(min(later))} and {num(max(later))} when begun on each of the 9 trading days "
            f"from {day(by_day[1]['first_day'])} on. Begun on {day(by_day[0]['first_day'])} they have {num(by_day[0]['sharpe']['median'])}, and that run "
            f"differs in a second way as well: the model's first prediction is for {day(SUMMARY['first_prediction'])}, so it writes its first positions "
            f"without one.") in TEXT
    assert len(later) == 9 and by_day[0]['sharpe']['median'] < min(later) - 0.5, 'the sentence is there because the first day stands apart from the nine after it'
    assert SUMMARY['first_prediction'] == by_day[1]['first_day'], 'and each of the nine later days begins with a prediction'
    assert 'three things nobody chose for a reason: the month the training data starts in, the random seeds of the model, and the day a run begins' in TEXT


def test_the_charts_description_gives_where_each_line_ends():
    ends = SUMMARY['curves']['ends']
    assert (f"a grey band for the 600 runs, which end between {ends['lowest']:.2f} and {ends['highest']:.2f}, with the middle half of them darker and, as "
            f"a thin line, their middle day by day, which is no one run and ends at {ends['middle']:.2f}; the contest's own variant begun on the first day, "
            f"which ends at {ends['contest']:.2f}; and the index future held and rolled, which ends at {ends['index_future']:.2f}.") in TEXT


def moves(before, after):
    if num(before) == num(after):
        return f'stays at {num(after)}'
    return f"{'rises' if after > before else 'falls'} from {num(before)} to {num(after)}"


def test_the_notes_under_the_tables_give_the_studys_figures():
    whole, y2020, model = study_of(LONG), study_of('2020'), SUMMARY['model']['study']
    way = lambda period, name: SUMMARY['periods'][period]['runs'][name]['sharpe']
    assert f"on the exchange's files from {day(SUMMARY['data']['first_day'])} to {day(SUMMARY['data']['last_day'])}" in TEXT
    assert f"the model's first prediction is for the same day, {day(SUMMARY['first_prediction'])}." in TEXT
    assert f"of which there are only {study_of('since 26 Jun 2026')['first_variant']['days']}." in TEXT
    assert "begun on the period's first trading day and on each of the 9 trading days after it. That makes 600 **runs** a period." in TEXT
    different = {label: study_of(label)['different_runs'] for label in SUMMARY['periods']}
    assert (f"the 60 variants are one run from each first day, {different['2018-19']} in all. In 2026 to 25 June there are {different['2026 to 25 Jun']} "
            f"different runs and since 26 June 2026 {different['since 26 Jun 2026']}, so") in TEXT
    assert different['2018-19'] == 10 and different[LONG] == 600, 'one run a first day before there is any prediction; no two alike over the whole stretch'
    assert max(different['2026 to 25 Jun'], different['since 26 Jun 2026']) < 300, '"in some periods, the shortest above all, most of the 600 are such copies"'
    assert "in some periods, the shortest above all, most of the 600 are such copies" in TEXT
    assert (f"The middle Sharpe ratio of the whole stretch {moves(whole['sharpe']['median'], way(LONG, 'index_multiples')['median'])}, and of 2020 "
            f"{moves(y2020['sharpe']['median'], way('2020', 'index_multiples')['median'])}.") in TEXT
    assert f"The middle of the whole stretch {moves(whole['sharpe']['median'], way(LONG, 'no_gap')['median'])}." in TEXT
    assert (f"With them at zero the middle of the whole stretch is {num(way(LONG, 'inputs_at_zero')['median'])}; fed, it is {num(whole['sharpe']['median'])}.") in TEXT
    scored = model['first_variant']
    assert f"scored on the {scored['days']:,} days from {day(scored['first_day'])} to {day(scored['last_day'])}" in TEXT
    assert f"Across the 60 variants it runs from {num(model['auc']['min'])} to {num(model['auc']['max'])}." in TEXT
    assert f"a run begun on {day(y2020['by_first_day'][0]['first_day'])} writes its first positions without one" in TEXT
    assert SUMMARY['first_prediction'] > y2020['by_first_day'][0]['first_day'] and SUMMARY['first_prediction'] == y2020['by_first_day'][1]['first_day']


def test_the_section_on_one_days_label_says_what_the_study_counted():
    ties = SUMMARY['ties']
    turned = ties['days_whose_label_turns']
    assert len(turned) == 1, 'the section is written for one day; with another number of days it has to be rewritten'
    assert (f"On {day(turned[0])} the index future settled at a price, and ten trading days later at exactly the same price.") in TEXT
    assert f"changes the label of that one day, out of the {ties['labelled_days']:,} days the contest's own variant has a label for, and nothing else." in TEXT
    assert ties['labelled_days'] < ties['labelled_days_from_the_earliest_start']
    whole = ties['periods'][LONG]
    most = whole['largest_change']
    rows = VARIANTS[VARIANTS['period'] == LONG].pivot_table(index=['train_start', 'seeds', 'first_day'], columns='run', values='return')
    moved = (rows['ties_count_as_up'] - rows['study']).abs()
    assert whole['runs_with_another_return'] == (moved > 0).sum() and whole['runs'] == 600
    assert moved.idxmax() == (most['train_start'], most['seeds'], most['first_day'])
    assert most['return'] == rows.loc[moved.idxmax(), 'study'] and most['return_turned'] == rows.loc[moved.idxmax(), 'ties_count_as_up']
    seeds = most['seeds'].split()
    how_many = 'all 600 runs' if whole['runs_with_another_return'] == 600 else f"{whole['runs_with_another_return']} of the 600 runs"
    assert (f"With that label turned, {how_many} come out differently over 2020 to the end. "
            f"The one that moves most (training data from {pd.Timestamp(most['train_start']):%B %Y}, seeds {', '.join(seeds[:-1])} and {seeds[-1]}, "
            f"begun on {day(most['first_day'])}) goes from a return of {pct(most['return'])} to {pct(most['return_turned'])}.") in TEXT
    assert SUMMARY['first_prediction'] == '2020-01-03' and "from the first trading day of 2020, one day before the model's first prediction" in TEXT


def test_the_way_the_readme_reads_each_comparison_is_the_way_the_figures_point():
    """Sentences that say more than a figure: each holds only while the figures point that way."""
    whole = study_of(LONG)
    way = lambda period, name: SUMMARY['periods'][period]['runs'][name]['sharpe']
    assert way(LONG, 'index_multiples')['median'] > whole['sharpe']['median'], '"priced this way they gain whenever the index does"'
    alone = [whole['sharpe_over_the_seeds_alone'], whole['sharpe_over_the_starts_alone'], whole['sharpe_over_the_first_days_alone']]
    assert all(spread['max'] - spread['min'] > 0.2 for spread in alone), '"a strategy whose figure moves this far with any of the three"'
    days_alone, others = alone[2], alone[:2]
    assert days_alone['max'] - days_alone['min'] >= 0.5 * max(o['max'] - o['min'] for o in others), '"the day a run begins matters as much as the other two things"'
    model = SUMMARY['model']['study']
    assert model['accuracy']['max'] < model['commoner_answer']['median'] + 0.01, 'the model is not right more often than the commoner answer by a point'


# ---------------------------------------------------------------- the README says what the code says

def test_the_settings_in_the_readme_are_the_codes():
    cfg = StrategyConfig()
    assert (f"Every trade, a carry's two included, pays a fee of NT${cfg.futures_fee_per_contract:.0f} a contract and the exchange's transaction tax.") in TEXT
    assert f'The fee of NT${cfg.futures_fee_per_contract:.0f} a contract is an assumption' in TEXT
    assert cfg.slippage_ticks == 1 and "today's opening price, one tick worse" in TEXT and "a tick worse on each side" in TEXT
    assert (f"no sooner than {cfg.min_rebalance_days} trading days after the last ones, and then as soon as {cfg.max_rebalance_days} days have passed, "
            f"the state changes that day, or the account stands {cfg.drawdown_rebalance_threshold:.0%} below its high") in TEXT
    assert f"If the account has fallen {cfg.stop_loss_drawdown:.0%} from its high (more when volatility is high, up to {2 * cfg.stop_loss_drawdown:.0%})" in TEXT
    assert (f"No position may take more than {cfg.max_position_margin_pct:.0%} of the account's value that day in margin, and all together no more than "
            f"{cfg.max_margin_utilization:.0%}.") in TEXT
    assert f"The rules write new positions every {cfg.min_rebalance_days} to {cfg.max_rebalance_days} trading days" in TEXT
    assert f"its next ones {cfg.min_rebalance_days} to {cfg.max_rebalance_days} trading days later" in TEXT
    assert cfg.initial_capital == 2_000_000 and 'NT$2,000,000' in TEXT
    assert cfg.risk_free_rate == 0.015 and 'a yearly rate of 1.5%' in TEXT and 'takes 1.5% a year off' in TEXT
    assert cfg.legs == {'index_futures': 'MTX', 'gold_futures': 'TGF', 'sector_futures': 'XIF'}
    assert study.TRAIN_STARTS[0] == '2015-01-01' and cfg.xgb_seeds == (42, 123, 7) and 'training data from January 2015 and seeds 42, 123 and 7' in TEXT
    assert sorted(study.TRAIN_STARTS)[0] == '2014-08-01' and 'to five months earlier' in TEXT
    chosen_on = [label for _, _, label, what in study.PERIODS if 'settings were chosen on' in what and 'not chosen' not in what]
    assert chosen_on == ['2020', '2022', '2024-25'] and "**2020, 2022 and 2024-25** are the three periods the contest's settings were chosen on" in TEXT


def test_the_contract_table_in_the_readme_is_the_codes():
    def row(symbol, name):
        spec = CONTRACT_SPECS[symbol]
        sizes = [f'NT${size:.0f}' for _, size in spec.sizes]
        worth = sizes[0] if len(sizes) == 1 else f"{sizes[0]}; {sizes[1]} from {day(spec.sizes[1][0])}"
        tax = f'{spec.tax_rate * 100:.5f}'.rstrip('0').rstrip('.') + '%'
        held = {'third_wednesday': 'the day before its last trading day', 'the_20th': 'the last trading day before the 20th'}[spec.held_until.__name__]
        return f"| {symbol}, {name} | {worth} | {spec.tick_size:g} | {tax} | {spec.margin_rate:.2%} | {held} |"
    for symbol, name in [('MTX', 'mini index future'), ('TGF', 'NT dollar gold future'), ('XIF', 'sub-index future')]:
        assert row(symbol, name) in README, row(symbol, name)
    assert '2026-08-12' in CONTRACT_SPECS['MTX'].margin_basis and '2026-08-12' in CONTRACT_SPECS['XIF'].margin_basis and '2026-07-06' in CONTRACT_SPECS['TGF'].margin_basis
    assert '(12 August 2026 for the index contracts, 6 July 2026 for gold)' in TEXT


def test_what_the_readme_says_about_thin_markets_is_what_was_measured():
    traded = SUMMARY['liquidity']
    assert traded['period'] == LONG
    c = traded['contracts']
    assert [len(c[symbol]) for symbol in ('MTX', 'TGF', 'XIF')] == [1, 2, 2], 'the two contracts that were cut in size have a stretch before and one after'
    for symbol in ('TGF', 'XIF'):
        assert c[symbol][0]['last_day'] == '2026-07-03' and c[symbol][1]['first_day'] == '2026-07-06' and c[symbol][0]['point_value'] == 10 * c[symbol][1]['point_value']
    assert (f"the month held traded {c['TGF'][0]['contracts_a_day_median']:,.0f} and {c['XIF'][0]['contracts_a_day_median']:,.0f} contracts in a middle day; "
            f"since then {c['TGF'][1]['contracts_a_day_median']:,.0f} and {c['XIF'][1]['contracts_a_day_median']:,.0f} of the smaller contracts, which is "
            f"{c['TGF'][1]['contracts_a_day_median'] / 10:,.1f} and {c['XIF'][1]['contracts_a_day_median'] / 10:,.1f} of the old size; MTX trades "
            f"{c['MTX'][0]['contracts_a_day_median']:,.0f}.") in TEXT
    largest = lambda symbol: max(stretch['share_of_the_day_largest'] for stretch in c[symbol])
    assert f"the largest in any run was {largest('TGF'):.0%} of that day's trading in TGF and {largest('XIF'):.0%} in XIF." in TEXT
    thin = c['TGF'] + c['XIF']
    assert (f"the largest such carry was {max(stretch['carry_share_largest'] for stretch in thin):.0%} of what the new month traded that day, and "
            f"{sum(stretch['carries_above_a_quarter'] for stretch in thin):,} of the {sum(stretch['carries_counted'] for stretch in thin):,} carries in those two "
            f"contracts were more than a quarter of it.") in TEXT


def test_the_downloader_command_in_the_readme_names_what_the_study_reads():
    from taifex_backtest.data import daily
    command = 'python -m taifex_backtest.data.daily TX MTX TGF XIF put_call usdtwd --from 2013-01 --to 2026-12 --folder data_cache'
    assert README.count(command) == 2 and len(study.RUNS) == 5
    assert set(command.split()[3:9]) == set(SUMMARY['data']['contracts']) | set(SUMMARY['data']['day_files']) == {'TX', 'MTX', 'TGF', 'XIF'} | set(daily.DAY_FILES)
    assert SUMMARY['data']['first_day'].startswith('2013-01') and SUMMARY['data']['last_day'].startswith('2026-12')
    assert f"`--until {SUMMARY['data']['last_day']}` ends the data on the day these results end on" in README
    assert (f"The study sets variants of the model side by side from the model's first prediction on ({day(SUMMARY['first_prediction'])}), so it needs "
            f"data that reach that day. With an earlier `--until` it stops once the files are read, before any run is made and before "
            f"anything is written, and says what it needs; `--quick` stops the same way, though it runs one variant only.") in TEXT
