"""
The study: what the strategy makes on the exchange's own prices, and how far that answer moves when things that
should not matter are changed.

    python -m taifex_backtest.study --folder data_cache --out results
    python -m taifex_backtest.study --quick          (one variant, a few seconds, nothing written)

It needs the daily files of TX, MTX, TGF and XIF in the folder, and the two day files (see `data/daily.py`). It writes:

    results/variants.csv      one row per run: way, period, variant, first day
    results/model.csv         how the model does against its own labels, per way and variant
    results/summary.json      the figures the README quotes
    results/tables.md         the README's tables, made from summary.json
    results/curves.csv        the longest period day by day: the range of all its runs, the contest's own, the index future
    results/equity.png        that range drawn (and equity-dark.png, the same picture for a dark page), when
                              matplotlib is installed

Three things here were chosen by nobody for a reason, and a result that means something should not depend on them:

    the month the training data starts in   it moves every six-month walk-forward window (`TRAIN_STARTS`)
    the random seeds of the model           (`SEED_SETS`)
    the day a run begins                    the rules write new positions no sooner than 10 and no later than 18
                                            trading days after the last ones, so two runs that begin a day apart
                                            can write theirs on different days all the way through
                                            (`FIRST_DAYS`: a period's own first trading day and the nine after it)

A variant is a training start with a set of seeds; the first variant is the contest's own (training from January
2015, its seeds). Every variant is run over every period from each of the first days.

Each is run five ways (`RUNS`): as the study has it; three times with one thing put back to how the contest's
backtest had it; and once with the labels of the days that end a span exactly unchanged turned the other way,
which on the real files is one day's label.
"""
import argparse
import hashlib
import json
import logging
import os
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .backtest.engine import BacktestEngine, Market, Prepared
from .backtest.evaluate import compute_max_drawdown, compute_sharpe_ratio
from .config import StrategyConfig
from .data.contracts import CONTRACT_SPECS
from .report import PUT_BACK, RUN_TITLES, THEMES, draw, tables     # the laying out of the results is in report.py
from .strategy.regime import forward_labels

logger = logging.getLogger(__name__)

# (first day, last day or None for the last day of data, label, what the period is)
PERIODS: List[Tuple[str, Optional[str], str, str]] = [
    ('2018-01-01', '2019-12-31', '2018-19', "before the model makes its first prediction: the rules without it (one round of the contest's tuning looked at these two years as well)"),
    ('2020-01-01', '2020-12-31', '2020', 'one of the three periods the settings were chosen on'),
    ('2021-01-01', '2021-12-31', '2021', 'a year the settings were not chosen on'),
    ('2022-01-01', '2022-12-31', '2022', 'one of the three periods the settings were chosen on'),
    ('2023-01-01', '2023-12-31', '2023', 'a year the settings were not chosen on'),
    ('2024-01-01', '2025-12-31', '2024-25', 'one of the three periods the settings were chosen on'),
    ('2026-01-01', '2026-06-25', '2026 to 25 Jun', 'the months before the contest version was committed, which the settings were not chosen on'),
    ('2026-06-26', None, 'since 26 Jun 2026', 'the days since the contest version was committed: no setting was chosen on them'),
    ('2020-01-01', None, '2020 to the end', 'from the start of 2020, when the model begins to predict, to the last day of the data'),
]
# The contest's own first, which is also the latest; each of the others moves every walk-forward window a month earlier.
TRAIN_STARTS = ['2015-01-01', '2014-12-01', '2014-11-01', '2014-10-01', '2014-09-01', '2014-08-01']
# A set is the three seeds of the boosted models and one for the decision tree. The tree's is carried along and
# written down, but on the real files it changes none of the model's answers (tried with three of them on three of
# these sets), so what differs between two sets is in effect the first three numbers.
SEED_SETS = [((42, 123, 7), 99)] + [((1000 * k + 1, 1000 * k + 2, 1000 * k + 3), 1000 * k + 4) for k in range(1, 10)]
# Every period is run from its own first trading day and from each of the trading days after it, this many in all.
# Ten covers the shortest wait the rules allow between two sets of positions.
FIRST_DAYS = 10

# The five ways each variant is run: what it is, and the settings that differ from the study's own.
RUNS: Dict[str, Tuple[str, dict]] = {
    'study': ('each contract on its own prices, 42 days between training and prediction, every input the files can feed', {}),
    'index_multiples': ('the same model and rules, with every contract priced as a multiple of the index future', {}),
    'no_gap': ('no days left out between training and prediction, so the labels reach into the days predicted', {'label_gap_days': 0}),
    'inputs_at_zero': ('the put/call ratio and the spread between contract months held at zero', {'inputs_left_out': ('put_call_ratio', 'term_structure_slope')}),
    'ties_count_as_up': ('a span that ends exactly where it began counts as "up" instead of "not up"', {'label_margin': -1e-9}),
}


class DataEndTooEarly(ValueError):
    """The data given end before the study has anything to set side by side. Its text is one sentence that says
    what the study needs; the command prints it and stops."""


def code_digest(root: Optional[Path] = None) -> str:
    """A fingerprint of this package's source files (or of the copy of them in `root`). It is written beside the
    results, so that results made by other code than the code they sit next to can be told apart. `report.py` is
    left out: it lays results out and makes none."""
    digest = hashlib.sha256()
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parent
    for path in sorted(root.rglob('*.py')):
        if path.relative_to(root).as_posix() == 'report.py':
            continue
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes().replace(b'\r\n', b'\n'))
    return digest.hexdigest()[:16]


def measure(records: pd.DataFrame, fills: List[dict], config: StrategyConfig) -> Dict[str, float]:
    """The figures of one backtest run. `trades` are orders filled at an open; `carries` are positions moved from
    one contract month into the next (two trades each, counted once). Both Sharpe ratios keep their full
    precision until the tables are printed. Rounding to four places first can change the second decimal."""
    equity = records['equity']
    index = records['index']
    orders = sum(1 for f in fills if f['kind'] == 'order')
    return {
        'days': int(len(records)),
        'sharpe': compute_sharpe_ratio(equity, config.risk_free_rate),
        'return': round(float(equity.iloc[-1] / config.initial_capital - 1), 6),
        'max_drawdown': round(compute_max_drawdown(equity), 6),
        'index_future': round(float(index.iloc[-1] / index.iloc[0] - 1), 6),
        'index_future_sharpe': compute_sharpe_ratio(index, config.risk_free_rate),
        'fees': round(float(records['fees'].iloc[-1]), 2),
        'trades': int(orders),
        'carries': int((len(fills) - orders) // 2),
        'contract_value_to_equity': round(float((records['notional'] / records['equity']).mean()), 4),
    }


def model_skill(prepared: Prepared, first_prediction: pd.Timestamp) -> Dict[str, float]:
    """How the probability the strategy reads does against the model's own labels, on the days that have both.

    The three shares of days are kept to six places, as a return is: a table gives them to a tenth of a per cent,
    and kept to four places, as they were, about one share in ten ended in a 5 there and was rounded a second time
    when printed (787 days right of 1,655 are 47.553%; kept as 0.4755 that printed as 47.5%)."""
    from sklearn.metrics import roc_auc_score
    probability = prepared.ml_probs
    labels = forward_labels(prepared.returns).reindex(probability.index)
    scored = probability.notna() & labels.notna() & (probability.index >= first_prediction)
    p, y = probability[scored], labels[scored]
    if len(y) == 0 or y.nunique() < 2:
        return {'days': int(len(y))}
    return {
        'days': int(len(y)),
        'first_day': p.index[0].strftime('%Y-%m-%d'), 'last_day': p.index[-1].strftime('%Y-%m-%d'),
        'share_labelled_up': round(float(y.mean()), 6),
        'accuracy': round(float(((p > 0.5).astype(float) == y).mean()), 6),
        # what is right more often on these days: always answering "up", or always answering "not up"
        'commoner_answer': round(float(max(y.mean(), 1 - y.mean())), 6),
        'auc': round(float(roc_auc_score(y, p)), 4),
    }


def spread(values: pd.Series) -> Dict[str, float]:
    """Keep the precision of the rows and of the midpoint when there are two middle rows."""
    return {'min': float(values.min()), 'median': float(values.median()), 'max': float(values.max())}


# What says which run a row is of; every other column of a row is a figure of that run.
NOT_FIGURES = ['run', 'period', 'train_start', 'seeds', 'tree_seed', 'start', 'first_day']


def different_runs(rows: pd.DataFrame) -> int:
    """How many of `rows` differ from one another in some figure. Two variants whose models lead the rules to the
    same decisions over a period make the same run of it, so that in some periods, the shortest above all, many of
    the rows are one run counted several times: "42 of 600 with a gain" there is fewer runs than it reads."""
    return int(len(rows.drop(columns=[c for c in NOT_FIGURES if c in rows.columns]).drop_duplicates()))


def index_multiples(market: Market, first: str) -> Optional[Market]:
    """`market` with every other contract priced as the multiple of the index future it stood at on the first trading
    day from `first`: the same level that day, and from then on the index future's moves and none of its own."""
    days = market.index_prices.index
    days = days[days >= pd.Timestamp(first)]
    if len(days) == 0:
        return None
    level = float(market.series[market.index_symbol]['settlement'].asof(days[0]))
    ratios = {s: float(t['settlement'].asof(days[0])) / level for s, t in market.series.items() if s != market.index_symbol}
    return market.as_index_multiples({s: r for s, r in ratios.items() if np.isfinite(r)})


def first_days(days: pd.DatetimeIndex, first: str, last: str, how_many: int = FIRST_DAYS) -> List[pd.Timestamp]:
    """The first `how_many` trading days from `first` on (fewer if the period ends sooner): the days a run of the
    period begins on."""
    inside = days[(days >= pd.Timestamp(first)) & (days <= pd.Timestamp(last))]
    return list(inside[:how_many])


def liquidity(market: Market, fills: pd.DataFrame, first: str, last: str) -> Dict[str, list]:
    """How the trades in `fills` stand to what each contract traded from `first` to `last`.

    Per contract a list of stretches, one for each size the contract had in those days (a contract cut to a tenth
    of its size trades ten times the number for the same money, so the two are not one figure). In each stretch:
    the middle number of contracts the month held traded in a day session; the share of its day's trading an order
    was; and, for a position carried into a new contract month, the share it was of what the new month traded on
    the day whose settlement the carry is booked at (the day before, when that month may hardly have traded yet).
    `fills` may hold the trades of many runs; a carry is two trades and is counted once."""
    out = {}
    start, end = pd.Timestamp(first), pd.Timestamp(last)
    for symbol, mine in fills.groupby('symbol'):
        series = market.series[symbol]
        volume = series['volume']
        new_month_the_day_before = series['next_volume'].shift(1)
        spec = CONTRACT_SPECS.get(symbol)
        cuts = [pd.Timestamp(day) for day, _ in spec.sizes[1:] if start < pd.Timestamp(day) <= end] if spec else []
        edges = [start] + cuts + [end + pd.Timedelta(days=1)]
        stretches = []
        for begin, stop in zip(edges[:-1], edges[1:]):
            window = volume[(volume.index >= begin) & (volume.index < stop)]
            if window.empty:
                continue
            here = mine[(mine['date'] >= begin) & (mine['date'] < stop)]
            orders = here[here['kind'] == 'order']
            carries = here[(here['kind'] == 'carry') & (here['contracts'] > 0)]      # one of a carry's two trades
            that_day = volume.reindex(orders['date']).to_numpy(dtype=float)
            order_share = orders['contracts'].abs().to_numpy(dtype=float) / np.where(that_day > 0, that_day, np.nan)
            before = new_month_the_day_before.reindex(carries['date']).to_numpy(dtype=float)
            carry_share = carries['contracts'].abs().to_numpy(dtype=float) / np.where(before > 0, before, np.nan)
            middle = lambda values: round(float(np.nanmedian(values)), 4) if np.isfinite(values).any() else None
            largest = lambda values: round(float(np.nanmax(values)), 4) if np.isfinite(values).any() else None
            stretches.append({
                'first_day': window.index[0].strftime('%Y-%m-%d'), 'last_day': window.index[-1].strftime('%Y-%m-%d'),
                'point_value': spec.multiplier_on(window.index[0]) if spec else None,
                'contracts_a_day_median': round(float(window.median()), 1),
                'orders_counted': int(len(orders)),
                'share_of_the_day_median': middle(order_share), 'share_of_the_day_largest': largest(order_share),
                'carries_counted': int(len(carries)),
                'carry_share_median': middle(carry_share), 'carry_share_largest': largest(carry_share),
                'carries_above_a_quarter': int(np.nansum(carry_share > 0.25)),
                'carries_with_no_trading_to_set_against': int((~np.isfinite(carry_share)).sum()),
            })
        out[symbol] = stretches
    return out


def _what_the_study_needs(prepared: Prepared, cfg: StrategyConfig, train_start: str, last_day: str) -> str:
    """The sentence for data that end before the first variant's first prediction."""
    years = cfg.walk_forward_initial_years
    opens = prepared.classifier.first_window_from
    if opens is None or prepared.features.empty:
        return (f"The study needs data up to the first variant's first prediction, and trained from {train_start} that "
                f"variant has no day with inputs in data that end on {last_day}.")
    first = prepared.features.index[0]
    anniversary = first + pd.DateOffset(years=years)
    timing = f"{years} years after {first:%Y-%m-%d}, its first day with inputs"
    if opens < anniversary:
        timing = (f"the Friday before {anniversary:%Y-%m-%d}, which is {years} years after "
                  f"its first day with inputs on {first:%Y-%m-%d}")
    return (f"The study needs data up to the first variant's first prediction, which comes no earlier than {opens:%Y-%m-%d} "
            f"({timing}); the data given end on {last_day}.")


def one_variant(market: Market, base: StrategyConfig, train_start: str, seeds: Sequence[int], tree_seed: int,
                periods: Sequence[Tuple[str, str, str, str]], runs: Sequence[str], last_day: str,
                first_prediction: Optional[pd.Timestamp], how_many: int, longest: str, flats: dict) -> dict:
    """Everything one variant gives: a row for every way, period and first day; the model's skill for every way that
    trains one; and, for the study's way over the longest period, each run's equity and trades.

    `first_prediction` is the day from which every variant predicts. The first variant is handed None and finds it
    (its own first window; `DataEndTooEarly` when the data end before that); every other variant is handed that
    day and has no prediction before it."""
    variant = {'train_start': train_start, 'seeds': ' '.join(str(s) for s in seeds), 'tree_seed': tree_seed}
    days = market.index_prices.index
    rows, skills, curves, traded = [], [], {}, []
    for name in [r for r in runs if r != 'index_multiples']:
        cfg = replace(base, xgb_seeds=tuple(seeds), tree_seed=tree_seed, **RUNS[name][1])
        engine = BacktestEngine(cfg)
        prepared = engine.prepare(market, train_start=train_start, end_date=last_day)
        # Every variant's predictions begin on the same day, the first variant's first: a variant that trains from an
        # earlier month would otherwise have a model for months in which the others have none.
        opened = prepared.classifier.window_dates[0] if prepared.classifier.window_dates else None
        if first_prediction is None:          # this is the first variant: the others are handed the day found here
            if opened is None:
                # Data that end before its first window leave it no prediction, while a variant that trains from an
                # earlier month may have one already. Run on, each of those would keep the predictions of its own
                # windows, and a period would come out otherwise than on longer files. So nothing is run.
                raise DataEndTooEarly(_what_the_study_needs(prepared, cfg, train_start, last_day))
            first_prediction = opened
        if opened is None or opened > first_prediction:
            raise ValueError(f'training from {train_start} predicts later than the first variant does: put the latest start first')
        prepared.ml_probs = prepared.ml_probs.where(prepared.ml_probs.index >= first_prediction)
        predicts_from = prepared.ml_probs.first_valid_index().strftime('%Y-%m-%d')   # the same day in every row
        skills.append({'run': name, **variant, 'predicts_from': predicts_from, **model_skill(prepared, first_prediction)})
        ways = [name] + (['index_multiples'] if name == 'study' and 'index_multiples' in runs else [])
        for way in ways:
            for first, last, label, _ in periods:
                for number, day in enumerate(first_days(days, first, last, how_many)):
                    begins = day.strftime('%Y-%m-%d')
                    if way == name:
                        on = market
                    else:
                        if begins not in flats:
                            flats[begins] = index_multiples(market, begins)
                        on = flats[begins]
                    if on is None:
                        continue
                    records = engine.run(on, start_date=begins, end_date=last, train_start=train_start, prepared=prepared)
                    if records is None or len(records) < 2:
                        continue
                    rows.append({'run': way, 'period': label, **variant, 'start': number, 'first_day': records.index[0].strftime('%Y-%m-%d'),
                                 **measure(records, engine.fills, cfg)})
                    if way == 'study' and label == longest:
                        curves[(train_start, variant['seeds'], number)] = records[['equity', 'index']]
                        traded.extend({'date': f['date'], 'symbol': f['symbol'], 'kind': f['kind'], 'contracts': f['contracts']} for f in engine.fills)
    return {'rows': rows, 'skills': skills, 'curves': curves, 'traded': traded, 'first_prediction': first_prediction}


_IN_THIS_PROCESS: dict = {}     # the market a worker process has read, and the index-multiples markets made from it


def _variant_in_a_worker(task: tuple) -> dict:
    """`one_variant` in a process of its own. The market is read from its folder once per process."""
    folder, index_symbol, symbols, arguments = task
    key = (str(folder), index_symbol, tuple(symbols))
    if key not in _IN_THIS_PROCESS:
        logging.getLogger('taifex_backtest').setLevel(logging.WARNING)
        _IN_THIS_PROCESS.clear()
        _IN_THIS_PROCESS[key] = (Market.from_folder(Path(folder), symbols, index_symbol), {})
    market, flats = _IN_THIS_PROCESS[key]
    return one_variant(market, *arguments, flats)


def envelope(curves: Dict[tuple, pd.DataFrame], capital: float, first_key: tuple) -> pd.DataFrame:
    """The longest period day by day, as a multiple of what each run began with: the lowest, the quarter marks, the
    middle and the highest of all the runs; the first variant from the period's own first day; and the index future
    from that day. A run that begins a few days later stands at 1 until it does."""
    own = curves[first_key]
    dates = own.index
    every = pd.DataFrame({key: (c['equity'] / capital).reindex(dates) for key, c in curves.items()})
    every = every.ffill().fillna(1.0)
    out = pd.DataFrame(index=dates.rename('date'))
    out['lowest'] = every.min(axis=1)
    out['lower_quarter'] = every.quantile(0.25, axis=1)
    out['middle'] = every.median(axis=1)
    out['upper_quarter'] = every.quantile(0.75, axis=1)
    out['highest'] = every.max(axis=1)
    out['contest'] = own['equity'] / capital
    out['index_future'] = own['index'] / own['index'].iloc[0]
    out.attrs['runs'] = int(every.shape[1])
    return out.round(5)


def run(
    market: Market,
    out: Optional[Path],
    periods: Sequence[Tuple[str, Optional[str], str, str]] = PERIODS,
    train_starts: Sequence[str] = TRAIN_STARTS,
    seed_sets: Sequence[Tuple[Tuple[int, int, int], int]] = SEED_SETS,
    config: Optional[StrategyConfig] = None,
    runs: Sequence[str] = tuple(RUNS),
    how_many_first_days: int = FIRST_DAYS,
    until: Optional[str] = None,
    workers: int = 1,
    folder: Optional[Path] = None,
) -> dict:
    """Run every variant every way over every period from every first day, write the files into `out` (unless it is
    None), and return the summary. The first of `train_starts` must be the latest: every variant's predictions begin
    where its do. `until` ends the data on that day (the files may run on past it). Data that end before the first
    variant's first prediction, or before the first day in the files, stop the run with `DataEndTooEarly` before
    anything is written. With `workers` above 1 and the `folder` the market was read from, the variants after the
    first are run in that many processes; the figures are the same either way."""
    base = config or StrategyConfig()
    made_by = code_digest()        # taken before the first run, not after the last: the code as it was when the runs began
    days = market.index_prices.index
    if until is not None:
        days = days[days <= pd.Timestamp(until)]
        if len(days) == 0:
            raise DataEndTooEarly(f"The study needs a day to run on, and the data are to end on {pd.Timestamp(until):%Y-%m-%d}, "
                                  f"before the first day in the files ({market.index_prices.index[0]:%Y-%m-%d}).")
    last_day = days[-1].strftime('%Y-%m-%d')
    # A fixed end can also lie beyond the cutoff. Use the same limit for choosing starts, running the
    # backtest, picking the longest period and describing each period in the results.
    periods = [(first, min(last or last_day, last_day), label, what) for first, last, label, what in periods]
    longest_start, longest_end, longest, _ = max(periods, key=lambda p: (pd.Timestamp(p[1]) - pd.Timestamp(p[0])).days)
    name_of = lambda seeds: ' '.join(str(s) for s in seeds)
    todo = [(train_start, seeds, tree_seed) for train_start in train_starts for seeds, tree_seed in seed_sets]
    arguments = lambda v, first_prediction: (base, v[0], v[1], v[2], tuple(periods), tuple(runs), last_day, first_prediction, how_many_first_days, longest)

    flats: dict = {}
    made = [one_variant(market, *arguments(todo[0], None), flats)]
    first_prediction = made[0]['first_prediction']
    logger.info(f'training from {todo[0][0]}, seeds {name_of(todo[0][1])}: done')
    if workers > 1 and folder is not None and len(todo) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        tasks = [(str(folder), market.index_symbol, sorted(market.series), arguments(v, first_prediction)) for v in todo[1:]]
        # Every process is started afresh ("spawn"), on every system. Linux would otherwise make each one a copy of
        # this process ("fork"), and a copy made after the model's library has started its threads waits for ever
        # at its first fit: the study then stood still after its first variant. macOS starts them afresh by itself.
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            for v, result in zip(todo[1:], pool.map(_variant_in_a_worker, tasks)):       # in the order they were handed out
                made.append(result)
                logger.info(f'training from {v[0]}, seeds {name_of(v[1])}: done')
    else:
        for v in todo[1:]:
            made.append(one_variant(market, *arguments(v, first_prediction), flats))
            logger.info(f'training from {v[0]}, seeds {name_of(v[1])}: done')

    rows = [row for result in made for row in result['rows']]
    skills = [row for result in made for row in result['skills']]
    curves = {key: curve for result in made for key, curve in result['curves'].items()}
    traded = [fill for result in made for fill in result['traded']]
    variants = pd.DataFrame(rows)
    skill = pd.DataFrame(skills)
    first_key = (train_starts[0], name_of(seed_sets[0][0]))
    is_first = lambda frame: (frame['train_start'] == first_key[0]) & (frame['seeds'] == first_key[1])

    summary = {
        'code': made_by,
        'data': {
            'first_day': market.index_prices.index[0].strftime('%Y-%m-%d'), 'last_day': last_day,
            'contracts': sorted(market.series), 'day_files': sorted(market.extra),
        },
        'variants': {'train_starts': list(train_starts), 'seed_sets': len(seed_sets), 'count': len(train_starts) * len(seed_sets),
                     'first_days': how_many_first_days},
        'first_prediction': first_prediction.strftime('%Y-%m-%d') if first_prediction is not None else None,
        'runs': {name: RUNS[name][0] for name in runs},
        'periods': {},
        'model': {},
        'liquidity': {},
        'ties': {},
    }
    if traded:
        summary['liquidity'] = {'period': longest, 'contracts': liquidity(market, pd.DataFrame(traded), longest_start, longest_end)}
    if 'ties_count_as_up' in runs and len(variants):
        returns = BacktestEngine(base).feature_engineer.compute_returns(market.index_prices[market.index_prices.index <= pd.Timestamp(last_day)])
        as_set_all, turned_all = forward_labels(returns, base.label_margin), forward_labels(returns, RUNS['ties_count_as_up'][1]['label_margin'])
        since = lambda start: as_set_all.index >= pd.Timestamp(start)
        differ = as_set_all.index[since(min(train_starts)) & as_set_all.notna() & (as_set_all != turned_all)]
        summary['ties'] = {
            # the days the first variant has a label for, and the days any variant has one for
            'labelled_days': int((as_set_all.notna() & since(train_starts[0])).sum()),
            'labelled_days_from_the_earliest_start': int((as_set_all.notna() & since(min(train_starts))).sum()),
            'days_whose_label_turns': [d.strftime('%Y-%m-%d') for d in differ], 'periods': {},
        }
        keys = ['period', 'train_start', 'seeds', 'start']
        side = variants[variants['run'] == 'study'].merge(variants[variants['run'] == 'ties_count_as_up'], on=keys, suffixes=('', '_turned'))
        for label, mine in side.groupby('period', sort=False):
            moved = (mine['return_turned'] - mine['return']).abs()
            most = mine.loc[moved.idxmax()]
            summary['ties']['periods'][label] = {
                'runs_with_another_return': int((moved > 0).sum()), 'runs': int(len(mine)),
                'largest_change': {'train_start': most['train_start'], 'seeds': most['seeds'], 'first_day': most['first_day'], 'return': float(most['return']),
                                   'return_turned': float(most['return_turned']), 'sharpe': float(most['sharpe']), 'sharpe_turned': float(most['sharpe_turned'])},
            }
    not_figures = NOT_FIGURES
    counts = lambda frame: {'runs_with_a_gain': int((frame['return'] > 0).sum()),
                            'runs_ahead_of_the_index_future': int((frame['return'] > frame['index_future']).sum()), 'runs': int(len(frame))}
    for first, last, label, what in periods:
        entry = {'what': what, 'first_day': first, 'last_day': last, 'runs': {}}
        for name in runs:
            mine = variants[(variants['period'] == label) & (variants['run'] == name)] if len(variants) else variants
            if len(mine) == 0:
                continue
            contest = mine[is_first(mine)]                                   # the contest's own settings, from each first day
            own = contest[contest['start'] == 0].iloc[0]                     # ... and from the period's own first day
            from_its_first_day = mine[mine['start'] == 0]
            entry['runs'][name] = {
                'first_variant': own.drop(not_figures).to_dict(),
                'contest_settings': {'sharpe': spread(contest['sharpe']), 'return': spread(contest['return']), 'max_drawdown': spread(contest['max_drawdown']),
                                     **counts(contest)},
                'sharpe': spread(mine['sharpe']), 'return': spread(mine['return']), 'max_drawdown': spread(mine['max_drawdown']),
                # how far each of the three things moves the figure by itself, the other two as the contest had them
                'sharpe_over_the_seeds_alone': spread(from_its_first_day[from_its_first_day['train_start'] == first_key[0]]['sharpe']),
                'sharpe_over_the_starts_alone': spread(from_its_first_day[from_its_first_day['seeds'] == first_key[1]]['sharpe']),
                'sharpe_over_the_first_days_alone': spread(contest['sharpe']),
                'by_first_day': [{'first_day': group['first_day'].iloc[0], 'sharpe': spread(group['sharpe']), **counts(group)}
                                 for _, group in mine.groupby('start', sort=True)],
                **counts(mine), 'different_runs': different_runs(mine),
            }
        if entry['runs']:
            summary['periods'][label] = entry
    for name in runs:
        mine = skill[skill['run'] == name] if len(skill) else skill
        if len(mine) and 'accuracy' in mine:
            summary['model'][name] = {
                'first_variant': mine[is_first(mine)].iloc[0].drop(['run', 'train_start', 'seeds', 'tree_seed', 'predicts_from']).to_dict(),
                'accuracy': spread(mine['accuracy']), 'auc': spread(mine['auc']), 'commoner_answer': spread(mine['commoner_answer']),
            }
    band = envelope(curves, base.initial_capital, first_key + (0,)) if curves and first_key + (0,) in curves else None
    if band is not None:
        last_row = band.iloc[-1]
        summary['curves'] = {'period': longest, 'runs': band.attrs['runs'], 'first_day': band.index[0].strftime('%Y-%m-%d'), 'last_day': band.index[-1].strftime('%Y-%m-%d'),
                             'ends': {name: float(last_row[name]) for name in band.columns}}

    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        variants.to_csv(out / 'variants.csv', index=False)
        skill.to_csv(out / 'model.csv', index=False)
        (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
        (out / 'tables.md').write_text(tables(summary))
        if band is not None:
            band.to_csv(out / 'curves.csv')
            draw(band, out / 'equity.png', theme='light')
            draw(band, out / 'equity-dark.png', theme='dark')
    return summary


def _until_date(text: str) -> str:
    """Accept only calendar dates in the advertised format, before loading any files."""
    try:
        if date.fromisoformat(text).isoformat() != text:  # exclude compact dates and ISO week dates
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError('expected a valid date in YYYY-MM-DD format') from None
    return text


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Run the study on the daily files in a folder and write its results.')
    parser.add_argument('--folder', default='data_cache', help='where the daily files are (default: data_cache)')
    parser.add_argument('--out', default='results', help='where the results go (default: results)')
    parser.add_argument('--until', type=_until_date, metavar='YYYY-MM-DD', help="the last day of data to use (default: the last day in the files); with it a run can be made again as it was after more has been downloaded. It has to reach the first variant's first prediction")
    parser.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)), help='processes to run the variants in (default: up to 8); the figures do not depend on it')
    parser.add_argument('--quick', action='store_true', help="the contest's own variant only, the study's way only; prints its table and writes nothing")
    parser.add_argument('--tables', action='store_true', help='write tables.md and the charts again from the summary.json and curves.csv that are there; runs nothing and reads no prices')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    logging.getLogger('taifex_backtest').setLevel(logging.WARNING)
    logger.setLevel(logging.INFO)
    if args.tables:
        out = Path(args.out)
        summary = json.loads((out / 'summary.json').read_text())
        (out / 'tables.md').write_text(tables(summary))
        if (out / 'curves.csv').exists():
            band = pd.read_csv(out / 'curves.csv', index_col='date', parse_dates=['date'])
            band.attrs['runs'] = summary.get('curves', {}).get('runs', 0)
            draw(band, out / 'equity.png', theme='light')
            draw(band, out / 'equity-dark.png', theme='dark')
        print((out / 'tables.md').read_text())
        return
    market = Market.from_folder(Path(args.folder), list(StrategyConfig().legs.values()))
    try:
        if args.quick:
            summary = run(market, None, train_starts=TRAIN_STARTS[:1], seed_sets=SEED_SETS[:1], runs=('study',), until=args.until)
            print(tables(summary).split('\n\n')[0])
            return
        run(market, Path(args.out), until=args.until, workers=args.workers, folder=Path(args.folder))
    except DataEndTooEarly as too_early:
        raise SystemExit(str(too_early))          # one sentence that says what is needed, and nothing written
    print((Path(args.out) / 'tables.md').read_text())


if __name__ == '__main__':
    main()
