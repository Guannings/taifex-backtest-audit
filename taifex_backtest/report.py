"""
The study's results laid out: the README's tables, and the chart.

Nothing here makes a figure; it only arranges the ones `study.run` returns. That is why this file is left out of the
fingerprint of the code that is stored beside the results: a change of wording here does not make them stale.
"""
import logging
from pathlib import Path
from typing import Dict, Iterable

import pandas as pd

logger = logging.getLogger(__name__)

# The ways that put something back as the contest's backtest had it (one table). The remaining way, which turns
# the label of a day that ended a span exactly unchanged, shows how far one label moves a run (another table).
PUT_BACK = ('index_multiples', 'no_gap', 'inputs_at_zero')
RUN_TITLES = {
    'study': 'The study',
    'index_multiples': 'Every contract a multiple of the index',
    'no_gap': 'No gap before prediction',
    'inputs_at_zero': 'Two inputs at zero',
    'ties_count_as_up': 'Unchanged counts as up',
}


def two(value: float) -> str:
    """A figure to two places, without the minus sign a tiny negative number would leave on a zero."""
    text = f'{value:.2f}'
    return '0.00' if text == '-0.00' else text


def pct(value: float) -> str:
    """A share as a signed percentage to one place."""
    text = f'{value:+.1%}'
    return '0.0%' if text in ('-0.0%', '+0.0%') else text


# The periods whose runs are also shown first day by first day (those there are of them).
BY_FIRST_DAY = ('2020', '2020 to the end')


def _count_label(counts: Iterable[int], unit: str) -> str:
    """A cutoff can leave some periods with fewer starts than others."""
    distinct = set(counts)
    most = max(distinct, default=0)
    prefix = 'up to ' if len(distinct) > 1 else ''
    return f"{prefix}{most} {unit}{'' if most == 1 else 's'}"


def tables(summary: dict) -> str:
    """The README's tables, written from the summary so that the two cannot drift apart."""
    share = lambda v: f'{v:.1%}'
    three = lambda s, f: f"{f(s['min'])} / {f(s['median'])} / {f(s['max'])}"
    variants = summary['variants']['count']
    periods = {label: p for label, p in summary['periods'].items() if 'study' in p['runs']}
    studies = [p['runs']['study'] for p in periods.values()]
    days = _count_label((s['contest_settings']['runs'] for s in studies), 'first day')
    counts = {s['runs'] for s in studies}
    every = _count_label(counts, 'run')
    different = "Distinct runs"
    if len(counts) == 1 and max(counts) > 1:
        different = f"Runs among the {max(counts)} that differ from one another"

    lines = [
        '<!-- contest settings -->',
        f"| Period | Trading days | Sharpe: lowest / middle / highest of {days} | Return: lowest / middle / highest | Deepest drawdown | With a gain | Index future, held and rolled: return | Its Sharpe |",
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for label, p in periods.items():
        c, own = p['runs']['study']['contest_settings'], p['runs']['study']['first_variant']
        lines.append(f"| {label} | {own['days']} | {three(c['sharpe'], two)} | {three(c['return'], pct)} | {pct(c['max_drawdown']['min'])} | "
                     f"{c['runs_with_a_gain']} of {c['runs']} | {pct(own['index_future'])} | {two(own['index_future_sharpe'])} |")

    lines += [
        '',
        '<!-- all runs -->',
        f'| Period | Sharpe: lowest / middle / highest of {every} | Return: lowest / middle / highest | With a gain | Ahead of the index future | {different} |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for label, p in periods.items():
        s = p['runs']['study']
        lines.append(f"| {label} | {three(s['sharpe'], two)} | {three(s['return'], pct)} | {s['runs_with_a_gain']} of {s['runs']} | {s['runs_ahead_of_the_index_future']} of {s['runs']} | "
                     f"{s.get('different_runs', '')} |")

    for label in [l for l in BY_FIRST_DAY if l in periods] or list(periods)[:1]:
        lines += [
            '',
            f'<!-- by first day: {label} -->',
            f'| {label}: the run begins on | Sharpe: lowest / middle / highest of {variants} variants | With a gain | Ahead of the index future |',
            '|---|---:|---:|---:|',
        ]
        for day in periods[label]['runs']['study']['by_first_day']:
            lines.append(f"| {day['first_day']} | {three(day['sharpe'], two)} | {day['runs_with_a_gain']} of {day['runs']} | {day['runs_ahead_of_the_index_future']} of {day['runs']} |")

    if periods:
        longest = summary.get('curves', {}).get('period') or list(periods)[-1]
        longest = longest if longest in periods else list(periods)[-1]
        s = periods[longest]['runs']['study']
        seeds = summary['variants']['seed_sets']
        starts = len(summary['variants']['train_starts'])
        both = lambda spread_: f"{two(spread_['min'])} / {two(spread_['max'])}"
        lines += [
            '',
            '<!-- one thing alone -->',
            f'| {longest}: what is varied, the other two as the contest had them | Runs | Sharpe: lowest / highest |',
            '|---|---:|---:|',
            f"| The seeds of the model | {seeds} | {both(s['sharpe_over_the_seeds_alone'])} |",
            f"| The month the training data starts in | {starts} | {both(s['sharpe_over_the_starts_alone'])} |",
            f"| The day the run begins | {s['contest_settings']['runs']} | {both(s['sharpe_over_the_first_days_alone'])} |",
        ]

    others = [name for name in summary['runs'] if name in PUT_BACK]
    if others:
        lines += [
            '',
            '<!-- one thing put back at a time -->',
            '| Period | ' + ' | '.join(RUN_TITLES[name] for name in ['study'] + others) + ' |',
            '|---|' + '---:|' * (len(others) + 1),
        ]
        for label, p in periods.items():
            cells = [three(p['runs'][name]['sharpe'], two) if name in p['runs'] else '' for name in ['study'] + others]
            lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    if summary['model']:
        lines += [
            '',
            '<!-- model -->',
            '| Run | Days scored | Right about the label: lowest / middle / highest | Always giving the commoner answer would be right | AUC: lowest / middle / highest |',
            '|---|---:|---:|---:|---:|',
        ]
        for name, m in summary['model'].items():
            if name != 'study' and name not in PUT_BACK:
                continue
            lines.append(f"| {RUN_TITLES[name]} | {m['first_variant']['days']} | {three(m['accuracy'], share)} | {share(m['commoner_answer']['median'])} | {three(m['auc'], two)} |")
    if summary.get('ties', {}).get('periods'):
        lines += [
            '',
            '<!-- one label -->',
            '| Period | Sharpe as labelled: lowest / middle / highest | With the label turned | Runs that come out differently | The one that moves most: return |',
            '|---|---:|---:|---:|---:|',
        ]
        for label, p in periods.items():
            if 'ties_count_as_up' in p['runs'] and label in summary['ties']['periods']:
                t = summary['ties']['periods'][label]
                c = t['largest_change']
                # with no run that comes out differently there is none that moves most (the first row was shown, "+1.4% to +1.4%")
                most = f"{pct(c['return'])} to {pct(c['return_turned'])}" if t['runs_with_another_return'] else 'none moves'
                lines.append(f"| {label} | {three(p['runs']['study']['sharpe'], two)} | {three(p['runs']['ties_count_as_up']['sharpe'], two)} | "
                             f"{t['runs_with_another_return']} of {t['runs']} | {most} |")
    return '\n'.join(lines) + '\n'


# The chart's colours, for a light page and for a dark one: two series colours that stay apart for colour-blind
# readers on either surface, and greys for everything that is not data.
THEMES = {
    'light': dict(surface='#fcfcfb', ink='#0b0b0b', secondary='#52514e', muted='#898781', grid='#e1e0d9', axis='#c3c2b7', first='#2a78d6', held='#eb6834'),
    'dark': dict(surface='#1a1a19', ink='#f0efec', secondary='#c3c2b7', muted='#898781', grid='#2c2c2a', axis='#383835', first='#3987e5', held='#d95926'),
}


def draw(band: pd.DataFrame, path: Path, theme: str = 'light') -> bool:
    """What NT$1 became over the longest period, on a logarithmic scale: the range of all the runs as a grey band
    (the middle half of them darker, and as a thin line the middle of them day by day, which is no one run), the contest's own variant from the period's first
    day, and the index future held and rolled. `band` is the table `study.envelope` makes (and `curves.csv` keeps).
    Returns False, and draws nothing, when matplotlib is not installed."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from matplotlib.ticker import NullLocator
    except ImportError:
        logger.info('matplotlib is not installed: no chart')
        return False
    c = THEMES[theme]
    own, held = band['contest'], band['index_future']
    runs = band.attrs.get('runs', 0)

    fig, ax = plt.subplots(figsize=(9, 4.9), dpi=160)
    fig.patch.set_facecolor(c['surface'])
    ax.set_facecolor(c['surface'])
    ax.fill_between(band.index, band['lowest'], band['highest'], color=c['muted'], alpha=0.16, linewidth=0, zorder=1)
    ax.fill_between(band.index, band['lower_quarter'], band['upper_quarter'], color=c['muted'], alpha=0.26, linewidth=0, zorder=1)
    ax.plot(band.index, band['middle'], color=c['muted'], linewidth=1, alpha=0.9, solid_capstyle='round', zorder=2)
    import math
    for name, away in (('lowest', -1), ('highest', 1)):
        # the two ends of the band, each moved off a line's end label when it would sit on it
        end = float(band[name].iloc[-1])
        crowded = any(abs(math.log(end) - math.log(float(line.iloc[-1]))) < 0.07 for line in (own, held))
        ax.annotate(f'{end:.2f}', (band.index[-1], end), xytext=(10, 11 * away if crowded else 0), textcoords='offset points', color=c['muted'], fontsize=8.5, va='center')
    for line, colour, order in ((held, c['held'], 3), (own, c['first'], 4)):
        ax.plot(line.index, line, color=colour, linewidth=2, solid_capstyle='round', solid_joinstyle='round', zorder=order)
        ax.plot([line.index[-1]], [line.iloc[-1]], marker='o', markersize=8, markerfacecolor=colour, markeredgecolor=c['surface'], markeredgewidth=2, zorder=5, clip_on=False)
        ax.annotate(f'{line.iloc[-1]:.2f}', (line.index[-1], line.iloc[-1]), xytext=(10, 0), textcoords='offset points', color=c['secondary'], fontsize=9, va='center')

    ax.set_yscale('log')
    low = min(band['lowest'].min(), held.min())
    high = max(band['highest'].max(), held.max())
    ticks = [t for t in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16) if low * 0.9 <= t <= high * 1.1] or [1]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f'{t:g}' for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(min(low * 0.93, 0.97), max(high * 1.07, 1.03))
    ax.grid(axis='y', color=c['grid'], linewidth=0.8)
    ax.axhline(1.0, color=c['axis'], linewidth=1, zorder=1)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(c['axis'])
    ax.tick_params(colors=c['muted'], labelsize=9, length=0)
    ax.margins(x=0.01)

    fig.text(0.055, 0.945, f'What NT$1 became, {band.index[0]:%B %Y} to {band.index[-1]:%B %Y}', color=c['ink'], fontsize=12.5, fontweight='semibold', ha='left', va='center')
    handles = [
        Line2D([], [], color=c['first'], linewidth=2, label="the contest's own variant"),
        Patch(facecolor=c['muted'], alpha=0.3, linewidth=0, label=f'all {runs} runs, lowest to highest (middle half darker)' if runs else 'all runs, lowest to highest (middle half darker)'),
        Line2D([], [], color=c['held'], linewidth=2, label='the index future, held and rolled'),
    ]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(0.045, 0.875), ncol=len(handles), frameon=False, fontsize=9, labelcolor=c['secondary'], handlelength=1.6, columnspacing=1.8)
    fig.text(0.955, 0.945, 'logarithmic scale', color=c['muted'], fontsize=8.5, ha='right', va='center')
    fig.subplots_adjust(left=0.055, right=0.93, top=0.82, bottom=0.08)
    fig.savefig(path, facecolor=c['surface'])
    plt.close(fig)
    return True
