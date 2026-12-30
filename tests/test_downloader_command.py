"""The downloader as it is called from the command line, and which column of the exchange's file becomes which.

Nothing is fetched: where the command would ask the exchange, a stand-in hands back rows written here.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from invented import HEADING, day_files, day_values, exchange_files, market
from taifex_backtest.data import daily


def served(monkeypatch):
    """Put a stand-in where `main` would call `download`: the real `download`, with invented files for answers and
    no pause between requests. Returns the list the requests are noted in."""
    asked = []
    prices = market(days=420, seed=1, start='2024-01-01')
    futures = exchange_files(prices, 'TX')
    ratios = day_files(day_values(prices.index, 'put_call'), 'put_call')
    real = daily.download

    def fetch(code, year, month):
        asked.append((code, year, month))
        return (ratios if code == 'put_call' else futures)[f'{year}-{month:02d}']

    monkeypatch.setattr(daily, 'download', lambda codes, first, last, folder: real(codes, first, last, folder, fetch=fetch, pause=0))
    return asked


def test_the_command_fetches_every_month_from_the_first_to_the_last_for_every_code_named(tmp_path, monkeypatch, capsys):
    asked = served(monkeypatch)
    folder = tmp_path / 'kept'
    daily.main(['TX', 'put_call', '--from', '2024-11', '--to', '2025-02', '--folder', str(folder)])
    months = [(2024, 11), (2024, 12), (2025, 1), (2025, 2)]
    assert asked == [('TX', y, m) for y, m in months] + [('put_call', y, m) for y, m in months], 'in order, oldest month first, one code after the other'
    for code in ('TX', 'put_call'):
        assert sorted(p.name for p in (folder / 'raw' / code).iterdir()) == ['2024-11.csv', '2024-12.csv', '2025-01.csv', '2025-02.csv']
    assert capsys.readouterr().out.strip().endswith(f'8 files fetched into {folder}/raw')
    table = daily.load('TX', folder)
    assert table['date'].min() == pd.Timestamp('2024-11-01') and table['date'].max() == pd.Timestamp('2025-02-28'), 'and what was kept reads back as those four months'

    asked.clear()
    daily.main(['TX', '--from', '2025-03', '--to', '2025-03', '--folder', str(folder)])
    assert asked == [('TX', 2025, 3)], 'one month when the first is the last'
    asked.clear()
    daily.main(['TX', '--from', '2025-02', '--to', '2024-11', '--folder', str(folder)])
    assert asked == [], 'and none when the last comes before the first'


def test_the_command_the_readme_gives_asks_for_six_files_a_month_over_fourteen_years(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(daily, 'download', lambda codes, first, last, folder: calls.append((list(codes), first, last, folder)) or [])
    daily.main('TX MTX TGF XIF put_call usdtwd --from 2013-01 --to 2026-12 --folder data_cache'.split())
    assert calls == [(['TX', 'MTX', 'TGF', 'XIF', 'put_call', 'usdtwd'], '2013-01', '2026-12', Path('data_cache'))]
    months = daily.months_between('2013-01', '2026-12')
    assert len(months) == 168 and str(months[0]) == '2013-01' and str(months[-1]) == '2026-12' and 6 * len(months) == 1008, 'about a thousand requests'
    assert [str(m) for m in daily.months_between('2024-11', '2025-02')] == ['2024-11', '2024-12', '2025-01', '2025-02']
    assert daily.months_between('2025-02', '2024-11') == []

    calls.clear()
    daily.main(['MTX', '--from', '2025-01', '--to', '2025-01'])
    assert calls == [(['MTX'], '2025-01', '2025-01', Path('data_cache'))], 'kept in data_cache unless another folder is named'
    for incomplete in (['TX', '--from', '2025-01'], ['TX', '--to', '2025-01'], ['--from', '2025-01', '--to', '2025-02']):
        with pytest.raises(SystemExit) as stopped:
            daily.main(incomplete)
        assert stopped.value.code == 2, incomplete
    assert len(calls) == 1, 'a command with a part missing fetches nothing'
    capsys.readouterr()


def rows_with_their_own_figures():
    """A month and a half of an invented index future as the exchange serves it, in which every row has a volume and
    an open interest of its own: 1000, 2000, 3000 contracts for the nearest, the next and the third month, plus the
    number of the day; and fifty times that left open."""
    days = pd.bdate_range('2024-01-02', '2024-02-16')
    months = ['202401', '202402', '202403', '202404']
    last_day = {'202401': pd.Timestamp('2024-01-17'), '202402': pd.Timestamp('2024-02-21'), '202403': pd.Timestamp('2024-03-20'), '202404': pd.Timestamp('2024-04-17')}
    lines, figures = [HEADING], {}
    for i, day in enumerate(days):
        price = 17000.0 + 10 * i
        listed = [m for m in months if last_day[m] >= day][:3]
        for k, month in enumerate(listed):
            volume, left_open = 1000 * (k + 1) + i, 50 * (1000 * (k + 1) + i)
            figures[(day, month)] = (volume, left_open)
            settle = '0' if last_day[month] == day else f'{price + 30 * k:.0f}'
            stamp = day.strftime('%Y/%m/%d')
            lines.append(f'{stamp},TX,{month}  ,{price + 30 * k - 5:.0f},{price + 30 * k + 9:.0f},{price + 30 * k - 9:.0f},{price + 30 * k + 2:.0f},0,0.00%,{volume},{settle},{left_open},-,-,-,-,,一般,,')
            lines.append(f'{stamp},TX,{month}  ,{price:.0f},{price:.0f},{price:.0f},{price:.0f},0,0.00%,7,-,-,-,-,-,-,,盤後,,')
    return ('\r\n'.join(lines) + '\r\n').encode('ms950'), days, figures


def test_volume_is_the_contracts_traded_and_open_interest_the_contracts_left_open_each_of_the_month_held():
    raw, days, figures = rows_with_their_own_figures()
    table = daily.read(raw)
    first = table[(table['date'] == days[0]) & (table['expiry'] == '202401') & (table['session'] == 'regular')].iloc[0]
    assert (first['volume'], first['open_interest']) == (1000, 50000), "the file's 成交量 and its 未沖銷契約數, in that order"
    series = daily.continuous(table, held_until=daily.third_wednesday, months_apart=1)
    assert list(series.index) == list(days)
    held = ['202401' if day < pd.Timestamp('2024-01-17') else '202402' for day in days]
    assert list(series['month']) == held
    assert list(series['volume']) == [figures[(day, month)][0] for day, month in zip(days, held)], 'what the month held traded in the day session'
    assert list(series['open_interest']) == [figures[(day, month)][1] for day, month in zip(days, held)]
    after = [daily.month_after(month) for month in held]
    assert list(series['next_volume']) == [figures[(day, month)][0] for day, month in zip(days, after)], 'and what the month after it traded'
    assert (series['volume'] != series['open_interest']).all() and (series['volume'] > 7).all(), 'never the open interest, never the session after hours'
    assert series['volume'].iloc[0] == 1000 and series['open_interest'].iloc[0] == 50000 and series['next_volume'].iloc[0] == 2000
