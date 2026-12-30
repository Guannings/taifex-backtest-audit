"""The reader of the exchange's daily file, the month-by-month fetch, and the one series per product made from it.

The files here are invented and written in the exchange's layout by `invented.exchange_files`. Nothing is fetched.
"""
import numpy as np
import pandas as pd
import pytest

import os

from invented import (DAY_HEADINGS, HEADING, day_files, day_values, exchange_files, market, opening, put_day_files, put_files,
                      third_wednesday, third_weekday_from_the_end)
from taifex_backtest.data import daily


def one_month(prices, **how):
    return daily.read(next(iter(exchange_files(prices, **how).values())))


# ---------------------------------------------------------------- reading

def test_a_file_is_read_row_for_row_with_its_blanks_as_missing_values():
    raw = (HEADING + '\r\n'
           '2026/12/01,TX,202612  ,41297,42343,40965,41542,292,0.71%,65333,41536,132553,41537,41544,50560,27382,,一般,,\r\n'
           '2026/12/01,TX,202612  ,41305,41489,40906,41130,-120,-0.29%,37007,-,-,41129,41143,50560,27382,,盤後,,\r\n'
           '2026/12/01,TX,202612/202701,124,138,124,136,-,-,8,-,-,-,-,-,-,,一般,,\r\n'
           '2026/12/01,GDF,202702  ,-,-,-,-,-,-,0,3688,56,3650,-,4154.5,3480,,一般,,\r\n').encode('ms950')
    t = daily.read(raw)
    assert list(t.columns) == ['date', 'contract', 'expiry', 'open', 'high', 'low', 'close', 'volume', 'settlement', 'open_interest', 'session']
    assert len(t) == 4 and (t['date'] == pd.Timestamp('2026-12-01')).all()
    day = t[(t.contract == 'TX') & (t.expiry == '202612') & (t.session == 'regular')].iloc[0]
    assert (day.open, day.high, day.low, day.close, day.volume, day.settlement, day.open_interest) == (41297, 42343, 40965, 41542, 65333, 41536, 132553)
    night = t[(t.contract == 'TX') & (t.expiry == '202612') & (t.session == 'after_hours')].iloc[0]
    assert night.close == 41130 and np.isnan(night.settlement) and np.isnan(night.open_interest)
    gold = t[t.contract == 'GDF'].iloc[0]
    assert np.isnan(gold.open) and gold.settlement == 3688 and gold.volume == 0 and gold.expiry == '202702'
    assert set(t.expiry) == {'202612', '202612/202701', '202702'}


def test_an_answer_that_is_not_the_file_is_refused_with_what_it_said():
    page = '<html><script>alert("日期時間錯誤"); window.location.replace("futDailyMarketView");</script></html>'.encode('utf-8')
    with pytest.raises(daily.NotATable, match='alert'):
        daily.read(page)
    with pytest.raises(daily.NotATable):
        daily.read(b'')
    with pytest.raises(daily.NotATable, match='no column'):
        daily.read('交易日期,契約\r\n2026/12/01,TX\r\n'.encode('ms950'))


def test_only_single_months_of_the_day_session_make_a_series():
    prices = market(days=30, start='2024-03-01')
    table = one_month(prices)
    kinds = table.expiry.map(lambda e: 'week' if 'W' in e else 'spread' if '/' in e else 'month').value_counts()
    assert kinds['week'] > 0 and kinds['spread'] > 0
    kept = daily.monthly(table)
    assert kept.expiry.str.fullmatch(r'\d{6}').all() and (kept.session == 'regular').all() and len(kept) < len(table)


# ---------------------------------------------------------------- the series

def test_the_nearest_month_is_held_and_left_the_day_before_its_last_day(tmp_path):
    prices = market(days=130, start='2024-01-02')
    put_files(tmp_path, prices)
    series = daily.continuous(daily.load('TX', tmp_path))
    assert list(series.index) == list(prices.index)
    for day, month in series['month'].items():
        expiry = third_wednesday(int(month[:4]), int(month[4:]))
        assert day < expiry, f'{day.date()} still holds {month}, whose last day is {expiry.date()}'
        earlier = pd.Period(month, freq='M') - 1
        assert day >= third_wednesday(earlier.year, earlier.month), f'{day.date()} holds {month} before the month ahead of it was left'
    first_days = series.index[series['rolled']]
    assert [d.date() for d in first_days] == [third_wednesday(2024, m).date() for m in (1, 2, 3, 4, 5, 6) if third_wednesday(2024, m) <= prices.index[-1]]


def test_with_every_month_at_the_same_price_the_series_is_the_price(tmp_path):
    prices = market(days=130, start='2024-01-02')
    put_files(tmp_path, prices)
    series = daily.continuous(daily.load('TX', tmp_path))
    assert np.allclose(series['settlement'], prices.values, rtol=1e-6)
    assert np.allclose(series['adj_settlement'], prices.values, rtol=1e-6)
    assert np.allclose(series['adj_open'], prices.values, rtol=1e-6)


def test_a_jump_between_two_months_is_not_a_profit(tmp_path):
    prices = market(days=130, start='2024-01-02')
    opens = prices.shift(1).fillna(prices.iloc[0]) * 1.001
    put_files(tmp_path, prices, step=0.02, opens=opens)         # every later month trades 2% above the one before it
    series = daily.continuous(daily.load('TX', tmp_path))
    rolled = series['rolled']
    assert rolled.sum() >= 5
    real_jump = series['settlement'].pct_change()[rolled] - prices.pct_change()[rolled]
    assert (real_jump > 0.015).all(), 'the real prices do jump at each roll'
    assert np.allclose(series['adj_settlement'].pct_change().iloc[1:], prices.pct_change().iloc[1:], atol=1e-7), 'the adjusted ones change as the held month did'
    assert series['adj_settlement'].iloc[0] == series['settlement'].iloc[0], 'and start at the real price'
    assert np.allclose(series['adj_open'] / series['adj_settlement'], opens / prices, rtol=1e-6), 'an open stands to its settlement as in the real file'
    rolls = int(rolled.sum())
    first_level, last_level = 1.0, 1.0 + 0.02 * rolls      # the month held first and the month held last
    assert series['adj_settlement'].iloc[-1] / series['settlement'].iloc[-1] == pytest.approx(first_level / last_level, rel=1e-6), \
        'the last day is lowered by every jump before it, taken together'


def test_in_points_a_day_is_worth_what_the_held_month_moved(tmp_path):
    prices = market(days=130, start='2024-01-02')
    opens = prices.shift(1).fillna(prices.iloc[0]) + 7.0
    put_files(tmp_path, prices, step=0.02, opens=opens)
    table = daily.load('TX', tmp_path)
    series = daily.continuous(table)
    own = daily.monthly(table).set_index(['date', 'expiry'])['settlement']
    days = list(series.index)
    for before, day in zip(days[:-1], days[1:]):
        month = series.loc[day, 'month']
        real_move = own.loc[(day, month)] - own.loc[(before, month)]          # what one contract of the held month moved that day
        assert series.loc[day, 'pts_settlement'] - series.loc[before, 'pts_settlement'] == pytest.approx(real_move, abs=1e-6)
    assert series['pts_settlement'].iloc[0] == series['settlement'].iloc[0], 'the points start at the real price'
    assert np.allclose(series['pts_settlement'] - series['pts_open'], series['settlement'] - series['open']), 'open to settlement is the same in points'
    jumps = (series['settlement'].diff() - series['pts_settlement'].diff())[series['rolled']]
    assert (jumps.abs() > 100).all(), 'the real prices jump at a roll by hundreds of points; the points series does not'
    # holding one contract from the first day to the last earns the sum of what each held month moved
    held = sum(own.loc[(d, series.loc[d, 'month'])] - own.loc[(b, series.loc[d, 'month'])] for b, d in zip(days[:-1], days[1:]))
    assert series['pts_settlement'].iloc[-1] - series['pts_settlement'].iloc[0] == pytest.approx(held, abs=1e-5)


def test_a_month_cannot_be_held_into_its_last_day(tmp_path):
    put_files(tmp_path, market(days=60, start='2024-01-02'))
    table = daily.load('TX', tmp_path)
    last_day = daily.monthly(table)
    assert (last_day[last_day.date == third_wednesday(2024, 1)].sort_values('expiry').iloc[0].settlement) == 0, 'the file gives 0 that day'
    with pytest.raises(ValueError, match='roll_before'):
        daily.continuous(table, roll_before=0)
    one, two = daily.continuous(table), daily.continuous(table, roll_before=2)
    assert one.index[one['rolled']][0] == third_wednesday(2024, 1), 'left one day before: the new month is held from the last day'
    assert two.index[two['rolled']][0] == one.index[one.index.get_loc(third_wednesday(2024, 1)) - 1], 'left two days before: a day earlier'
    for series in (one, two):
        held_on_its_last_day = [m for d, m in series['month'].items() if d == third_wednesday(int(m[:4]), int(m[4:]))]
        assert held_on_its_last_day == [], 'no month is held on the day the file gives it a settlement of 0'


def test_the_month_after_the_one_held_is_given_beside_it_at_its_own_price(tmp_path):
    prices = market(days=130, start='2024-01-02')
    put_files(tmp_path, prices, step=0.02)
    table = daily.load('TX', tmp_path)
    series = daily.continuous(table)
    own = daily.monthly(table).set_index(['date', 'expiry'])['settlement']
    for day, row in series.iterrows():
        after = str(pd.Period(row['month'], freq='M') + 1).replace('-', '')
        assert row['next_settlement'] == own.loc[(day, after)], f'{day.date()}: holding {row["month"]}, the next month is {after}'
    spread = series['next_settlement'] / series['settlement'] - 1
    held = series['month'].map(lambda m: sorted(series['month'].unique()).index(m))
    assert np.allclose(spread, 0.02 / (1 + 0.02 * held), atol=1e-6), 'each later month was written 2% of the first above the one before'


def test_on_a_day_the_month_after_is_not_listed_yet_it_has_no_price(tmp_path):
    prices = market(days=130, start='2024-01-02')
    put_files(tmp_path, prices, step=0.02, listed=2)
    series = daily.continuous(daily.load('TX', tmp_path))
    first_days = series.index[series['rolled']]
    assert len(first_days) >= 5 and series.loc[first_days, 'next_settlement'].isna().all(), 'the first day in a new month: its successor is listed from tomorrow'
    assert series['next_settlement'].drop(first_days).notna().all()
    assert series['settlement'].notna().all() and list(series.index) == list(prices.index), 'the series itself has no gap'


# ---------------------------------------------------------------- the month held by a rule known beforehand

def cut_at(table, day):
    return table[table['date'] <= day]


def index_like(tmp_path, days=260):
    prices = market(days=days, start='2024-01-02')
    put_files(tmp_path, prices, 'TX', step=0.01, opens=opening(prices), listed=2)
    return prices, daily.load('TX', tmp_path)


def gold_like(tmp_path, days=260):
    prices = market(days=days, seed=5, start='2024-01-02')
    put_files(tmp_path, prices, 'TGF', step=0.004, opens=opening(prices), like='gold')
    return prices, daily.load('TGF', tmp_path)


def test_an_index_future_is_left_the_day_before_its_last_by_the_rule_as_by_the_file(tmp_path):
    prices, table = index_like(tmp_path)
    by_rule = daily.continuous(table, held_until=daily.third_wednesday)
    by_file = daily.continuous(table)
    pd.testing.assert_frame_equal(by_rule, by_file)
    assert by_rule['rolled'].sum() >= 11
    assert daily.third_wednesday('202403') == pd.Timestamp('2024-03-20') and daily.the_20th('202402') == pd.Timestamp('2024-02-20')


def test_the_gold_future_is_left_before_the_20th_whenever_its_last_day_falls(tmp_path):
    prices, table = gold_like(tmp_path)
    series = daily.continuous(table, held_until=daily.the_20th)
    assert list(series.index) == list(prices.index)
    for day, month in series['month'].items():
        assert day < daily.the_20th(month), f'{day.date()} still holds {month}'
        before = str(pd.Period(month, freq='M') - 1).replace('-', '')
        assert day >= daily.the_20th(before), f'{day.date()} holds {month} while the month before it was still to be held'
    first_days = series.index[series['rolled']]
    assert all(d.day >= 20 and d.day <= 23 for d in first_days), 'the first trading day on or after the 20th'
    last_days = [third_weekday_from_the_end(d.year, d.month) for d in first_days]
    assert all(first < last for first, last in zip(first_days, last_days)), 'which is before the last trading day, in every month'


@pytest.mark.parametrize('make, rule', [(index_like, daily.third_wednesday), (gold_like, daily.the_20th)])
def test_where_the_file_ends_changes_nothing_before_its_end(tmp_path, make, rule):
    """Read the file cut short at every one of a hundred and more days, and compare with the whole file read: every
    row up to the cut has to be the same, to the last digit. The value of a day is made from that day and the days
    before it, never from a later change of month."""
    prices, table = make(tmp_path)
    whole = daily.continuous(table, held_until=rule)
    assert whole['rolled'].sum() >= 11
    for day in prices.index[40:180]:
        short = daily.continuous(cut_at(table, day), held_until=rule)
        pd.testing.assert_frame_equal(short, whole.loc[:day], check_exact=True)


def test_read_from_the_file_alone_a_gold_month_is_held_on_its_last_day_when_the_file_ends_there(tmp_path):
    """Why the rule is there. Without it the last day of a month is the last day it has a row, and a file that ends
    on that very day cannot tell: the month still looks listed, and it prints a settlement like any other day."""
    prices, table = gold_like(tmp_path)
    last_day = third_weekday_from_the_end(2024, 5)
    by_file = daily.continuous(cut_at(table, last_day))
    whole = daily.continuous(table)
    assert by_file['month'].iloc[-1] == '202405' and whole.loc[last_day, 'month'] == '202406'
    by_rule = daily.continuous(cut_at(table, last_day), held_until=daily.the_20th)
    assert by_rule['month'].iloc[-1] == '202406' == daily.continuous(table, held_until=daily.the_20th).loc[last_day, 'month']


def test_two_equal_prices_in_one_month_are_equal_in_the_adjusted_series_to_the_last_digit(tmp_path):
    prices = market(days=200, start='2024-01-02').round(0)
    first_look = tmp_path / 'first'
    put_files(first_look, prices, 'TX', step=0.013)
    held = daily.continuous(daily.load('TX', first_look), held_until=daily.third_wednesday)['month']
    days_of = held[held == '202407'].index                     # a month held for some twenty days
    one, other = prices.index.get_loc(days_of[3]), prices.index.get_loc(days_of[13])
    prices.iloc[other] = prices.iloc[one]                      # the same price ten days apart, with no change of month between
    put_files(tmp_path, prices, 'TX', step=0.013)
    series = daily.continuous(daily.load('TX', tmp_path), held_until=daily.third_wednesday)
    a, b = series.iloc[one], series.iloc[other]
    assert a['month'] == b['month'] == '202407' and a['settlement'] == b['settlement']
    assert a['adj_settlement'] == b['adj_settlement'] and a['pts_settlement'] == b['pts_settlement'], 'exactly, not nearly'
    assert series['adj_settlement'].iloc[one] != series['settlement'].iloc[one], 'and this is a month whose prices are adjusted'


def test_an_empty_table_gives_an_empty_series():
    assert daily.continuous(pd.DataFrame(columns=list(daily.COLUMNS.values()))).empty


# ---------------------------------------------------------------- fetching, with the exchange stood in for

NOTHING_YET = (HEADING + '\r\n').encode('ms950')      # what the exchange serves for a month with no rows: the heading alone


def test_each_month_is_asked_for_once_and_kept_as_served(tmp_path):
    prices = market(days=110, start='2024-01-02')
    files = exchange_files(prices)
    asked = []
    def fetch(code, year, month):
        asked.append((code, year, month))
        return files.get(f'{year}-{month:02d}', NOTHING_YET)
    written = daily.download(['TX'], '2023-11', '2024-06', tmp_path, fetch=fetch, pause=0)
    assert asked == [('TX', y, m) for y, m in [(2023, 11), (2023, 12), (2024, 1), (2024, 2), (2024, 3), (2024, 4), (2024, 5), (2024, 6)]]
    assert len(written) == 8
    assert (tmp_path / 'raw' / 'TX' / '2024-02.csv').read_bytes() == files['2024-02']
    assert (tmp_path / 'raw' / 'TX' / '2023-11.csv').read_bytes() == NOTHING_YET, 'a month with no rows is kept as it was served: the heading alone'
    asked.clear()
    assert daily.download(['TX'], '2023-11', '2024-06', tmp_path, fetch=fetch, pause=0) == [] and asked == []
    table = daily.load('TX', tmp_path)
    assert table['date'].min() == prices.index[0] and table['date'].max() == prices.index[-1]


def test_a_file_written_before_its_month_was_over_is_fetched_again(tmp_path):
    asked = []
    def fetch(code, year, month):
        asked.append(f'{year}-{month:02d}'); return NOTHING_YET
    daily.download(['TX'], '2024-03', '2024-06', tmp_path, fetch=fetch, pause=0)
    def written_on(month, when):
        stamp = pd.Timestamp(when).timestamp()
        os.utime(tmp_path / 'raw' / 'TX' / f'{month}.csv', (stamp, stamp))
    written_on('2024-03', '2024-04-02 12:00')      # fetched once the month was over, with a day to spare: complete
    written_on('2024-04', '2024-04-20')            # fetched on the 20th: ten days of April are missing from it
    written_on('2024-05', '2024-06-01 08:00')      # fetched the morning after the month ended: too soon to be sure
    written_on('2024-06', '2024-08-15')
    asked.clear()
    daily.download(['TX'], '2024-03', '2024-06', tmp_path, fetch=fetch, pause=0)
    assert asked == ['2024-04', '2024-05']
    asked.clear()
    daily.download(['TX'], '2024-03', '2024-06', tmp_path, fetch=fetch, pause=0)
    assert asked == [], 'and once fetched after the month, not again'


def test_an_answer_that_is_not_the_file_is_not_kept_and_the_run_says_which_months(tmp_path):
    prices = market(days=110, start='2024-01-02')
    files = exchange_files(prices)
    page = '<html><script>alert("日期時間錯誤");</script></html>'.encode('utf-8')
    down = {'2024-03'}
    asked = []
    def fetch(code, year, month):
        key = f'{year}-{month:02d}'; asked.append(key)
        return page if key in down else files.get(key, NOTHING_YET)
    with pytest.raises(RuntimeError, match='TX 2024-03'):
        daily.download(['TX'], '2024-01', '2024-05', tmp_path, fetch=fetch, pause=0)
    kept = sorted(f.name for f in (tmp_path / 'raw' / 'TX').glob('*.csv'))
    assert kept == ['2024-01.csv', '2024-02.csv', '2024-04.csv', '2024-05.csv'], 'the months either side were still fetched; the page was not kept as a file'
    with pytest.raises(FileNotFoundError, match='2024-03'):
        daily.load('TX', tmp_path)                  # and a series is not made across the hole
    down.clear(); asked.clear()
    daily.download(['TX'], '2024-01', '2024-05', tmp_path, fetch=fetch, pause=0)
    assert asked == ['2024-03'], 'the next run asks for the missing month only'
    assert len(daily.continuous(daily.load('TX', tmp_path))) == (prices.index <= '2024-05-31').sum(), 'every day of the five months, none missing'


def test_it_waits_between_requests(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(daily.time, 'sleep', waits.append)
    daily.download(['TX', 'MTX'], '2024-01', '2024-02', tmp_path, fetch=lambda *a: NOTHING_YET)
    assert waits == [daily.PAUSE_SECONDS] * 4 and daily.PAUSE_SECONDS >= 2


def test_a_request_names_one_contract_and_one_whole_month(monkeypatch):
    seen = {}
    class Answer:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'served'
    def opened(request, timeout):
        seen.update(url=request.full_url, form=request.data.decode(), agent=request.get_header('User-agent'), referer=request.get_header('Referer'), timeout=timeout)
        return Answer()
    monkeypatch.setattr(daily.urllib.request, 'urlopen', opened)
    assert daily.fetch_month('MTX', 2024, 2) == b'served'
    assert seen['url'] == 'https://www.taifex.com.tw/cht/3/futDataDown'
    assert seen['form'] == 'down_type=1&commodity_id=MTX&commodity_id2=&queryStartDate=2024%2F02%2F01&queryEndDate=2024%2F02%2F29'
    assert 'Mozilla' in seen['agent'] and seen['referer'].endswith('/dlFutDataDown') and seen['timeout'] > 0


# ---------------------------------------------------------------- the two files with one value a day

def test_the_put_call_file_is_read_as_a_ratio_by_day_oldest_first():
    raw = (DAY_HEADINGS['put_call'] + '\r\n'
           '2020/03/31,405816,362460,111.96,476939,289041,165.01,\r\n'
           '2020/03/30,406146,320922,126.56,450099,271306,165.90,\r\n'
           '2020/03/27,308735,281973,109.49,412580,237347,173.83,\r\n').encode('ms950')
    ratio = daily.read_day_file(raw, 'put_call')
    assert list(ratio.index) == [pd.Timestamp('2020-03-27'), pd.Timestamp('2020-03-30'), pd.Timestamp('2020-03-31')]
    assert list(ratio.round(6)) == [1.0949, 1.2656, 1.1196], 'the traded-volume column, from per cent to a ratio'
    assert ratio.iloc[2] == pytest.approx(405816 / 362460, abs=1e-4), 'which is puts traded over calls traded'
    assert ratio.name == 'put_call'


def test_the_rate_file_is_read_for_its_us_dollar_column_and_a_blank_is_a_missing_value():
    raw = (DAY_HEADINGS['usdtwd'] + '\r\n'
           '2013/01/02,29.136,-,1.32625,87.2,1.63205,1.04705,7.75195,6.2303,-,-\r\n'
           '2013/01/03,-,-,1.3136,87.255,1.62185,1.04855,7.75195,6.2303,-,-\r\n'
           '2013/01/04,29.002,4.6,1.3136,87.255,1.62185,1.04855,7.75195,6.2303,-,-\r\n').encode('ms950')
    rate = daily.read_day_file(raw, 'usdtwd')
    assert rate.iloc[0] == 29.136 and np.isnan(rate.iloc[1]) and rate.iloc[2] == 29.002
    assert list(rate.index) == [pd.Timestamp('2013-01-02'), pd.Timestamp('2013-01-03'), pd.Timestamp('2013-01-04')]


def test_an_answer_that_is_not_a_day_file_is_refused():
    page = '<html><script>alert("日期時間錯誤 DateTime error");</script></html>'.encode('utf-8')
    for name in daily.DAY_FILES:
        with pytest.raises(daily.NotATable, match='alert'):
            daily.read_day_file(page, name)
        with pytest.raises(daily.NotATable):
            daily.read_day_file(b'', name)
    with pytest.raises(daily.NotATable, match='no column'):
        daily.read_day_file(DAY_HEADINGS['usdtwd'].encode('ms950'), 'put_call')    # the other file's columns


def test_day_files_are_fetched_month_by_month_and_kept_like_the_contracts(tmp_path):
    days = pd.bdate_range('2024-01-02', periods=110)
    values = {name: day_values(days, name) for name in daily.DAY_FILES}
    files = {name: day_files(v) for name, v in values.items()}
    asked = []
    def fetch(code, year, month):
        asked.append((code, year, month))
        return files[code].get(f'{year}-{month:02d}', (DAY_HEADINGS[code] + '\r\n').encode('ms950'))
    written = daily.download(['put_call', 'usdtwd'], '2023-12', '2024-06', tmp_path, fetch=fetch, pause=0)
    assert asked == [(name, y, m) for name in ['put_call', 'usdtwd'] for y, m in [(2023, 12), (2024, 1), (2024, 2), (2024, 3), (2024, 4), (2024, 5), (2024, 6)]]
    assert len(written) == 14 and (tmp_path / 'raw' / 'usdtwd' / '2024-02.csv').read_bytes() == files['usdtwd']['2024-02']
    assert (tmp_path / 'raw' / 'put_call' / '2023-12.csv').read_bytes() == (DAY_HEADINGS['put_call'] + '\r\n').encode('ms950'), 'a month with no rows: the heading alone'
    for name, wanted in values.items():
        got = daily.load_day_file(name, tmp_path)
        assert list(got.index) == list(days) and np.allclose(got.values, wanted.values, atol=1e-9), name
    assert daily.load_day_file('put_call', tmp_path / 'nowhere') is None


def test_a_request_for_a_day_file_goes_to_that_files_own_form(monkeypatch):
    seen = []
    class Answer:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'served'
    def opened(request, timeout):
        seen.append((request.full_url, request.data.decode(), request.get_header('Referer')))
        return Answer()
    monkeypatch.setattr(daily.urllib.request, 'urlopen', opened)
    assert daily.fetch_month('put_call', 2024, 2) == b'served' and daily.fetch_month('usdtwd', 2023, 12) == b'served'
    assert seen == [
        ('https://www.taifex.com.tw/cht/3/pcRatioDown', 'queryStartDate=2024%2F02%2F01&queryEndDate=2024%2F02%2F29', 'https://www.taifex.com.tw/cht/3/pcRatio'),
        ('https://www.taifex.com.tw/cht/3/dailyFXRateDown', 'queryStartDate=2023%2F12%2F01&queryEndDate=2023%2F12%2F31', 'https://www.taifex.com.tw/cht/3/dailyFXRate'),
    ]
