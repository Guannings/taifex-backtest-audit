"""Invented prices for the tests. No test reads a real price.

`market()` is a random walk that switches between a calm, rising state and a stormy, falling one. That is enough to
exercise every code path, and it lets a test change "the future" at will, which no real history allows.
"""
import numpy as np
import pandas as pd


def market(days=2100, seed=0, start="2012-01-02"):
    """An invented daily index: `days` business days from `start`."""
    rng = np.random.default_rng(seed)
    stormy, steps = False, []
    for _ in range(days):
        if rng.random() < (0.03 if stormy else 0.01):
            stormy = not stormy
        steps.append(rng.normal(-0.0010, 0.022) if stormy else rng.normal(0.0006, 0.008))
    return pd.Series(18000.0 * np.exp(np.cumsum(steps)), index=pd.bdate_range(start, periods=days, name="Date"), name="Close")


def around(prices, level):
    """The same day-to-day wiggles without the long drift, centred on `level`.

    Left to drift for nine years an invented price ends several times where it began, and a contract that size is too
    big for the account to hold even one of. Kept near a level, position sizes have room to differ.
    """
    logs = np.log(prices.values)
    t = np.arange(len(logs))
    slope, intercept = np.polyfit(t, logs, 1)
    return pd.Series(level * np.exp(logs - (slope * t + intercept)), index=prices.index, name=prices.name)


def opening(prices):
    """An opening price for every day, a third of the way from the day before's price to the day's own. It is never
    the day's settlement, so a backtest that filled its orders at the settlement would be found out."""
    return (2 * prices.shift(1).fillna(prices.iloc[0]) + prices) / 3


def with_another_future(prices, day, seed=99):
    """The same prices up to and including `day`, and a different invented path after it."""
    after = prices.index > pd.Timestamp(day)
    other = market(days=int(after.sum()), seed=seed)
    out = prices.copy()
    out[after] = float(prices[~after].iloc[-1]) * (other.values / other.values[0]) * float(np.exp(-0.01))
    return out


def with_a_saturday(prices, saturday):
    """The same invented prices with one more trading day: `saturday`, a Saturday on which the exchange is open (the
    real one was, on eleven Saturdays from 2013 to 2018). Its price lies between the Friday's and the Monday's."""
    saturday = pd.Timestamp(saturday)
    assert saturday.day_name() == 'Saturday' and saturday not in prices.index
    friday, monday = float(prices[prices.index < saturday].iloc[-1]), float(prices[prices.index > saturday].iloc[0])
    extra = pd.Series([(friday * monday) ** 0.5], index=pd.DatetimeIndex([saturday], name=prices.index.name), name=prices.name)
    return pd.concat([prices, extra]).sort_index()


# ---------------------------------------------------------------- the same invented prices, as the exchange's files

HEADING = '交易日期,契約,到期月份(週別),開盤價,最高價,最低價,收盤價,漲跌價,漲跌%,成交量,結算價,未沖銷契約數,最後最佳買價,最後最佳賣價,歷史最高價,歷史最低價,是否因訊息面暫停交易,交易時段,價差對單式委託成交量'


def third_wednesday(year, month):
    first = pd.Timestamp(year=year, month=month, day=1)
    return first + pd.Timedelta(days=(2 - first.weekday()) % 7 + 14)


def third_weekday_from_the_end(year, month):
    """Where the invented gold contract stops trading: late in the month, as the real one does."""
    first = pd.Timestamp(year=year, month=month, day=1)
    return pd.bdate_range(first, first + pd.offsets.MonthEnd(0))[-3]


def month_levels(prices, step=0.0):
    """Each contract month trades at the invented price times a level of its own: 1, 1+step, 1+2*step, ... in order."""
    months = pd.period_range(prices.index[0], prices.index[-1] + pd.offsets.MonthEnd(3), freq='M')
    return {m: 1.0 + step * i for i, m in enumerate(months)}


def exchange_files(prices, code='TX', step=0.0, opens=None, extra_rows=True, levels=None, listed=3, like='index', no_open_on=()):
    """The invented `prices` written out the way the exchange serves them: {'YYYY-MM': bytes in MS950}.

    Each day has a row for the nearest three contract months, a night-session row, and, when `extra_rows`, a weekly
    contract and a spread between two months, which a reader has to leave out. `opens` gives each day's opening
    price (default: the day's own price). `levels` gives each month's level outright instead of `step`.

    `like='index'`: a month's last trading day is its third Wednesday, and on that day its settlement is given as 0,
    as in the real files of the index futures. `like='gold'`: it is the third weekday from the end of the month, and
    the settlement is printed that day too, as in the real file of the gold future.

    With `listed=2` a month is first listed the day after the month two before it expires, so that on the first day
    a new month is held the month after it has no row yet. The real files were like that for some months until 2018.
    On a day in `no_open_on` nothing traded: the rows are there, with a settlement and no opening price.
    """
    levels = levels or month_levels(prices, step)
    last_day_of = third_wednesday if like == 'index' else third_weekday_from_the_end
    quiet = set(pd.to_datetime(list(no_open_on)))
    months = sorted(levels)
    last = {m: last_day_of(m.year, m.month) for m in months}
    lines = {}
    for day, price in prices.items():
        o = price if opens is None else float(opens.loc[day])
        now_listed = [m for m in months if last[m] >= day][:listed]
        out = lines.setdefault(day.to_period('M'), [])
        stamp = day.strftime('%Y/%m/%d')
        for m in now_listed:
            lv = levels[m]; last_day = last[m] == day
            settle = '0' if last_day and like == 'index' else f'{price * lv:.4f}'
            if day in quiet:
                out.append(f'{stamp},{code},{m.strftime("%Y%m")}  ,-,-,-,-,-,-,0,{settle},500,-,-,-,-,,一般,,')
                continue
            out.append(f'{stamp},{code},{m.strftime("%Y%m")}  ,{o * lv:.4f},{max(o, price) * lv:.4f},{min(o, price) * lv:.4f},{price * lv:.4f},0,0.00%,1000,{settle},500,-,-,-,-,,一般,,')
            out.append(f'{stamp},{code},{m.strftime("%Y%m")}  ,{o * lv:.4f},{o * lv:.4f},{o * lv:.4f},{o * lv:.4f},0,0.00%,10,-,-,-,-,-,-,,盤後,,')
        if extra_rows:
            a, b = now_listed[0].strftime('%Y%m'), now_listed[1].strftime('%Y%m')
            out.append(f'{stamp},{code},{a}W1,{price * 3:.4f},{price * 3:.4f},{price * 3:.4f},{price * 3:.4f},0,0.00%,5,{price * 3:.4f},5,-,-,-,-,,一般,,')
            out.append(f'{stamp},{code},{a}/{b},12,14,12,13,0,0.00%,8,-,-,-,-,-,-,,一般,,')
    return {str(period): ('\r\n'.join([HEADING] + rows) + '\r\n').encode('ms950') for period, rows in lines.items()}


def put_files(folder, prices, code='TX', **how):
    """Write `exchange_files` where `daily.load` looks for them."""
    target = folder / 'raw' / code
    target.mkdir(parents=True, exist_ok=True)
    for period, raw in exchange_files(prices, code, **how).items():
        (target / f'{period}.csv').write_bytes(raw)


# ---------------------------------------------------------------- the two files with one value a day

DAY_HEADINGS = {
    'put_call': '日期,賣權成交量,買權成交量,買賣權成交量比率%,賣權未平倉量,買權未平倉量,買賣權未平倉量比率%',
    'usdtwd': '日期,美元／新台幣,人民幣／新台幣,歐元／美元,美元／日幣,英鎊／美元,澳幣／美元,美元／港幣,美元／人民幣,美元／南非幣,紐幣／美元',
}


def day_values(days, name, seed=11):
    """An invented value for every day in `days`: a put/call ratio around 1, or a dollar rate that wanders from 30."""
    rng = np.random.default_rng(seed)
    if name == 'put_call':
        values = np.round(np.exp(rng.normal(0.0, 0.15, len(days))), 4)      # the file has it in per cent, to 0.01
    else:
        values = np.round(30.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, len(days)))), 3)
    return pd.Series(values, index=days, name=name)


def with_other_values(values, day, seed=77):
    """The same values up to and including `day`, and other ones after it."""
    after = values.index > pd.Timestamp(day)
    other = day_values(values.index[after], values.name, seed=seed)
    out = values.copy()
    out[after] = other.values if values.name == 'put_call' else np.round(other.values / 30.0 * float(values[~after].iloc[-1]), 3)
    return out


def day_files(values, name=None):
    """`values` written out the way the exchange serves that file: {'YYYY-MM': bytes in MS950}.

    The put/call file comes newest day first, with a comma at the end of each row; the rate file oldest first, with
    '-' where a currency had no rate yet.
    """
    name = name or values.name
    lines = {}
    for day, value in values.items():
        stamp = day.strftime('%Y/%m/%d')
        if name == 'put_call':
            row = f'{stamp},{int(round(value * 300000))},300000,{value * 100:.2f},450000,400000,112.50,'
        else:
            row = f'{stamp},{value:.3f},-,1.10845,108.375,1.27755,0.6566,7.7788,6.9574,-,-'
        lines.setdefault(day.to_period('M'), []).append(row)
    return {str(period): ('\r\n'.join([DAY_HEADINGS[name]] + (rows[::-1] if name == 'put_call' else rows)) + '\r\n').encode('ms950')
            for period, rows in lines.items()}


def put_day_files(folder, values, name=None):
    """Write `day_files` where `daily.load_day_file` looks for them."""
    name = name or values.name
    target = folder / 'raw' / name
    target.mkdir(parents=True, exist_ok=True)
    for period, raw in day_files(values, name).items():
        (target / f'{period}.csv').write_bytes(raw)
