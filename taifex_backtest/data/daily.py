"""
The exchange's public daily file for futures: fetch it, read it, and make one continuous series per product.

The file comes from the form at https://www.taifex.com.tw/cht/3/dlFutDataDown, one contract and at most one month per
request. It has a row per contract month, per trading session, per day. The exchange's terms do not allow its data to
be passed on without written consent, so nothing is shipped with this code: `download()` fetches the months asked for
and keeps them as they were served, in a folder of the reader's own.

    python -m taifex_backtest.data.daily TX MTX --from 2015-01 --to 2026-12 --folder data_cache

Two more of the exchange's files are fetched and kept the same way, each with one value a day: `put_call` (the put/call
ratio of the index options) and `usdtwd` (the exchange's daily reference rate for the US dollar). Name them beside
the contract codes.
"""
import argparse
import io
import logging
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DOWNLOAD_URL = 'https://www.taifex.com.tw/cht/3/futDataDown'
FORM_PAGE = 'https://www.taifex.com.tw/cht/3/dlFutDataDown'
# The site answers an empty page to a client that does not say it is a browser.
USER_AGENT = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36'
ENCODING = 'ms950'
PAUSE_SECONDS = 2.0   # between two requests

# The file's own headings, and the names used here.
COLUMNS = {
    '交易日期': 'date', '契約': 'contract', '到期月份(週別)': 'expiry',
    '開盤價': 'open', '最高價': 'high', '最低價': 'low', '收盤價': 'close',
    '成交量': 'volume', '結算價': 'settlement', '未沖銷契約數': 'open_interest', '交易時段': 'session',
}
NUMBERS = ['open', 'high', 'low', 'close', 'volume', 'settlement', 'open_interest']
# 一般 is the day session. 盤後 is the session after hours, which opens in the afternoon of the business day before
# and belongs to the trading day it runs into: its row carries that later date, and no settlement price.
SESSIONS = {'一般': 'regular', '盤後': 'after_hours'}


@dataclass(frozen=True)
class DayFile:
    """A file the exchange serves with one row a day, of which one column is used."""
    url: str
    page: str      # the page its form is on, sent as the Referer
    column: str    # the heading of the column used
    scale: float   # what that column is multiplied by


DAY_FILES: Dict[str, DayFile] = {
    # Puts traded over calls traded, all index options together. The file gives it in per cent: 1.0 here is as many
    # puts as calls.
    'put_call': DayFile('https://www.taifex.com.tw/cht/3/pcRatioDown', 'https://www.taifex.com.tw/cht/3/pcRatio', '買賣權成交量比率%', 0.01),
    # NT dollars for one US dollar: the exchange's daily reference rate.
    'usdtwd': DayFile('https://www.taifex.com.tw/cht/3/dailyFXRateDown', 'https://www.taifex.com.tw/cht/3/dailyFXRate', '美元／新台幣', 1.0),
}


class NotATable(ValueError):
    """The site answered with something other than the file (it does so for a span over a month, or an unknown code)."""


# ---------------------------------------------------------------- reading

def read(raw: bytes) -> pd.DataFrame:
    """One served file as a table: date, contract, expiry, session, open, high, low, close, settlement, volume, open_interest.

    Prices the file leaves blank ('-') come out as NaN. `expiry` is kept as the file gives it: '202612' for a month,
    '202612W5' for a weekly contract, '202612/202701' for a spread between two months.
    """
    text = raw.decode(ENCODING, errors='replace')
    if not text.lstrip().startswith('交易日期'):
        raise NotATable(' '.join(text.split())[:120])
    frame = pd.read_csv(io.StringIO(text), dtype=str, index_col=False, skip_blank_lines=True)
    frame.columns = [c.strip() for c in frame.columns]
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise NotATable(f'the file has no column {missing}')
    frame = frame[list(COLUMNS)].rename(columns=COLUMNS)
    for column in ['contract', 'expiry', 'session']:
        frame[column] = frame[column].fillna('').str.strip()
    frame['session'] = frame['session'].map(SESSIONS).fillna(frame['session'])
    frame['date'] = pd.to_datetime(frame['date'].str.strip(), format='%Y/%m/%d')
    for column in NUMBERS:
        frame[column] = pd.to_numeric(frame[column].str.strip(), errors='coerce')   # a blank ('-') is not a number: NaN
    return frame.sort_values(['date', 'contract', 'expiry', 'session'], kind='stable').reset_index(drop=True)


def read_day_file(raw: bytes, name: str) -> pd.Series:
    """One served month of a day file (see `DAY_FILES`) as a series by day. A value the file leaves blank is NaN."""
    spec = DAY_FILES[name]
    text = raw.decode(ENCODING, errors='replace')
    if not text.lstrip().startswith('日期'):
        raise NotATable(' '.join(text.split())[:120])
    frame = pd.read_csv(io.StringIO(text), dtype=str, index_col=False, skip_blank_lines=True)
    frame.columns = [c.strip() for c in frame.columns]
    if spec.column not in frame.columns:
        raise NotATable(f'the file has no column {spec.column}')
    days = pd.to_datetime(frame['日期'].str.strip(), format='%Y/%m/%d')
    values = pd.to_numeric(frame[spec.column].str.strip(), errors='coerce') * spec.scale
    return pd.Series(values.values, index=pd.DatetimeIndex(days, name='date'), name=name).sort_index()


# ---------------------------------------------------------------- fetching

def fetch_month(code: str, year: int, month: int) -> bytes:
    """Ask the exchange for one calendar month of a contract's rows, or of a day file. Returns the answer as served."""
    first = pd.Timestamp(year=year, month=month, day=1)
    last = first + pd.offsets.MonthEnd(0)
    span = {'queryStartDate': first.strftime('%Y/%m/%d'), 'queryEndDate': last.strftime('%Y/%m/%d')}
    if code in DAY_FILES:
        url, page, fields = DAY_FILES[code].url, DAY_FILES[code].page, span
    else:
        url, page, fields = DOWNLOAD_URL, FORM_PAGE, {'down_type': '1', 'commodity_id': code, 'commodity_id2': '', **span}
    request = urllib.request.Request(url, data=urllib.parse.urlencode(fields).encode('ascii'), headers={'User-Agent': USER_AGENT, 'Referer': page})
    with urllib.request.urlopen(request, timeout=60) as answer:
        return answer.read()


def months_between(first: str, last: str) -> List[pd.Period]:
    """Every calendar month from `first` to `last`, both given as 'YYYY-MM'."""
    return list(pd.period_range(first, last, freq='M'))


def written_after_its_month(path: Path, period: pd.Period) -> bool:
    """Whether a kept file was written once its month was over (with a day to spare for the last day's figures)."""
    over = (period + 1).start_time + pd.Timedelta(days=1)
    return pd.Timestamp(os.path.getmtime(path), unit='s') >= over


def download(
    codes: Iterable[str],
    first: str,
    last: str,
    folder: Path,
    fetch: Callable[[str, int, int], bytes] = fetch_month,
    pause: float = PAUSE_SECONDS,
) -> List[Path]:
    """Fetch each contract's months from `first` to `last` ('YYYY-MM') into `folder`/raw/<code>/<YYYY-MM>.csv.
    A code may also be the name of a day file (`put_call`, `usdtwd`).

    A month already there is not asked for again, unless its file was written before the month was over: a file
    fetched part way through a month holds only the days up to then. The files are kept exactly as served. A month
    the exchange has no rows for (before a contract was listed) is served as the heading with nothing under it, and
    is kept like any other. An answer that is not the file at all (an error page) is not kept; the other months are
    still fetched, and at the end the months that failed are named in an error, to be asked for again.
    """
    folder = Path(folder)
    written, failed = [], []
    for code in codes:
        target = folder / 'raw' / code
        target.mkdir(parents=True, exist_ok=True)
        for period in months_between(first, last):
            path = target / f'{period}.csv'
            if path.exists() and path.stat().st_size > 0 and written_after_its_month(path, period):
                continue
            raw = fetch(code, period.year, period.month)
            try:
                rows = len(read_day_file(raw, code) if code in DAY_FILES else read(raw))
            except NotATable as problem:
                failed.append(f'{code} {period}')
                logger.warning(f'{code} {period}: not the file ({problem}); nothing kept')
            else:
                path.write_bytes(raw)
                written.append(path)
                logger.info(f'{code} {period}: {rows} rows')
            if pause:
                time.sleep(pause)
    if failed:
        raise RuntimeError(f'{len(failed)} month(s) could not be fetched and were not kept: {", ".join(failed)}. Run the same command again.')
    return written


def kept_months(code: str, folder: Path) -> List[Path]:
    """The month files kept for `code`, oldest first. A month missing between the first and the last is an error:
    a series made across a hole would treat the days either side of it as neighbours."""
    files = sorted(f for f in (Path(folder) / 'raw' / code).glob('*.csv') if f.stat().st_size > 0)
    if files:
        have = {f.stem for f in files}
        missing = [str(m) for m in months_between(files[0].stem, files[-1].stem) if str(m) not in have]
        if missing:
            raise FileNotFoundError(
                f"{code}: no file for {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''} in {Path(folder) / 'raw' / code}. "
                f"Fetch the hole with: python -m taifex_backtest.data.daily {code} --from {missing[0]} --to {missing[-1]} --folder {folder}"
            )
    return files


def load(code: str, folder: Path) -> pd.DataFrame:
    """Every month of `code` kept in `folder`, as one table (see `read`)."""
    frames = [read(f.read_bytes()) for f in kept_months(code, folder)]
    if not frames:
        return pd.DataFrame(columns=list(COLUMNS.values()))
    table = pd.concat(frames, ignore_index=True)
    table = table[table['contract'] == code]
    return table.drop_duplicates(['date', 'expiry', 'session']).sort_values(['date', 'expiry', 'session'], kind='stable').reset_index(drop=True)


def load_day_file(name: str, folder: Path) -> Optional[pd.Series]:
    """Every month of a day file kept in `folder`, as one series by day; None when none was fetched."""
    parts = [read_day_file(f.read_bytes(), name) for f in kept_months(name, folder)]
    if not parts:
        return None
    series = pd.concat(parts)
    return series[~series.index.duplicated(keep='last')].sort_index()


# ---------------------------------------------------------------- one series per product

def monthly(daily: pd.DataFrame, session: str = 'regular') -> pd.DataFrame:
    """The rows of single contract months in one session: no weekly contracts, no spreads between months."""
    keep = (daily['session'] == session) & daily['expiry'].str.fullmatch(r'\d{6}')
    return daily[keep]


def third_wednesday(month: str) -> pd.Timestamp:
    """The third Wednesday of a contract month given as 'YYYYMM'."""
    first = pd.Timestamp(year=int(month[:4]), month=int(month[4:]), day=1)
    return first + pd.Timedelta(days=(2 - first.weekday()) % 7 + 14)


def the_20th(month: str) -> pd.Timestamp:
    """The 20th of a contract month given as 'YYYYMM'."""
    return pd.Timestamp(year=int(month[:4]), month=int(month[4:]), day=20)


def month_after(month: str, apart: int = 1) -> str:
    """The contract month `apart` calendar months after `month` ('201712', 1 -> '201801')."""
    months = int(month[:4]) * 12 + int(month[4:6]) - 1 + apart
    return f'{months // 12:04d}{months % 12 + 1:02d}'


def continuous(daily: pd.DataFrame, held_until: Optional[Callable[[str], pd.Timestamp]] = None, roll_before: int = 1,
               months_apart: Optional[int] = None) -> pd.DataFrame:
    """One row per trading day for a product, holding the nearest contract month and moving to the next.

    Which month is held. `held_until` gives, for a contract month, the calendar date from which it is no longer
    held: the month is held on every trading day before that date, and the next month from the first trading day on
    or after it. The date is a rule known beforehand, so the month held on a day depends on nothing after that day,
    not even on where the file ends:

    - `third_wednesday` for the index futures. The first trading day on or after it is the month's last trading
      day, so the month is left at the settlement of the trading day before its last.
    - `the_20th` for the gold future. Its last trading day falls between the 22nd and the 30th, by a rule that needs
      the holidays of Taipei and of London, which the file does not carry.

    Without `held_until` a month's last trading day is read from the file itself (the last day it has a row) and
    the month is left `roll_before` trading days before it. That needs the file to run on past the month: read
    from a file that ends on a month's last trading day, that month still looks listed. On its last trading day
    an index future is given a settlement of 0 and is passed over; the gold future is given a real one and is not.

    Which month comes after. With `months_apart` (1 for a contract with a month every month, 2 for the gold
    future's even months) the month after the one held is that many calendar months on: known beforehand, like the
    date above. Without it the month after is the next one the file has any row for, which on some days is not
    the same in a file that ends early as in one that runs on (until 2018 a new month was first listed the day
    after the one before it expired, so a file cut on such a day shows a quarterly month as "the next").

    Columns: `month` (the contract held that day), `open`, `high`, `low`, `close`, `settlement`, `volume`,
    `open_interest` (that contract's own figures), `next_settlement` and `next_volume` (the same day's settlement
    and volume of the month after the one held: the two settlements together say how the months are priced against
    each other; NaN on a day that month is not listed yet, which until 2018 was every first day in a new month
    whose successor was not a quarterly one), `rolled` (True on the first day of a new month), and two pairs of
    prices without the jumps between months, each starting at the real first price:

    - `adj_settlement`, `adj_open`: the prices of each month after the first are MULTIPLIED by the ratio of the old
      month's settlement to the new month's on the last day the old one was held. A day's percentage change is
      that of the contract held. These are for returns and for anything built on them (features, volatility).
    - `pts_settlement`, `pts_open`: the prices of each month after the first have the difference between those two
      settlements ADDED. A day's change in points is that of the contract held, so points times the contract's
      multiplier is the money made or lost. These are for profit and loss.

    Both run forward from the first day: the value on a day is made from that day and the changes of month before
    it, and a longer file gives the same value. (Further on they stand far from any price that was ever quoted;
    contract value, tax and margin are taken from the real prices.)
    """
    if roll_before < 1:
        raise ValueError('roll_before must be 1 or more: the file has no settlement price for a month on its last trading day')
    every = monthly(daily)
    rows = every[every['settlement'] > 0]
    columns = ['month', 'open', 'high', 'low', 'close', 'settlement', 'volume', 'open_interest', 'next_settlement', 'next_volume', 'rolled',
               'adj_settlement', 'adj_open', 'pts_settlement', 'pts_open']
    if rows.empty:
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], name='date'))
    days = pd.DatetimeIndex(sorted(rows['date'].unique()))
    table = rows.set_index(['date', 'expiry'])
    months = sorted(rows['expiry'].unique())

    # The last day each month is held: a rule's date, or read from the file.
    if held_until is not None:
        gone = {month: pd.Timestamp(held_until(month)) for month in months}
        held_on = lambda month, day: day < gone[month]
    else:
        place = {day: i for i, day in enumerate(days)}
        last_row = every[every['expiry'].isin(months)].groupby('expiry')['date'].max()   # the last day a month has any row
        file_end = every['date'].max()
        leave = {}
        for month, last_day in last_row.items():
            if last_day == file_end:
                leave[month] = None                          # still listed, as far as this file can tell
            else:
                at = place.get(last_day, int(days.searchsorted(last_day)))   # its last day may carry no settlement at all
                leave[month] = days[max(0, min(at, len(days) - 1) - roll_before)]
        held_on = lambda month, day: leave[month] is None or day <= leave[month]

    held, k = [], 0
    for day in days:
        while k < len(months) - 1 and not held_on(months[k], day):
            k += 1
        # a month with no price that day (not listed yet, or given a settlement of 0) is passed over
        while k < len(months) - 1 and (day, months[k]) not in table.index:
            k += 1
        held.append(months[k])

    out = pd.DataFrame(index=days.rename('date'))
    out['month'] = held
    picked = [table.loc[(day, month)] if (day, month) in table.index else None for day, month in zip(days, held)]
    for column in ['open', 'high', 'low', 'close', 'settlement', 'volume', 'open_interest']:
        out[column] = [np.nan if p is None else p[column] for p in picked]
    out = out.dropna(subset=['settlement'])
    if held_until is not None and months_apart:
        later = {m: month_after(m, months_apart) for m in months}       # by the calendar, not by what the file goes on to list
    else:
        later = {m: months[i + 1] for i, m in enumerate(months[:-1])}
    for column, name in (('settlement', 'next_settlement'), ('volume', 'next_volume')):
        out[name] = [
            table.loc[(day, later[month]), column] if month in later and (day, later[month]) in table.index else np.nan
            for day, month in zip(out.index, out['month'])
        ]
    out['rolled'] = out['month'] != out['month'].shift(1)
    out.iloc[0, out.columns.get_loc('rolled')] = False

    # One factor and one offset per month held, each carried forward from the month before: what the old month
    # settled at on its last day held, against what the new month settled at that same day.
    factors, offsets = [], []
    factor, offset = 1.0, 0.0
    kept_days, kept_months_, settlements = list(out.index), list(out['month']), list(out['settlement'])
    for i, (day, month) in enumerate(zip(kept_days, kept_months_)):
        if i > 0 and month != kept_months_[i - 1]:
            before = kept_days[i - 1]
            old = settlements[i - 1]
            new = table.loc[(before, month), 'settlement'] if (before, month) in table.index else np.nan
            if np.isfinite(new) and new > 0:               # the new month had no price that day: nothing to set it against
                factor *= old / new
                offset += old - new
        factors.append(factor)
        offsets.append(offset)
    out['adj_settlement'] = out['settlement'] * factors
    out['adj_open'] = out['open'] * factors
    out['pts_settlement'] = out['settlement'] + offsets
    out['pts_open'] = out['open'] + offsets
    return out[columns]


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Fetch the exchange's daily futures file, month by month, into a folder of your own.")
    parser.add_argument('codes', nargs='+', help='contract codes as the exchange writes them (TX MTX TGF XIF ...), and put_call, usdtwd')
    parser.add_argument('--from', dest='first', required=True, help='first month, YYYY-MM')
    parser.add_argument('--to', dest='last', required=True, help='last month, YYYY-MM')
    parser.add_argument('--folder', default='data_cache', help='where the files are kept (default: data_cache)')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    written = download(args.codes, args.first, args.last, Path(args.folder))
    print(f'{len(written)} files fetched into {args.folder}/raw')


if __name__ == '__main__':
    main()
