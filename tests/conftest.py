"""Fixtures shared by the tests. The invented prices are in `invented.py`."""
import pytest

from invented import around, day_values, market, month_levels, opening, put_day_files, put_files, with_another_future, with_other_values

INDEX_STEP = 0.002   # each later month of the invented index future trades 0.2% above the one before it


def write_market(folder, index, other_future_after=None, day_files=True, no_open_on=()):
    """Write an invented market into `folder` as the exchange's files: the index future (TX, and MTX at the same
    prices), a gold future and a sector future on prices of their own, and the two day files. Every day opens at a
    price that is not its settlement (see `invented.opening`). The gold future stops trading late in the month and
    prints a settlement on its last day, as the real one does. On a day in `no_open_on` the sector future does not
    trade. Every contract and both day files have a row on each of the index's days, a Saturday among them when the
    index has one (`invented.with_a_saturday`).

    With `other_future_after`, everything that is not the index (which the caller changes itself) takes another path
    after that day, and the contract months first listed after it trade at other levels than they would have.
    """
    n, first = len(index), index.index[0].strftime('%Y-%m-%d')
    gold = around(market(days=n, seed=5, start=first), 6500)
    sector = around(market(days=n, seed=7, start=first), 12000)
    if not gold.index.equals(index.index):      # the index has a day that is no weekday: the others trade on its days
        gold, sector = gold.set_axis(index.index), sector.set_axis(index.index)
    put_call, dollar = day_values(index.index, 'put_call'), day_values(index.index, 'usdtwd')
    levels = {code: month_levels(index, step) for code, step in [('TX', INDEX_STEP), ('TGF', 0.004), ('XIF', -0.003)]}
    if other_future_after is not None:
        day = other_future_after
        gold, sector = with_another_future(gold, day, seed=98), with_another_future(sector, day, seed=97)
        put_call, dollar = with_other_values(put_call, day), with_other_values(dollar, day)
        for code, bump in [('TX', 0.011), ('TGF', -0.007), ('XIF', 0.009)]:
            # a month is first listed at most three months before it expires: those listed by `day` keep their level
            new = [m for m in sorted(levels[code]) if m > (day.to_period('M') + 3)]
            levels[code] = {**levels[code], **{m: levels[code][m] + bump * (i + 1) for i, m in enumerate(new)}}
    put_files(folder, index, 'TX', levels=levels['TX'], listed=2, opens=opening(index))     # with the gap the real files have: see `exchange_files`
    put_files(folder, index, 'MTX', levels=levels['TX'], listed=2, opens=opening(index))
    put_files(folder, gold, 'TGF', levels=levels['TGF'], opens=opening(gold), like='gold')
    put_files(folder, sector, 'XIF', levels=levels['XIF'], opens=opening(sector), no_open_on=no_open_on)
    if day_files:
        put_day_files(folder, put_call)
        put_day_files(folder, dollar)
    return folder


@pytest.fixture
def small_config():
    """The strategy's settings with a model small enough to train in a moment."""
    from taifex_backtest.config import StrategyConfig
    return StrategyConfig(xgb_n_estimators=12, walk_forward_initial_years=3)


@pytest.fixture
def invented_market(tmp_path):
    """A market of invented prices, written out as the exchange's files and read back the way real ones are.
    `invented_market(prices)` uses `prices` for the index; see `write_market` for the rest."""
    from taifex_backtest.backtest.engine import Market
    made = {'n': 0}
    def make(index=None, days=2300, start='2018-06-01', **how):
        made['n'] += 1
        index = around(market(days=days, seed=0, start=start), 15000) if index is None else index
        return Market.from_folder(write_market(tmp_path / f"market{made['n']}", index, **how), ['MTX', 'TGF', 'XIF'])
    return make
