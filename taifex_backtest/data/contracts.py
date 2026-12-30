"""
The contracts the backtest trades: what one unit of price is worth, the tax on a trade, and the margin.

Every figure is from the Taiwan Futures Exchange's own pages or its daily file, as they stood on 28 December 2026:

    contract size, tick      each product's specification page under https://www.taifex.com.tw/cht/2/
    transaction tax          https://www.taifex.com.tw/cht/4/feeSchedules
    margins                  https://www.taifex.com.tw/cht/5/indexMarging and .../goldMargining
    changes of contract size the exchange's notices of 12 June and 1 July 2026, and the open interest in the daily
                             file, which on 6 July 2026 is some eight to ten times what it was on 3 July, at
                             prices within one per cent of that day's
    last trading days        the same specification pages, and the daily file: of the 168 months of each index
                             future that ended between 2013 and 2026, every one last traded on the first trading
                             day on or after its third Wednesday; the 83 months of the gold future last traded
                             between the 22nd and the 30th

Margin. The exchange sets a margin in NT$ per contract and revises it as prices move. A backtest over many years
cannot use today's amount for a day in 2015, so the margin here is a fixed share of contract value: the share that
the exchange's amount was of the contract's value on the day its table was last changed.
"""
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import pandas as pd

from .daily import the_20th, third_wednesday


@dataclass(frozen=True)
class ContractSpec:
    """One listed contract."""
    symbol: str               # the code in the exchange's daily file
    name: str
    category: str             # the product category the contest counted it under
    sizes: Tuple[Tuple[str, float], ...]   # (first day in force, NT$ per 1.0 of the quoted price), oldest first
    tick_size: float          # smallest price step
    tax_rate: float           # futures transaction tax: share of contract value, on each buy and each sell (the
                              # exchange rounds it to whole NT$ per contract; here it is not rounded, which is a
                              # difference of under NT$1 a contract)
    margin_rate: float        # initial margin as a share of contract value (see the note above)
    margin_basis: str         # the exchange's amount and the day it is from
    first_trading_day: str
    held_until: Callable[[str], pd.Timestamp] = third_wednesday   # the date from which a contract month is no
                              # longer held and the next one is (see `daily.continuous`)
    months_apart: int = 1     # calendar months from one contract month held to the next (the gold future: 2)

    def multiplier_on(self, day) -> float:
        """NT$ per 1.0 of the quoted price on `day`."""
        day = pd.Timestamp(day)
        value = self.sizes[0][1]
        for start, size in self.sizes:
            if day >= pd.Timestamp(start):
                value = size
        return value


CONTRACT_SPECS: Dict[str, ContractSpec] = {
    # The index future: used for the features, not traded by the strategy.
    'TX': ContractSpec(
        symbol='TX', name='TAIEX Futures', category='index_futures',
        sizes=(('1998-07-21', 200.0),), tick_size=1.0, tax_rate=0.00002,
        margin_rate=0.0770, margin_basis='NT$701,000 on a contract value of NT$9,103,200 (settlement 45,516) on 2026-08-12',
        first_trading_day='1998-07-21',
    ),
    'MTX': ContractSpec(
        symbol='MTX', name='Mini-TAIEX Futures', category='index_futures',
        sizes=(('2001-04-09', 50.0),), tick_size=1.0, tax_rate=0.00002,
        margin_rate=0.0770, margin_basis='NT$175,250 on a contract value of NT$2,275,800 (settlement 45,516) on 2026-08-12',
        first_trading_day='2001-04-09',
    ),
    # Quoted in NT$ per 台錢 (3.75 g). The contract was 10 Taiwan taels (100 台錢) until it was cut to 1 tael.
    'TGF': ContractSpec(
        symbol='TGF', name='NT Dollar Gold Futures', category='gold_futures',
        sizes=(('2008-01-28', 100.0), ('2026-07-06', 10.0)), tick_size=0.5, tax_rate=0.0000025,
        margin_rate=0.1346, margin_basis='NT$22,000 on a contract value of NT$163,450 (settlement 16,345) on 2026-07-06',
        first_trading_day='2008-01-28', held_until=the_20th, months_apart=2,
    ),
    # The sub-index of stocks outside finance and electronics. NT$100 a point until it was cut to NT$10.
    'XIF': ContractSpec(
        symbol='XIF', name='Non-Finance Non-Electronics Sub-Index Futures', category='sector_futures',
        sizes=(('2007-10-08', 100.0), ('2026-07-06', 10.0)), tick_size=1.0, tax_rate=0.00002,
        margin_rate=0.0622, margin_basis='NT$10,000 on a contract value of NT$160,780 (settlement 16,078) on 2026-08-12',
        first_trading_day='2007-10-08',
    ),
}


def contract_value(symbol: str, price: float, day, contracts: int = 1) -> float:
    """What `contracts` of `symbol` are worth at `price` on `day`, in NT$."""
    return CONTRACT_SPECS[symbol].multiplier_on(day) * price * abs(contracts)


def margin_required(symbol: str, price: float, day, contracts: int = 1) -> float:
    """The initial margin `contracts` of `symbol` need at `price` on `day`, in NT$."""
    return CONTRACT_SPECS[symbol].margin_rate * contract_value(symbol, price, day, contracts)
