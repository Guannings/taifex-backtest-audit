"""
The book of open positions: what is held, what it has made, and how much margin it ties up.

Two prices are kept per position. Profit and loss is counted on the points series, which has no jump where one
contract month is exchanged for the next (see `data.daily.continuous`). Contract value and margin are counted on the
real price of the month held.
"""
import logging
from dataclasses import dataclass
from typing import Dict, Optional, Set

import pandas as pd

from ..config import StrategyConfig
from ..data.contracts import CONTRACT_SPECS

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """An open position in a single contract."""
    symbol: str
    quantity: int            # Signed: positive = long, negative = short
    avg_entry_price: float   # in points (the series without roll jumps)
    multiplier: float        # NT$ per point, as in force on the current day
    current_price: float = 0.0   # in points
    real_price: float = 0.0      # the price of the month held, for contract value and margin

    @property
    def unrealized_pnl(self) -> float:
        return (self.current_price - self.avg_entry_price) * self.quantity * self.multiplier

    @property
    def notional(self) -> float:
        return self.multiplier * self.real_price * abs(self.quantity)

    @property
    def margin_required(self) -> float:
        return CONTRACT_SPECS[self.symbol].margin_rate * self.notional


class PortfolioTracker:
    """Tracks positions, profit and loss, margin, and what the contest counted (categories and days traded)."""

    def __init__(self, config: Optional[StrategyConfig] = None):
        self.config = config or StrategyConfig()
        self.positions: Dict[str, Position] = {}
        self.realized_pnl: float = 0.0
        self.total_fees: float = 0.0
        self.categories_traded: Set[str] = set()
        self.trading_days: Set[str] = set()
        self.day: Optional[pd.Timestamp] = None

    @property
    def equity(self) -> float:
        unrealized = sum(p.unrealized_pnl for p in self.positions.values())
        return self.config.initial_capital + self.realized_pnl + unrealized - self.total_fees

    @property
    def total_margin_used(self) -> float:
        return sum(p.margin_required for p in self.positions.values())

    @property
    def margin_utilization(self) -> float:
        eq = self.equity
        if eq <= 0:
            return 1.0
        return self.total_margin_used / eq

    @property
    def risk_indicator(self) -> float:
        """Equity over margin in use: the exchange liquidates an account that falls to 25%."""
        margin = self.total_margin_used
        if margin <= 0:
            return float('inf')
        return self.equity / margin

    @property
    def num_categories_traded(self) -> int:
        return len(self.categories_traded)

    @property
    def num_trading_days(self) -> int:
        return len(self.trading_days)

    def start_day(self, day) -> None:
        """Move to `day`. Where the exchange changed a contract's size that morning, a position is converted as the
        exchange converted it: so many times more contracts of so many times less each, worth the same."""
        self.day = pd.Timestamp(day)
        for pos in self.positions.values():
            now = CONTRACT_SPECS[pos.symbol].multiplier_on(self.day)
            if now != pos.multiplier:
                pos.quantity = int(round(pos.quantity * pos.multiplier / now))
                pos.multiplier = now

    def update_prices(self, points: Dict[str, float], real: Dict[str, float]) -> None:
        """Mark every open position: `points` for profit and loss, `real` for contract value and margin."""
        for sym, pos in self.positions.items():
            if sym in points:
                pos.current_price = points[sym]
            if sym in real:
                pos.real_price = real[sym]

    def record_fill(
        self,
        symbol: str,
        side: str,
        quantity: int,
        fill_price: float,
        real_price: float,
        fee: float = 0.0,
        trade_date: Optional[str] = None,
    ) -> None:
        """Record a trade of `quantity` contracts ('B' buys, 'S' sells) at `fill_price` in points, on the current day."""
        signed_qty = quantity if side == 'B' else -quantity
        self.total_fees += fee
        spec = CONTRACT_SPECS[symbol]
        day = self.day if self.day is not None else pd.Timestamp(trade_date)
        multiplier = spec.multiplier_on(day)
        self.categories_traded.add(spec.category)
        if trade_date:
            self.trading_days.add(trade_date)

        pos = self.positions.get(symbol)
        if pos is None:
            self.positions[symbol] = Position(symbol, signed_qty, fill_price, multiplier, fill_price, real_price)
            return

        old_qty = pos.quantity
        new_qty = old_qty + signed_qty
        pos.real_price = real_price
        if (old_qty > 0) == (signed_qty > 0):
            # Adding to the position: the entry price becomes the average
            pos.avg_entry_price = (pos.avg_entry_price * abs(old_qty) + fill_price * abs(signed_qty)) / abs(new_qty)
            pos.quantity = new_qty
            pos.current_price = fill_price
            return

        # Closing some or all of it, and perhaps opening the other way
        closed = min(abs(old_qty), abs(signed_qty))
        direction = 1 if old_qty > 0 else -1
        self.realized_pnl += (fill_price - pos.avg_entry_price) * closed * direction * multiplier
        if new_qty == 0:
            del self.positions[symbol]
        elif (new_qty > 0) == (old_qty > 0):
            pos.quantity = new_qty
            pos.current_price = fill_price
        else:
            self.positions[symbol] = Position(symbol, new_qty, fill_price, multiplier, fill_price, real_price)

    def get_current_positions_dict(self) -> Dict[str, int]:
        return {sym: pos.quantity for sym, pos in self.positions.items()}
