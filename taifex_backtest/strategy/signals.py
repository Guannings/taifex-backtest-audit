"""
Signals: for each product category, a direction and a number of contracts, given the regime.

Three categories are traded here: the mini index future, the NT dollar gold future, and the future on the sub-index of
stocks outside finance and electronics. The contest version named three more, and none of them can be backtested
from the exchange's daily futures file:

- Index options ("sell a strangle", "buy puts"). They were held as one signed number of a contract called TXO with no
  strike, no expiry and no option price, and valued as a straight line in the index. An option is not that.
- A USD/TWD future, as a hedge against foreign selling. The exchange lists no such contract; the code it was given,
  UDF, is the exchange's future on the Dow Jones index.
- A "generic stock future". That is not a contract either. A real single-stock future would need the adjustments
  the exchange makes to it at each dividend and corporate action, which the daily file does not carry.

The sector future is the contract the contest version traded under the name "Mid-Cap 100": its code, XIF, is the
sub-index future. A Mid-Cap 100 future exists (M1F) but was first traded on 9 December 2024.
"""
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..config import StrategyConfig

logger = logging.getLogger(__name__)


class Direction(Enum):
    LONG = 1
    SHORT = -1
    FLAT = 0


@dataclass
class Signal:
    """A trading signal for a specific contract."""
    symbol: str
    category: str
    direction: Direction
    strength: float          # 0.0 to 1.0
    target_contracts: int    # Desired number of contracts (signed)
    rationale: str
    conviction: float = 0.5  # 0.0 to 1.0 — scales position size

    @property
    def is_active(self) -> bool:
        return self.direction != Direction.FLAT and self.strength > 0


class SignalGenerator:
    """Generate trading signals per product category from the regime.

        TRENDING  → with the 21-day momentum, in the index and the sector future; a little gold
        VOLATILE  → a small index position by institutional flow; gold; nothing in the sector future
        QUIET     → small long positions
        CRASH     → short the index and the sector future; gold

    Which contract stands for a category is in `config.legs`.
    """

    def __init__(self, config: Optional[StrategyConfig] = None):
        self.config = config or StrategyConfig()
        self.symbols = dict(self.config.legs)

    def generate(
        self,
        regime: str,
        ml_prob: float,
        taiex_price: float,
        momentum_21d: float,
        realized_vol: float,
        institutional_flow: float,
        put_call_ratio: float,
        capital: float,
        margins: Optional[Dict[str, float]] = None,
        regime_days: int = 1,
    ) -> List[Signal]:
        """Generate signals for all active categories.

        Args:
            regime: 'TRENDING', 'VOLATILE', 'QUIET', or 'CRASH'
            ml_prob: Bull probability from regime classifier
            taiex_price: Current TAIEX index level
            momentum_21d: 21-day TAIEX return
            realized_vol: Current annualized volatility
            institutional_flow: Institutional net buy/sell z-score
            put_call_ratio: Put/call ratio z-score
            capital: Current portfolio value (NT$)
            margins: The margin one contract of each symbol needs today (NT$)
            regime_days: How many days current regime has lasted

        Returns:
            List of Signal objects for each product category.
        """
        # Conviction ladder from ML classifier probability distance
        # High |prob - 0.5| = classifier is confident → bigger positions
        # Near 0.5 = uncertain → minimal positions (category coverage only)
        ml_distance = abs(ml_prob - 0.5) * 2  # 0 at neutral, 1 at extreme
        mom_conviction = min(1.0, abs(momentum_21d) * 10)
        flow_conviction = min(1.0, abs(institutional_flow) / 2)
        regime_duration_factor = min(1.0, regime_days / 10)
        conviction = (
            0.40 * ml_distance       # Classifier confidence is primary driver
            + 0.25 * mom_conviction
            + 0.15 * flow_conviction
            + 0.20 * regime_duration_factor
        )

        margins = margins or {}
        signals = []
        if 'index_futures' in self.symbols:
            signals.extend(self._index_futures_signals(
                regime, ml_prob, momentum_21d, institutional_flow, capital,
                conviction, margins))
        if 'gold_futures' in self.symbols:
            signals.extend(self._gold_futures_signals(
                regime, realized_vol, capital, conviction))
        if 'sector_futures' in self.symbols:
            signals.extend(self._sector_futures_signals(
                regime, momentum_21d, capital, conviction))

        active = [s for s in signals if s.is_active]
        logger.info(
            f"Generated {len(active)}/{len(signals)} active signals "
            f"(regime={regime}, conviction={conviction:.2f})"
        )
        return signals

    def _index_futures_signals(
        self, regime: str, ml_prob: float, momentum: float,
        institutional_flow: float, capital: float,
        conviction: float = 0.5,
        margins: Optional[Dict[str, float]] = None,
    ) -> List[Signal]:
        """Index futures: trend following with momentum."""
        symbol = self.symbols['index_futures']
        max_contracts = self._max_contracts(capital, (margins or {}).get(symbol))

        if regime == 'CRASH':
            direction = Direction.SHORT
            strength = 0.8
            n_contracts = max(1, int(max_contracts * 0.3))
        elif regime == 'TRENDING':
            direction = Direction.LONG if momentum > 0 else Direction.SHORT
            strength = min(1.0, abs(momentum) * 10 + max(0, institutional_flow * 0.2))
            n_contracts = max(1, int(max_contracts * strength * 0.5))
        elif regime == 'VOLATILE':
            direction = Direction.LONG if institutional_flow > 0.5 else Direction.SHORT
            strength = 0.3
            n_contracts = max(1, int(max_contracts * 0.2))
        else:  # QUIET
            direction = Direction.LONG if ml_prob > 0.55 else Direction.FLAT
            strength = 0.2
            n_contracts = max(1, int(max_contracts * 0.15))

        n_contracts = self._apply_conviction(n_contracts, conviction)
        signed = n_contracts * direction.value
        return [Signal(
            symbol=symbol, category='index_futures', direction=direction,
            strength=strength, target_contracts=signed, conviction=conviction,
            rationale=f'{regime}: mom={momentum:.3f}, inst={institutional_flow:.2f}',
        )]

    def _gold_futures_signals(
        self, regime: str, vol: float, capital: float,
        conviction: float = 0.5,
    ) -> List[Signal]:
        """Gold futures: safe haven in volatile/defensive regimes."""
        if regime == 'CRASH':
            direction = Direction.LONG
            strength = 0.9
            n_contracts = 3
        elif regime == 'VOLATILE':
            direction = Direction.LONG
            strength = 0.6
            n_contracts = 2
        elif regime == 'TRENDING':
            direction = Direction.LONG
            strength = 0.2
            n_contracts = 1
        else:  # QUIET
            direction = Direction.LONG
            strength = 0.3
            n_contracts = 1

        n_contracts = self._apply_conviction(n_contracts, conviction)
        return [Signal(
            symbol=self.symbols['gold_futures'], category='gold_futures', direction=direction,
            strength=strength, target_contracts=n_contracts * direction.value,
            conviction=conviction,
            rationale=f'{regime}: gold, vol={vol:.3f}',
        )]

    def _sector_futures_signals(
        self, regime: str, momentum: float, capital: float,
        conviction: float = 0.5,
    ) -> List[Signal]:
        """The sector index future (the contest version called this leg "mid-cap"): with momentum, short in a crash."""
        if regime == 'CRASH':
            direction = Direction.SHORT
            strength = 0.5
            n_contracts = 1
        elif regime == 'TRENDING':
            direction = Direction.LONG if momentum > 0 else Direction.SHORT
            strength = 0.4
            n_contracts = 2
        elif regime == 'QUIET':
            direction = Direction.LONG
            strength = 0.3
            n_contracts = 1
        else:  # VOLATILE
            direction = Direction.FLAT
            strength = 0.0
            n_contracts = 0

        n_contracts = self._apply_conviction(n_contracts, conviction)
        return [Signal(
            symbol=self.symbols['sector_futures'], category='sector_futures', direction=direction,
            strength=strength, target_contracts=n_contracts * direction.value,
            conviction=conviction,
            rationale=f'{regime}: sector mom={momentum:.3f}',
        )]

    @staticmethod
    def _max_contracts(capital: float, margin: Optional[float], utilization: float = 0.1) -> int:
        """The most contracts whose margin fits in `utilization` of capital (at least one)."""
        if not margin or margin <= 0:
            return 1
        return max(1, int(capital * utilization / margin))

    @staticmethod
    def _apply_conviction(base_contracts: int, conviction: float) -> int:
        """Scale contract count by conviction (0.75x to 1.25x of base).

        Conservative scaling to avoid overleveraging on daily-only data.
        """
        if base_contracts == 0:
            return 0
        scaled = base_contracts * (0.75 + 0.5 * conviction)
        return max(1, int(scaled))
