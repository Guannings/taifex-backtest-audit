"""
Position sizing for the futures portfolio: the signals' contract counts, scaled to fit the margin budget.
"""
import logging
from typing import Dict, List, Optional

from ..config import StrategyConfig
from .signals import Signal

logger = logging.getLogger(__name__)


class PositionOptimizer:
    """Turns signals into contract counts that fit within the margin allowed.

    Each active signal asks for a number of contracts. If the margin they need together is more than the budget,
    all are scaled down in proportion (to at least one contract each), and a position that still does not fit is
    cut to one contract or dropped.
    """

    def __init__(self, config: Optional[StrategyConfig] = None):
        self.config = config or StrategyConfig()

    def optimize(
        self,
        signals: List[Signal],
        current_positions: Dict[str, int],
        capital: float,
        regime: str,
        margins: Optional[Dict[str, float]] = None,
    ) -> Dict[str, int]:
        """Size positions from signals within margin budget.

        Uses signal directions and target sizes directly, scaled to fit
        within available margin. Each active signal gets at least 1 contract.

        Args:
            signals: List of Signal objects from SignalGenerator
            current_positions: Current {symbol: num_contracts}
            capital: Current portfolio value (NT$)
            regime: Market regime string
            margins: The margin one contract of each symbol needs today (NT$)

        Returns:
            Dict of {symbol: target_contracts} (signed, negative = short)
        """
        margins = margins or {}
        active_signals = [s for s in signals if s.is_active]
        if not active_signals:
            logger.info("No active signals — flattening all positions")
            return {sym: 0 for sym in current_positions}

        # The targets replace what is held, so the whole budget is theirs. (The margin of the positions held used to
        # be taken off first, which counted it twice.)
        available_margin = capital * self.config.max_margin_utilization
        if available_margin <= 0:
            logger.warning("No margin available")
            return {sym: 0 for sym in current_positions}

        # Phase 1: assign each signal its target contracts (at least 1)
        target_positions = {}
        total_margin_needed = 0.0

        for sig in active_signals:
            n = max(1, abs(sig.target_contracts))
            margin_per = margins[sig.symbol]
            total_margin_needed += margin_per * n
            target_positions[sig.symbol] = {
                'contracts': n,
                'direction': 1 if sig.target_contracts >= 0 else -1,
                'margin_per': margin_per,
            }

        # Phase 2: scale down if total margin exceeds budget
        if total_margin_needed > available_margin:
            scale = available_margin / total_margin_needed
            for sym, info in target_positions.items():
                scaled = max(1, int(info['contracts'] * scale))
                info['contracts'] = scaled

        # Phase 3: final margin check — drop positions if still over budget
        running_margin = 0.0
        result = {}
        for sig in active_signals:
            info = target_positions[sig.symbol]
            contract_margin = info['margin_per'] * info['contracts']
            if running_margin + contract_margin > available_margin:
                # Try 1 contract
                if running_margin + info['margin_per'] <= available_margin:
                    info['contracts'] = 1
                    running_margin += info['margin_per']
                else:
                    info['contracts'] = 0
            else:
                running_margin += contract_margin
            result[sig.symbol] = info['direction'] * info['contracts']

        # Flatten positions not in active signals
        for sym in current_positions:
            if sym not in result:
                result[sym] = 0

        logger.info(f"Sized {len(result)} positions (regime={regime}, margin={running_margin/capital:.1%})")
        return result
