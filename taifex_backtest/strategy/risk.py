"""
The limits a set of target positions has to fit before it is traded: how much margin one position may take, and how
much all of them together.
"""
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..config import StrategyConfig

logger = logging.getLogger(__name__)


@dataclass
class RiskReport:
    """What the checks found."""
    approved: bool
    margin_utilization: float
    risk_indicator: float
    violations: List[str] = field(default_factory=list)


class RiskManager:
    """Checks on proposed positions, and the cut that makes them pass.

        1. Margin of all positions together within the limit (75% of capital by default)
        2. Risk indicator (equity over margin) above the safety buffer (the exchange liquidates at 25%)
        3. No single position taking more than its share of capital in margin (25% by default)

    `margins` is the margin one contract of each symbol needs on the day in question, in NT$.
    """

    def __init__(self, config: Optional[StrategyConfig] = None):
        self.config = config or StrategyConfig()

    def check(self, target_positions: Dict[str, int], margins: Dict[str, float], capital: float, equity: float) -> RiskReport:
        """Say whether `target_positions` (signed contract counts) keep within the limits."""
        cfg = self.config
        violations = []
        needed = {sym: margins[sym] * abs(qty) for sym, qty in target_positions.items() if qty != 0}
        total_margin = sum(needed.values())
        margin_util = total_margin / capital if capital > 0 else 1.0
        risk_indicator = equity / total_margin if total_margin > 0 else float('inf')

        if margin_util > cfg.max_margin_utilization:
            violations.append(f"Margin utilization {margin_util:.1%} exceeds limit {cfg.max_margin_utilization:.1%}")
        if risk_indicator < cfg.margin_safety_buffer:
            violations.append(f"Risk indicator {risk_indicator:.1%} below safety buffer {cfg.margin_safety_buffer:.1%}")
        for sym, margin in needed.items():
            share = margin / capital if capital > 0 else 1.0
            if share > cfg.max_position_margin_pct:
                violations.append(f"{sym}: margin {share:.1%} of capital exceeds {cfg.max_position_margin_pct:.1%}")

        return RiskReport(approved=not violations, margin_utilization=margin_util, risk_indicator=risk_indicator, violations=violations)

    def fit(self, target_positions: Dict[str, int], margins: Dict[str, float], capital: float) -> Dict[str, int]:
        """`target_positions` cut down until they pass `check`.

        First each position is cut to the contracts its share of capital allows in margin; then, if all together
        still need more margin than the limit, every one is scaled down by the same proportion (rounding towards
        zero, so a small position can come out as none).
        """
        cfg = self.config
        fitted = {}
        for sym, qty in target_positions.items():
            if qty == 0:
                fitted[sym] = 0
                continue
            per_contract = margins[sym]
            most = int(capital * cfg.max_position_margin_pct // per_contract) if per_contract > 0 else abs(qty)
            fitted[sym] = (1 if qty > 0 else -1) * min(abs(qty), max(0, most))

        total = sum(margins[sym] * abs(qty) for sym, qty in fitted.items() if qty != 0)
        limit = capital * cfg.max_margin_utilization
        if total > limit and total > 0:
            scale = limit / total
            fitted = {sym: int(qty * scale) for sym, qty in fitted.items()}

        for sym, qty in target_positions.items():
            if fitted[sym] != qty:
                logger.info(f"Cut {sym}: {qty} -> {fitted[sym]}")
        return fitted
