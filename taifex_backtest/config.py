"""
The strategy's settings.

The values of the risk limits, the rebalancing rules and the model were chosen for the contest by trying settings on
2020, 2022 and 2024-25 (one round of that tuning also ranked the model's settings by their lowest Sharpe ratio over
four periods, 2018-19 being the fourth). They are kept as they were chosen; see the README for what that means for
those periods.
"""
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass
class StrategyConfig:
    """Settings of the contest strategy and of its backtest."""

    # --- Capital & Margin ---
    initial_capital: float = 2_000_000.0       # NT$2M virtual capital
    margin_safety_buffer: float = 0.30         # Keep risk indicator above 30% (25% = forced liquidation)
    max_margin_utilization: float = 0.75       # Never use more than 75% of available margin

    # --- Risk Limits ---
    stop_loss_drawdown: float = 0.08            # Close all when DD from peak exceeds 8% (dynamic: widens to 16% in high vol)
    max_position_margin_pct: float = 0.25      # No single position's margin above 25% of capital

    # --- Adaptive Rebalancing ---
    min_rebalance_days: int = 10               # Minimum cooldown between rebalances
    max_rebalance_days: int = 18               # Maximum interval (force rebalance)
    drawdown_rebalance_threshold: float = 0.04 # Rebalance if DD from peak > 4% (early adjustment beats full stop)
    ml_prob_change_threshold: float = 1.0      # Disabled — DD trigger is sufficient

    # --- Regime Classifier ---
    ml_threshold: float = 0.55                 # Confidence threshold for regime classification
    xgb_n_estimators: int = 50
    xgb_max_depth: int = 3
    xgb_learning_rate: float = 0.05
    walk_forward_initial_years: int = 5
    walk_forward_step_months: int = 6
    xgb_seeds: Tuple[int, int, int] = (42, 123, 7)   # the three boosted models differ only in their seed
    tree_seed: int = 99
    # Trading days left out between the last day trained on and the first day predicted. None means as many as a
    # label looks ahead (42), which is what keeps the future out of the training. The contest version had 0; the
    # study runs that once more, to show what it was worth.
    label_gap_days: Optional[int] = None
    # A day is labelled "up" over a span when the index gains more than this over it (in log return): see
    # `strategy.regime.UP_BY_MORE_THAN`. The study runs once with the sign turned, to show what one label is worth.
    label_margin: float = 1e-9
    # Inputs of the model to hold at zero, by name (see `data.features`). The contest version had no source for
    # 'put_call_ratio' and 'term_structure_slope'; the study runs that once more as well.
    inputs_left_out: Tuple[str, ...] = ()

    # --- Feature Engineering ---
    sma_lookback: int = 200
    momentum_lookback: int = 21
    volatility_lookback: int = 60
    vol_momentum_lookback: int = 21

    # --- Transaction Costs ---
    # The transaction tax is the exchange's own figure per product (data/contracts.py). The fee is the broker's, which
    # differs from one broker to the next; this is an assumption.
    futures_fee_per_contract: float = 20.0     # NT$ per contract and side
    slippage_ticks: int = 1                    # each fill one tick worse than the opening price

    # --- Backtest ---
    risk_free_rate: float = 0.015              # Taiwan 1-year rate (~1.5%)

    # --- Which contract stands for each product category ---
    legs: Dict[str, str] = field(default_factory=lambda: {
        'index_futures': 'MTX',
        'gold_futures': 'TGF',
        'sector_futures': 'XIF',
    })
