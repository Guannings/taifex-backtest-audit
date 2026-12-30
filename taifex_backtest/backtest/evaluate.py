"""
What a backtest run made, from its daily equity.
"""
import numpy as np
import pandas as pd


def compute_sharpe_ratio(equity_series: pd.Series, risk_free_rate: float = 0.015, periods_per_year: int = 252) -> float:
    """The annualized Sharpe ratio: the mean daily return above the risk-free rate, over the standard deviation of
    daily returns, times the square root of the days in a year. 0 for a curve that never moved."""
    daily_returns = equity_series.pct_change().dropna()
    if len(daily_returns) < 2 or daily_returns.std() == 0:
        return 0.0
    excess_returns = daily_returns - risk_free_rate / periods_per_year
    return float(excess_returns.mean() / excess_returns.std() * np.sqrt(periods_per_year))


def compute_max_drawdown(equity_series: pd.Series) -> float:
    """The largest fall from an earlier high, as a negative share of that high."""
    peak = equity_series.cummax()
    return float(((equity_series - peak) / peak).min())
