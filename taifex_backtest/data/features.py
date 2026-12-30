"""
The model's inputs: thirteen numbers a day, each made from that day and the days before it.

Twelve are made from the exchange's files: seven from the index future's own prices, one from the spread between its
two nearest months, one from the put/call ratio of the index options, and three from the gold future and the US
dollar rate (one of them gold against the index). The thirteenth, the net position of institutions, the exchange
serves for the last three years only; nothing here fetches it, and it stays at zero unless a series is given.
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

from ..config import StrategyConfig

logger = logging.getLogger(__name__)


def rolling_z(series: pd.Series, window: int = 60) -> pd.Series:
    """How far a day's value stands from the mean of the `window` days ending on it, in their standard deviations,
    held within -3 and 3.

    A day without a value in the window is passed over, as long as three quarters of the window's days have one: one
    missing day must not blank the 59 after it. (The day itself then has no value here; `compute_features` gives it
    the day before's.) A series that did not move at all in the window says nothing: 0.
    """
    enough = window * 3 // 4
    mean = series.rolling(window, min_periods=enough).mean()
    std = series.rolling(window, min_periods=enough).std()
    z = (series - mean) / std.replace(0, np.nan)
    z = z.mask((std == 0) & series.notna(), 0.0).clip(-3, 3)
    z.iloc[:window - 1] = np.nan    # and no value before the series is `window` days long
    return z


class FeatureEngineer:
    """Computes the model's thirteen inputs.

        1. realized_vol          the index future's volatility over 60 days, annualized
        2. vol_momentum          the change of that volatility over 21 days
        3. trend_score           how far the price stands above its 200-day average, in per cent
        4. momentum_21d          the 21-day return
        5. institutional_flow    institutions' net position, against its last 60 days (not fed: see above)
        6. put_call_ratio        puts traded over calls traded, against its last 60 days
        7. term_structure_slope  the next contract month minus the one held, against its last 60 days
        8. gold_momentum         the gold future's 21-day return
        9. fx_momentum           the 21-day change of the US dollar in NT dollars
       10. cross_asset_corr      the 60-day correlation of gold's and the index future's daily changes
       11. rsi_14                the 14-day relative strength index, from 0 to 1
       12. max_drawdown_21d      how far the price stands below its highest of the last 21 days
       13. momentum_5d           the 5-day return
    """

    FEATURE_NAMES = [
        'realized_vol',
        'vol_momentum',
        'trend_score',
        'momentum_21d',
        'institutional_flow',
        'put_call_ratio',
        'term_structure_slope',
        'gold_momentum',
        'fx_momentum',
        'cross_asset_corr',
        'rsi_14',
        'max_drawdown_21d',
        'momentum_5d',
    ]

    def __init__(self, config: Optional[StrategyConfig] = None):
        self.config = config or StrategyConfig()

    def compute_features(
        self,
        taiex_prices: pd.Series,
        institutional_net: Optional[pd.Series] = None,
        put_call_ratio: Optional[pd.Series] = None,
        front_month_price: Optional[pd.Series] = None,
        back_month_price: Optional[pd.Series] = None,
        gold_prices: Optional[pd.Series] = None,
        fx_prices: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """The thirteen inputs for every day of `taiex_prices` on which all of them can be made.

        Args:
            taiex_prices: the index future's daily price on one scale across its contract months
            institutional_net: institutions' daily net position, if there is such a series
            put_call_ratio: puts traded over calls traded, by day
            front_month_price, back_month_price: the settlement of the month held and of the month after it
            gold_prices: the gold future's daily price, on one scale across its months
            fx_prices: NT dollars for one US dollar, by day

        An input whose series is not given is 0 on every day.
        """
        features = pd.DataFrame(index=taiex_prices.index)

        # 1. Realized Volatility (annualized, 60-day window)
        log_returns = np.log(taiex_prices / taiex_prices.shift(1))
        features['realized_vol'] = log_returns.rolling(
            self.config.volatility_lookback
        ).std() * np.sqrt(252)

        # 2. Volatility Momentum (vol change over 21 days)
        vol_shifted = features['realized_vol'].shift(self.config.vol_momentum_lookback)
        features['vol_momentum'] = (
            (features['realized_vol'] / vol_shifted.replace(0, np.nan)) - 1
        ).clip(-0.5, 0.5)

        # 3. Trend Score: (price - 200-SMA) / 200-SMA * 100
        sma_200 = taiex_prices.rolling(self.config.sma_lookback).mean()
        features['trend_score'] = (
            (taiex_prices - sma_200) / sma_200
        ) * 100.0

        # 4. Momentum (21-day return)
        features['momentum_21d'] = taiex_prices.pct_change(
            self.config.momentum_lookback
        ).clip(-0.2, 0.2)

        # 5. Institutional Flow (normalized to rolling z-score)
        if institutional_net is not None:
            features['institutional_flow'] = rolling_z(institutional_net)
        else:
            features['institutional_flow'] = 0.0

        # 6. Put/Call Ratio (contrarian: high P/C = bearish crowd = potential bullish)
        if put_call_ratio is not None:
            features['put_call_ratio'] = rolling_z(put_call_ratio)
        else:
            features['put_call_ratio'] = 0.0

        # 7. Term Structure Slope (back month - front month, normalized)
        if front_month_price is not None and back_month_price is not None:
            features['term_structure_slope'] = rolling_z(back_month_price - front_month_price)
        else:
            features['term_structure_slope'] = 0.0

        # 8. Gold Momentum (21-day return of gold price)
        if gold_prices is not None:
            gold_aligned = gold_prices.reindex(taiex_prices.index).ffill()
            features['gold_momentum'] = gold_aligned.pct_change(21).clip(-0.2, 0.2)
        else:
            features['gold_momentum'] = 0.0

        # 9. FX Momentum (21-day return of USD/TWD)
        if fx_prices is not None:
            fx_aligned = fx_prices.reindex(taiex_prices.index).ffill()
            features['fx_momentum'] = fx_aligned.pct_change(21).clip(-0.1, 0.1)
        else:
            features['fx_momentum'] = 0.0

        # 10. Cross-Asset Correlation (rolling 60-day correlation between TAIEX and gold)
        if gold_prices is not None:
            gold_ret = gold_aligned.pct_change()
            taiex_ret = taiex_prices.pct_change()
            features['cross_asset_corr'] = gold_ret.rolling(60).corr(taiex_ret)
        else:
            features['cross_asset_corr'] = 0.0

        # 11. RSI-14 (mean-reversion signal: >70 = overbought, <30 = oversold)
        delta = taiex_prices.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        features['rsi_14'] = (100 - 100 / (1 + rs)) / 100.0  # Normalize to [0, 1]

        # 12. Max drawdown over last 21 days (crash risk indicator)
        rolling_max = taiex_prices.rolling(21).max()
        features['max_drawdown_21d'] = (
            (taiex_prices - rolling_max) / rolling_max
        ).clip(-0.3, 0)

        # 13. Short-term momentum (5-day return, more responsive than 21-day)
        features['momentum_5d'] = taiex_prices.pct_change(5).clip(-0.1, 0.1)

        # Clean up. A gap is filled from the day before it. The first days, where the long windows are not full
        # yet, are dropped: filling them backwards would give them values from days that had not happened.
        features = features.replace([np.inf, -np.inf], np.nan).ffill().dropna()

        logger.info(f"Computed {len(self.FEATURE_NAMES)} features, "
                    f"{len(features)} observations")
        return features

    def compute_sma_200(self, taiex_prices: pd.Series) -> pd.Series:
        """The 200-day average of the price."""
        return taiex_prices.rolling(self.config.sma_lookback).mean()

    def compute_above_sma(self, taiex_prices: pd.Series) -> pd.Series:
        """Whether the price stands above its 200-day average."""
        sma = self.compute_sma_200(taiex_prices)
        return taiex_prices > sma

    def compute_returns(self, prices: pd.Series) -> pd.Series:
        """Daily log returns."""
        return np.log(prices / prices.shift(1)).dropna()
