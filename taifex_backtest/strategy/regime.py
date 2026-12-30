"""
The model and the regime read from it.

Three boosted-tree models that differ only in their seed, and one shallow tree, are trained to say whether the index
will be up over both the next 10 and the next 42 trading days. They are retrained every six months on all the days
before, and each retraining predicts the six months after it (walk-forward). The regime of a day is then read from
the model's probability, the 200-day average, volatility and the 21-day return.
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

from ..config import StrategyConfig

logger = logging.getLogger(__name__)

# The four regimes
REGIMES = ('TRENDING', 'VOLATILE', 'QUIET', 'CRASH')

# A day's label looks this many trading days ahead (it is 1 when the index is up over both spans).
LABEL_HORIZONS = (10, 42)
# "Up" means up by more than this (in log return). A price that ends a span exactly where it began gives a sum of
# returns that is zero but for rounding, and the sign of rounding is not a market move: such a day is not "up".
# The smallest real move, one tick on an index of 50,000, is 2e-5.
UP_BY_MORE_THAN = 1e-9
# The volatility line between QUIET and VOLATILE before any history is in.
DEFAULT_VOL_THRESHOLD = 0.25


def forward_labels(returns: pd.Series, up_by_more_than: float = UP_BY_MORE_THAN) -> pd.Series:
    """1.0 where the index is up over both the next 10 and the next 42 trading days, 0.0 where it is not (unchanged
    counts as not up), and NaN where those days are not all in the sample yet: such a day has no label, and must
    not be given one."""
    ahead = [returns.rolling(h).sum().shift(-h) for h in LABEL_HORIZONS]
    known = ahead[0].notna() & ahead[1].notna()
    return ((ahead[0] > up_by_more_than) & (ahead[1] > up_by_more_than)).astype(float).where(known)


class TAIEXRegimeClassifier:
    """The walk-forward model and the four regimes.

    The probability is 70% the average of three boosted-tree models (the direction some inputs may push it in is
    fixed beforehand) and 30% a tree two levels deep.

    Regimes, in the order they are tested:
        CRASH     the index down more than 5% in 21 days and volatility above 30%
        TRENDING  price above its 200-day average and the probability above `ml_threshold`
        VOLATILE  volatility above its line for the day, or price below the average with a probability under 0.45
        QUIET     anything else
    """

    def __init__(self, config: Optional[StrategyConfig] = None):
        self.config = config or StrategyConfig()

        if XGBClassifier is None:
            raise ImportError("xgboost is required: pip install xgboost")

        # Model A: The Aggressor (XGBoost)
        # Monotonic constraints for 13 Taiwan features:
        #   realized_vol(-1), vol_momentum(-1), trend_score(+1),
        #   momentum_21d(+1), institutional_flow(+1),
        #   put_call_ratio(0), term_structure_slope(0),
        #   gold_momentum(0), fx_momentum(0), cross_asset_corr(0),
        #   rsi_14(0), max_drawdown_21d(+1), momentum_5d(+1)
        self.model_alpha = XGBClassifier(
            n_estimators=self.config.xgb_n_estimators,
            max_depth=self.config.xgb_max_depth,
            learning_rate=self.config.xgb_learning_rate,
            monotone_constraints=(-1, -1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1),
            subsample=0.7,
            colsample_bytree=0.7,
            reg_lambda=1.0,
            random_state=self.config.xgb_seeds[0],
            n_jobs=-1,
        )

        # Model A2: Second XGBoost with different seed (3-seed ensemble)
        self.model_alpha2 = XGBClassifier(
            n_estimators=self.config.xgb_n_estimators,
            max_depth=self.config.xgb_max_depth,
            learning_rate=self.config.xgb_learning_rate,
            monotone_constraints=(-1, -1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1),
            subsample=0.7,
            colsample_bytree=0.7,
            reg_lambda=1.0,
            random_state=self.config.xgb_seeds[1],
            n_jobs=-1,
        )

        # Model A3: Third XGBoost with different seed (3-seed ensemble)
        self.model_alpha3 = XGBClassifier(
            n_estimators=self.config.xgb_n_estimators,
            max_depth=self.config.xgb_max_depth,
            learning_rate=self.config.xgb_learning_rate,
            monotone_constraints=(-1, -1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1),
            subsample=0.7,
            colsample_bytree=0.7,
            reg_lambda=1.0,
            random_state=self.config.xgb_seeds[2],
            n_jobs=-1,
        )

        # Model B: The Skeptic (Decision Tree)
        self.model_beta = DecisionTreeClassifier(
            max_depth=2,
            min_samples_leaf=200,
            random_state=self.config.tree_seed,
        )

        self.feature_names: List[str] = []
        self.train_scores: List[float] = []
        self.test_scores: List[float] = []
        self.window_dates: List = []
        self.train_ends: List = []       # the last day trained on, per window
        self.first_window_from: Optional[pd.Timestamp] = None   # the day before which the first window cannot open (see `walk_forward_train`)
        self.model_stability = 'UNKNOWN'
        # Adaptive vol threshold. `vol_thresholds` holds it day by day, each value from the days up to it only;
        # `vol_threshold` is the latest of them, for a call that has no date (the live loop).
        self.vol_threshold: float = DEFAULT_VOL_THRESHOLD
        self.vol_thresholds: Optional[pd.Series] = None
        self.vol_history: List[float] = []

    def walk_forward_train(
        self,
        features: pd.DataFrame,
        returns: pd.Series,
        initial_train_years: Optional[int] = None,
        step_months: Optional[int] = None,
    ) -> pd.Series:
        """Train window after window and return, for each day from the first window on, the probability the model
        trained before that window gives it.

        Args:
            features: the model's inputs by day (see `data.features`)
            returns: the index future's daily log returns, from which the labels are made
            initial_train_years: years of data before the first window (which never opens before 500 days with
                inputs are in, however few years are asked for)
            step_months: months from one retraining to the next
        """
        initial_train_years = initial_train_years or self.config.walk_forward_initial_years
        step_months = step_months or self.config.walk_forward_step_months

        if features.empty or returns.empty:
            # A study cutoff can legitimately precede the first input. The caller explains that case.
            logger.info("Empty data — returning neutral probabilities")
            return pd.Series(0.5, index=features.index)

        self.feature_names = features.columns.tolist()

        # Dual-horizon label: the index up over both the next 10 and the next 42 trading days.
        # 10d captures regime transitions; 42d captures persistent trends.
        # A day near the end of the sample, whose 42 days ahead are not all there, has no label (NaN).
        target = forward_labels(returns, self.config.label_margin)
        horizon = max(LABEL_HORIZONS)
        gap = horizon if self.config.label_gap_days is None else self.config.label_gap_days

        # Every day with features gets a probability; only days with a label can be trained on.
        X = features.loc[features.index.intersection(target.index)]
        y = target.reindex(X.index)
        probabilities = pd.Series(index=X.index, dtype=float)
        dates = X.index

        # The first window opens `initial_train_years` after the first day with inputs: on that date; on the Friday
        # before it when it falls on a Saturday or Sunday (which is known beforehand); and, when the exchange is
        # shut on that day, on the first trading day after it. Whether a day is the opening day can then be told
        # on the day itself, so files that end on it and files that go on give it the same model.
        #
        # There is a floor under this: the window never opens before 500 days with inputs are in, so the 501st of
        # them is the earliest day it can open on. Five years, as the strategy is set, hold about 1,225 trading
        # days (1,224 to 1,227 before the first window of the study's six training starts), and the floor is not
        # reached; asked for one year (about 245 days), the floor is what decides the day. A count of the days so
        # far can be told on the day as well.
        #
        # The contest's code took the last trading day on or before the date. That a day is that one cannot always
        # be told on the day. For a date on a Sunday it is the Friday before only if the exchange stays shut on the
        # Saturday (it was open on eleven Saturdays from 2013 to 2018), and for a date on a holiday it is the
        # trading day before. Files that ended on such a day gave it no model, and files one trading day longer
        # gave it one. The two rules give the same day when the date is a weekday on which the exchange trades, or
        # falls on a weekend on which it does not and the Friday before is a trading day: so for all six training
        # starts of the study. They differ for a date on a holiday (here: the first trading day after) and for a
        # date on a Saturday the exchange was open, or on the Sunday after one (here: the Friday).
        opens = dates[0] + pd.DateOffset(years=initial_train_years)
        if opens.weekday() >= 5:
            opens -= pd.Timedelta(days=opens.weekday() - 4)
        self.first_window_from = opens
        if opens > dates[-1]:
            train_end_idx = len(dates)                   # the files end before the first window: there is no model yet
        else:
            train_end_idx = max(dates.get_indexer([opens], method='bfill')[0], 500)

        while train_end_idx < len(dates):
            test_dates = dates[train_end_idx:min(train_end_idx + 126, len(dates))]
            # Train only on days whose label was complete before the test window opens. A label reaches `horizon`
            # trading days ahead, so the last `horizon` days before the window are left out: their labels are
            # built from returns inside the window, which is the future as seen from its first day.
            # (`gap` is `horizon` unless the settings ask for less, which lets that future back in.)
            train_dates = dates[:max(0, train_end_idx - gap)]
            train_dates = train_dates[y.loc[train_dates].notna().values]
            if len(train_dates) < 250 or y.loc[train_dates].nunique() < 2:
                train_end_idx += int(252 * step_months / 12)
                continue

            X_train, y_train = X.loc[train_dates], y.loc[train_dates].astype(int)
            X_test, y_test = X.loc[test_dates], y.loc[test_dates]
            self.train_ends.append(train_dates[-1])

            # Fit all XGBoost models (3-seed ensemble reduces variance)
            self.model_alpha.fit(X_train, y_train)
            self.model_alpha2.fit(X_train, y_train)
            self.model_alpha3.fit(X_train, y_train)
            self.model_beta.fit(X_train, y_train)

            # 3-seed XGBoost ensemble average
            probs_a1 = self.model_alpha.predict_proba(X_test)[:, 1]
            probs_a2 = self.model_alpha2.predict_proba(X_test)[:, 1]
            probs_a3 = self.model_alpha3.predict_proba(X_test)[:, 1]
            probs_xgb = (probs_a1 + probs_a2 + probs_a3) / 3

            probs_b = self.model_beta.predict_proba(X_test)[:, 1]

            # Weighted average: XGBoost ensemble (70%) + DecisionTree (30%)
            combined_probs = 0.7 * probs_xgb + 0.3 * probs_b

            # Track accuracy using the combined probability, on the days of the window whose label is known
            test_preds = (combined_probs > 0.5).astype(int)
            labelled = y_test.notna().values
            test_score = float(np.mean(test_preds[labelled] == y_test.values[labelled])) if labelled.any() else float('nan')
            if labelled.any():
                self.test_scores.append(test_score)
            self.window_dates.append(test_dates[0])

            probabilities.loc[test_dates] = combined_probs

            logger.info(
                f"Window {len(self.test_scores)} "
                f"({test_dates[0].strftime('%Y-%m')}): "
                f"Acc={test_score:.3f}"
            )

            train_end_idx += int(252 * step_months / 12)

        # Model stability
        if self.test_scores:
            std = np.std(self.test_scores)
            self.model_stability = (
                'HIGH' if std < 0.10 else 'MODERATE' if std < 0.15 else 'LOW'
            )

        # Adaptive vol threshold: the 75th percentile of the trailing 252 days of volatility, as it stood on each
        # day (before a year of history is in: of all the days so far). One value taken at the end of the sample
        # and applied to every earlier date would hand each of those dates the volatility of its own future.
        if 'realized_vol' in features.columns:
            vol_series = features['realized_vol'].dropna()
            trailing = vol_series.rolling(252).quantile(0.75)
            self.vol_thresholds = trailing.fillna(vol_series.expanding(min_periods=20).quantile(0.75))
            if self.vol_thresholds.notna().any():
                self.vol_threshold = float(self.vol_thresholds.dropna().iloc[-1])
            logger.info(f"Adaptive vol threshold (latest): {self.vol_threshold:.3f}")

        # Light smoothing only — don't compress the probabilities
        return probabilities.ffill().ewm(span=3).mean()

    def vol_threshold_on(self, day) -> float:
        """The volatility line between QUIET and VOLATILE as it stood on `day`, from the days up to it only."""
        th = self.vol_thresholds
        if th is None or th.empty:
            return self.vol_threshold
        i = th.index.get_indexer([pd.Timestamp(day)], method='ffill')[0]
        value = th.iloc[i] if i >= 0 else np.nan
        return float(value) if np.isfinite(value) else DEFAULT_VOL_THRESHOLD

    def get_regime(
        self,
        ml_prob: float,
        taiex_above_sma: bool,
        current_vol: float,
        momentum_21d: float = 0.0,
        vol_threshold: Optional[float] = None,
    ) -> str:
        """Determine market regime from ML probability and indicators.

        `vol_threshold` is the line for the day in question (see `vol_threshold_on`); without it the latest one is used.

        Returns:
            One of 'CRASH', 'TRENDING', 'VOLATILE', 'QUIET'
        """
        if vol_threshold is None:
            vol_threshold = self.vol_threshold
        # CRASH: sharp drop + high vol
        if momentum_21d < -0.05 and current_vol > 0.30:
            return 'CRASH'

        if taiex_above_sma and ml_prob > self.config.ml_threshold:
            return 'TRENDING'

        # Use adaptive vol threshold instead of hardcoded 0.25
        if current_vol > vol_threshold or (not taiex_above_sma and ml_prob < 0.45):
            return 'VOLATILE'

        return 'QUIET'

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Get ensemble probability for new data (after training)."""
        probs_a1 = self.model_alpha.predict_proba(features)[:, 1]
        probs_a2 = self.model_alpha2.predict_proba(features)[:, 1]
        probs_a3 = self.model_alpha3.predict_proba(features)[:, 1]
        probs_xgb = (probs_a1 + probs_a2 + probs_a3) / 3
        probs_b = self.model_beta.predict_proba(features)[:, 1]
        return 0.7 * probs_xgb + 0.3 * probs_b
