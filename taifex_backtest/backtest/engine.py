"""
The backtest: a day-by-day simulation on the exchange's own daily prices, one series per contract.

Each trading day goes in this order, and the order is the point:

    1. On the first day of a new contract month, what is carried over is sold in the old month and bought in the
       new, at yesterday's settlement prices, a tick worse on each side, with fee and tax on both.
    2. Orders written at yesterday's close are filled at today's opening price. One whose contract has no opening
       price today waits for the next day that has one.
    3. Positions are marked at today's settlement price.
    4. With what is known at today's close, the regime is read and, if a rebalance or the stop is due, the orders for
       tomorrow's open are written.

Nothing is traded at a price that was needed to decide the trade.
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from ..config import StrategyConfig
from ..data import daily
from ..data.contracts import CONTRACT_SPECS, contract_value, margin_required
from ..data.features import FeatureEngineer
from ..strategy.regime import TAIEXRegimeClassifier
from ..strategy.signals import SignalGenerator
from ..strategy.optimizer import PositionOptimizer
from ..strategy.risk import RiskManager
from .portfolio import PortfolioTracker

logger = logging.getLogger(__name__)

# Calendar days of prices used ahead of `train_start`, so that the long windows of the inputs (the 200-day average
# above all) are full on the first training day. They are used for nothing else. (The volatility line is another
# matter: it is made from the inputs from `train_start` on, so for its first year it rests on the days so far.)
WARMUP_DAYS = 600


@dataclass
class Market:
    """The daily series a backtest runs on: one table per contract code, as made by `data.daily.continuous`.

    `extra` may hold series the model's inputs use when they are there and do without when they are not:
    'put_call' and 'usdtwd' (the two day files of `data.daily`, read from the folder when they were fetched), and
    'institutional_net' (institutions' net position: the exchange serves the last three years of it only, so
    nothing here fetches it).
    """
    series: Dict[str, pd.DataFrame]
    index_symbol: str = 'TX'
    extra: Dict[str, pd.Series] = field(default_factory=dict)

    @classmethod
    def from_folder(cls, folder: Path, symbols: Iterable[str], index_symbol: str = 'TX') -> 'Market':
        """Read the files `data.daily.download` put in `folder` for each of `symbols` (and the index future). Each
        contract's months are changed by its own rule (`CONTRACT_SPECS[...].held_until`)."""
        series = {}
        for symbol in sorted(set(symbols) | {index_symbol}):
            table = daily.load(symbol, folder)
            if table.empty:
                raise FileNotFoundError(
                    f"No daily files for {symbol} in {Path(folder) / 'raw' / symbol}. Fetch them with: "
                    f"python -m taifex_backtest.data.daily {symbol} --from YYYY-MM --to YYYY-MM --folder {folder}"
                )
            spec = CONTRACT_SPECS.get(symbol)
            series[symbol] = daily.continuous(table, held_until=spec.held_until if spec else None, months_apart=spec.months_apart if spec else None)
        extra = {name: daily.load_day_file(name, folder) for name in daily.DAY_FILES}
        return cls(series, index_symbol, {name: values for name, values in extra.items() if values is not None})

    @property
    def index_prices(self) -> pd.Series:
        """The index future on one scale across its contract months: what the features are computed from."""
        return self.series[self.index_symbol]['adj_settlement']

    def as_index_multiples(self, ratios: Dict[str, float]) -> 'Market':
        """The same market with every contract in `ratios` priced as a fixed multiple of the index future.

        This is how the contest version priced everything. It is kept only so that the difference real prices make
        can be measured. Such a contract takes everything from the index future: its level times `ratio`, and with it
        the days on which the index future changes month.
        """
        base = self.series[self.index_symbol]
        series = dict(self.series)
        for symbol, ratio in ratios.items():
            scaled = base.copy()
            for column in ['open', 'high', 'low', 'close', 'settlement', 'next_settlement', 'adj_settlement', 'adj_open', 'pts_settlement', 'pts_open']:
                scaled[column] = base[column] * ratio
            series[symbol] = scaled
        return Market(series, self.index_symbol, dict(self.extra))


@dataclass
class Prepared:
    """The features and the trained model of one `BacktestEngine.prepare`."""
    prices: pd.Series
    features: pd.DataFrame
    returns: pd.Series
    above_sma: pd.Series
    classifier: TAIEXRegimeClassifier
    ml_probs: pd.Series


class BacktestEngine:
    """Runs the strategy over a market, one day at a time."""

    def __init__(self, config: Optional[StrategyConfig] = None):
        self.config = config or StrategyConfig()
        self.feature_engineer = FeatureEngineer(self.config)
        self.classifier: Optional[TAIEXRegimeClassifier] = None   # the model of the last run, for a look at its scores
        self.fills: List[dict] = []                               # every trade of the last run

    def prepare(self, market: Market, train_start: str = '2015-01-01', end_date: Optional[str] = None) -> 'Prepared':
        """Compute the features and train the model on days from `train_start` up to `end_date` (default: all there is).

        What the model says about a day depends only on days before it, so one preparation over the whole history
        serves any backtest period inside it, and gives that period the same figures as a preparation that stops
        at the period's end. That includes the day the first window opens: it is the date a set number of years
        after the first day with inputs, the Friday before it when that is a Saturday or Sunday, or the first
        trading day after it when the exchange is shut that day, and in no case a day before 500 days with inputs
        are in; none of this needs a later row (see `TAIEXRegimeClassifier.walk_forward_train`). (All of this holds
        with the full gap between training and prediction. With `label_gap_days` set lower, the labels reach past
        the period's end, and it does not.)
        """
        cfg = self.config
        warm_start = pd.Timestamp(train_start) - pd.Timedelta(days=WARMUP_DAYS)
        last = pd.Timestamp(end_date) if end_date else market.index_prices.index[-1]

        def cut(series):
            if series is None:
                return None
            return series[(series.index >= warm_start) & (series.index <= last)]

        prices = cut(market.index_prices)
        gold_symbol = cfg.legs.get('gold_futures')
        gold = market.series[gold_symbol]['adj_settlement'] if gold_symbol in market.series else None
        index_table = market.series[market.index_symbol]
        features = self.feature_engineer.compute_features(
            prices,
            institutional_net=cut(market.extra.get('institutional_net')),
            put_call_ratio=cut(market.extra.get('put_call')),
            front_month_price=cut(index_table['settlement']),      # the month held and the month after it,
            back_month_price=cut(index_table['next_settlement']),  # each at its own real price
            gold_prices=cut(gold),
            fx_prices=cut(market.extra.get('usdtwd')),
        )
        for name in cfg.inputs_left_out:
            features[name] = 0.0
        returns = self.feature_engineer.compute_returns(prices)
        above_sma = self.feature_engineer.compute_above_sma(prices)
        # The warm-up days have done their work: training and the volatility line start at `train_start`.
        features = features[features.index >= train_start]
        returns = returns[returns.index >= train_start]

        classifier = TAIEXRegimeClassifier(cfg)
        ml_probs = classifier.walk_forward_train(features, returns)
        return Prepared(prices=prices, features=features, returns=returns, above_sma=above_sma, classifier=classifier, ml_probs=ml_probs)

    def run(
        self,
        market: Market,
        start_date: str = '2024-01-01',
        end_date: str = '2025-12-31',
        train_start: str = '2015-01-01',
        prepared: Optional['Prepared'] = None,
    ) -> Optional[pd.DataFrame]:
        """Run the backtest from `start_date` to `end_date`; the model trains on days from `train_start`.

        `prepared` is the result of `prepare` when the model has been trained already (for several periods in a row).

        Returns one row per trading day, or None when there are no days: equity, regime, positions and margin as
        they stood at the close, what the day's decision was made from (`ml_prob`, `realized_vol`, `momentum_21d`)
        and the targets it wrote for the next open (`target_<contract>`, empty on a day that wrote none).
        """
        cfg = self.config
        if prepared is None:
            prepared = self.prepare(market, train_start=train_start, end_date=end_date)
        prices, features, above_sma = prepared.prices, prepared.features, prepared.above_sma
        classifier, ml_probs = prepared.classifier, prepared.ml_probs
        self.classifier = classifier
        if prices is None or prices.empty:
            logger.error('No index prices in the period asked for')
            return None

        bt_dates = prices.index[(prices.index >= pd.Timestamp(start_date)) & (prices.index <= pd.Timestamp(end_date))]
        if len(bt_dates) == 0:
            logger.error(f'No data in backtest period {start_date} to {end_date}')
            return None

        self.fills = []
        signal_gen = SignalGenerator(cfg)
        optimizer = PositionOptimizer(cfg)
        risk_mgr = RiskManager(cfg)
        portfolio = PortfolioTracker(cfg)
        tradable = [s for s in cfg.legs.values() if s in market.series]

        daily_records = []
        regime, prev_regime = 'QUIET', 'QUIET'
        peak_equity = cfg.initial_capital
        days_since_rebalance = cfg.max_rebalance_days  # a rebalance is due on the first day
        last_rebalance_ml_prob = 0.5
        regime_days = 0
        pending: Optional[Dict[str, int]] = None   # target positions, to be traded at the next open
        pending_day: Optional[pd.Timestamp] = None  # the day whose contract sizes they are counted in
        last_real: Dict[str, float] = {}
        before: Dict[str, pd.Series] = {}           # each contract's row of the trading day before

        for dt in bt_dates:
            date_str = dt.strftime('%Y-%m-%d')
            today = {s: market.series[s].loc[dt] for s in tradable if dt in market.series[s].index}
            portfolio.start_day(dt)

            if pending is not None:
                # written in an earlier day's contracts: where a contract's size has changed since, so many times more of them
                pending = {s: int(round(q * CONTRACT_SPECS[s].multiplier_on(pending_day) / CONTRACT_SPECS[s].multiplier_on(dt)))
                           for s, q in pending.items()}
                pending_day = dt

            # --- 1. A new contract month: what stays on is moved into it ---
            for sym, position in list(portfolio.positions.items()):
                row = today.get(sym)
                if row is None or not bool(row['rolled']) or sym not in before:
                    continue
                stays = abs(position.quantity)
                if pending is not None and sym in pending:
                    # What today's order sells anyway need not be carried. It is sold by that order at today's
                    # open, which the series takes from the new month: the old month's own move from yesterday's
                    # settlement to its open is taken to be the new month's.
                    same_side = pending[sym] != 0 and (pending[sym] > 0) == (position.quantity > 0)
                    stays = min(stays, abs(pending[sym])) if same_side else 0
                if stays:
                    self._carry(portfolio, sym, stays if position.quantity > 0 else -stays, before[sym], dt)

            # --- 2. Orders, at today's open ---
            if pending is not None:
                pending = self._fill(portfolio, pending, today, dt) or None   # what could not be traded today waits

            # --- 3. Mark at today's settlement ---
            portfolio.update_prices(
                {s: float(row['pts_settlement']) for s, row in today.items()},
                {s: float(row['settlement']) for s, row in today.items()},
            )
            last_real.update({s: float(row['settlement']) for s, row in today.items()})
            before.update(today)
            index_price = float(prices.loc[dt])
            written: Optional[Dict[str, int]] = None

            # --- 4. Decide, with what is known at today's close ---
            if dt in features.index:
                feat_row = features.loc[dt]
                ml_prob = ml_probs.loc[dt] if dt in ml_probs.index else 0.5
                if np.isnan(ml_prob):
                    ml_prob = 0.5
                index_above = bool(above_sma.loc[dt]) if dt in above_sma.index else True
                vol = float(feat_row.get('realized_vol', 0.15))
                momentum_21d = float(feat_row.get('momentum_21d', 0))
                new_regime = classifier.get_regime(
                    ml_prob, index_above, vol, momentum_21d,
                    vol_threshold=classifier.vol_threshold_on(dt),  # the line as it stood that day
                )
            else:
                ml_prob, vol, momentum_21d, new_regime = 0.5, 0.15, 0.0, regime

            if new_regime != regime:
                prev_regime = regime
                regime_days = 0
            regime = new_regime
            regime_days += 1

            # The stop widens in high volatility (fewer whipsaws) and never tightens below its base
            dynamic_stop = cfg.stop_loss_drawdown * max(1.0, min(2.0, vol / 0.15))
            peak_equity = max(peak_equity, portfolio.equity)
            drawdown = (portfolio.equity - peak_equity) / peak_equity
            stopped = drawdown < -dynamic_stop and bool(portfolio.positions)
            if stopped:
                pending, pending_day = {sym: 0 for sym in portfolio.positions}, dt
                written = dict(pending)
                peak_equity = portfolio.equity   # the next cycle starts from here
                days_since_rebalance = 0

            days_since_rebalance += 1
            if not stopped and dt in features.index and self._should_rebalance(
                days_since_rebalance=days_since_rebalance, regime=regime, prev_regime=prev_regime, regime_days=regime_days,
                ml_prob=ml_prob, last_rebalance_ml_prob=last_rebalance_ml_prob, portfolio=portfolio, peak_equity=peak_equity,
            ):
                # what one contract of each needs in margin today
                margins = {s: margin_required(s, price, dt) for s, price in last_real.items()}
                signals = signal_gen.generate(
                    regime=regime, ml_prob=ml_prob, taiex_price=index_price,
                    momentum_21d=momentum_21d, realized_vol=vol,
                    institutional_flow=float(feat_row.get('institutional_flow', 0)),
                    put_call_ratio=float(feat_row.get('put_call_ratio', 0)),
                    capital=portfolio.equity, margins=margins, regime_days=regime_days,
                )
                signals = [s for s in signals if s.symbol in margins]   # a contract with no price yet cannot be sized
                target = optimizer.optimize(
                    signals=signals, current_positions=portfolio.get_current_positions_dict(),
                    capital=portfolio.equity, regime=regime, margins=margins,
                )
                target = {s: q for s, q in target.items() if s in margins}
                pending, pending_day = risk_mgr.fit(target, margins, portfolio.equity), dt
                written = dict(pending)
                days_since_rebalance = 0
                last_rebalance_ml_prob = ml_prob

            daily_records.append({
                'date': dt,
                'index': index_price,
                'equity': portfolio.equity,
                'realized_pnl': portfolio.realized_pnl,
                'unrealized_pnl': sum(p.unrealized_pnl for p in portfolio.positions.values()),
                'fees': portfolio.total_fees,
                'margin_util': portfolio.margin_utilization,
                'risk_indicator': portfolio.risk_indicator,
                'num_positions': len(portfolio.positions),
                'notional': sum(p.notional for p in portfolio.positions.values()),
                'categories': portfolio.num_categories_traded,
                'trading_days': portfolio.num_trading_days,
                'regime': regime,
                'ml_prob': ml_prob,
                'realized_vol': vol,
                'momentum_21d': momentum_21d,
                **{f'pos_{s}': portfolio.positions[s].quantity if s in portfolio.positions else 0 for s in tradable},
                **{f'target_{s}': (written.get(s, np.nan) if written is not None else np.nan) for s in tradable},
            })

        return pd.DataFrame(daily_records).set_index('date')

    def _fill(self, portfolio: PortfolioTracker, targets: Dict[str, int], today: Dict[str, pd.Series], dt: pd.Timestamp) -> Dict[str, int]:
        """Trade from the positions held to `targets` at today's opening prices, with fee, tax and slippage.
        Returns the targets that could not be traded because their contract has no opening price today."""
        cfg = self.config
        date_str = dt.strftime('%Y-%m-%d')
        current = portfolio.get_current_positions_dict()
        waiting = {}
        for sym, target_qty in targets.items():
            delta = int(target_qty) - current.get(sym, 0)
            if delta == 0:
                continue
            row = today.get(sym)
            if row is None or not np.isfinite(row['open']) or not np.isfinite(row['pts_open']):
                waiting[sym] = int(target_qty)
                continue
            spec = CONTRACT_SPECS[sym]
            qty = abs(delta)
            slip = cfg.slippage_ticks * spec.tick_size * (1 if delta > 0 else -1)   # bought a little higher, sold a little lower
            real_open = float(row['open'])
            fee = cfg.futures_fee_per_contract * qty + spec.tax_rate * contract_value(sym, real_open, dt, qty)
            portfolio.record_fill(
                symbol=sym, side='B' if delta > 0 else 'S', quantity=qty,
                fill_price=float(row['pts_open']) + slip, real_price=real_open,
                fee=fee, trade_date=date_str,
            )
            self.fills.append({
                'date': dt, 'symbol': sym, 'kind': 'order', 'contracts': delta, 'multiplier': spec.multiplier_on(dt),
                'points': float(row['pts_open']) + slip, 'price': real_open, 'fee': fee,
            })
        return waiting

    def _carry(self, portfolio: PortfolioTracker, sym: str, quantity: int, before: pd.Series, dt: pd.Timestamp) -> None:
        """Move `quantity` contracts (signed) of a position from the contract month held yesterday into today's:
        close them in the old month and open them in the new, both at yesterday's settlement prices and each a tick
        worse, with fee and tax on both. In points the two months stand at the same level that day, so the move
        itself is neither gain nor loss; its cost is the two ticks, the two fees and the two taxes."""
        cfg = self.config
        spec = CONTRACT_SPECS[sym]
        date_str = dt.strftime('%Y-%m-%d')
        n = abs(quantity)
        level = float(before['pts_settlement'])
        old_price = float(before['settlement'])
        new_price = float(before['next_settlement']) if np.isfinite(before['next_settlement']) else old_price
        slip = cfg.slippage_ticks * spec.tick_size
        closing, opening = ('S', 'B') if quantity > 0 else ('B', 'S')
        for side, real_price in ((closing, old_price), (opening, new_price)):
            points = level + (slip if side == 'B' else -slip)
            fee = cfg.futures_fee_per_contract * n + spec.tax_rate * contract_value(sym, real_price, dt, n)
            portfolio.record_fill(symbol=sym, side=side, quantity=n, fill_price=points, real_price=real_price, fee=fee, trade_date=date_str)
            self.fills.append({
                'date': dt, 'symbol': sym, 'kind': 'carry', 'contracts': n if side == 'B' else -n, 'multiplier': spec.multiplier_on(dt),
                'points': points, 'price': real_price, 'fee': fee,
            })

    def _should_rebalance(
        self,
        days_since_rebalance: int,
        regime: str,
        prev_regime: str,
        regime_days: int,
        ml_prob: float,
        last_rebalance_ml_prob: float,
        portfolio: PortfolioTracker,
        peak_equity: float,
    ) -> bool:
        """Whether today's close calls for new target positions."""
        cfg = self.config

        # Minimum cooldown
        if days_since_rebalance < cfg.min_rebalance_days:
            return False

        # Max interval reached
        if days_since_rebalance >= cfg.max_rebalance_days:
            return True

        # Regime changed
        if regime_days == 1 and regime != prev_regime:
            return True

        # Drawdown from peak beyond the threshold
        if peak_equity > 0:
            dd = (portfolio.equity - peak_equity) / peak_equity
            if dd < -cfg.drawdown_rebalance_threshold:
                return True

        # The model's probability moved a lot since the last rebalance
        if abs(ml_prob - last_rebalance_ml_prob) > cfg.ml_prob_change_threshold:
            return True

        return False
