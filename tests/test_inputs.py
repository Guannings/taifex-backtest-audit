"""The model's thirteen inputs counted by hand, and the model's settings as they are stated.

The inputs are checked on an invented market that is jolted on purpose (a jump of 45%, a fall of 45%, the same for
gold and the dollar, a put/call ratio that spikes), so that every limit an input is held within is reached. Each
value is then counted again here, day by day, from the plain definition of the input.
"""
import numpy as np
import pandas as pd
import pytest

from invented import around, day_values, market
from taifex_backtest.config import StrategyConfig
from taifex_backtest.data.features import FeatureEngineer, rolling_z
from taifex_backtest.strategy.regime import TAIEXRegimeClassifier
from taifex_backtest.strategy.signals import SignalGenerator

N = 520
DAYS = pd.bdate_range('2020-01-01', periods=N, name='date')


def path(seed, level):
    return pd.Series(around(market(days=N, seed=seed, start='2020-01-01'), level).to_numpy(), index=DAYS)


def jolted(series, moves):
    """`series` with each of `moves` put in: from day `at`, over `over` days, to `factor` times what it would have been."""
    out = series.copy()
    for at, factor, over in moves:
        ramp = np.ones(N)
        ramp[at:at + over] = np.linspace(1, factor, over + 1)[1:]
        ramp[at + over:] = factor
        out = out * ramp
    return out


@pytest.fixture(scope='module')
def jolts():
    index = jolted(path(3, 15000), [(300, 1.45, 4), (345, 0.55, 5)])
    gold = jolted(path(5, 6500), [(310, 1.45, 4), (355, 0.60, 4)])
    dollar = jolted(pd.Series(day_values(DAYS, 'usdtwd').to_numpy(), index=DAYS), [(320, 1.25, 3), (365, 0.80, 3)])
    ratio = pd.Series(day_values(DAYS, 'put_call').to_numpy(), index=DAYS)
    ratio.iloc[330], ratio.iloc[420] = 9.0, 0.01
    next_month = index * 1.002 + 15 * np.sin(np.arange(N) / 9.0)
    features = FeatureEngineer(StrategyConfig()).compute_features(
        index, put_call_ratio=ratio, front_month_price=index, back_month_price=next_month, gold_prices=gold, fx_prices=dollar)
    return index, gold, dollar, ratio, next_month - index, features


def z(values, t):
    """Where day t stands among the 60 days ending on it, in their standard deviations, held within -3 and 3."""
    window = values[t - 59:t + 1]
    return float(np.clip((values[t] - window.mean()) / window.std(ddof=1), -3, 3))


def by_hand(index, gold, dollar, ratio, spread, t):
    """The thirteen inputs of day number `t`, each from its definition."""
    p, g, fx = index.to_numpy(), gold.to_numpy(), dollar.to_numpy()
    log_return = np.log(p[1:] / p[:-1])                 # log_return[i] is the return of day i + 1
    volatility = lambda at: np.std(log_return[at - 60:at], ddof=1) * np.sqrt(252)       # the 60 daily returns up to day `at`, a year having 252 of them
    average = p[t - 199:t + 1].mean()                    # of the 200 days ending on t
    change = np.diff(p)[t - 14:t]                        # the 14 day-to-day changes up to day t
    gains, losses = np.clip(change, 0, None).mean(), np.clip(-change, 0, None).mean()
    assert losses > 0
    return {
        'realized_vol': volatility(t),
        'vol_momentum': float(np.clip(volatility(t) / volatility(t - 21) - 1, -0.5, 0.5)),
        'trend_score': (p[t] - average) / average * 100,
        'momentum_21d': float(np.clip(p[t] / p[t - 21] - 1, -0.2, 0.2)),
        'institutional_flow': 0.0,
        'put_call_ratio': z(ratio.to_numpy(), t),
        'term_structure_slope': z(spread.to_numpy(), t),
        'gold_momentum': float(np.clip(g[t] / g[t - 21] - 1, -0.2, 0.2)),
        'fx_momentum': float(np.clip(fx[t] / fx[t - 21] - 1, -0.1, 0.1)),
        'cross_asset_corr': float(np.corrcoef(g[t - 59:t + 1] / g[t - 60:t] - 1, p[t - 59:t + 1] / p[t - 60:t] - 1)[0, 1]),      # 60 daily changes of each
        'rsi_14': gains / (gains + losses),
        'max_drawdown_21d': float(np.clip(p[t] / p[t - 20:t + 1].max() - 1, -0.3, 0)),       # against the highest of the 21 days ending on t
        'momentum_5d': float(np.clip(p[t] / p[t - 5] - 1, -0.1, 0.1)),
    }


def test_every_input_of_every_day_is_what_its_definition_gives(jolts):
    index, gold, dollar, ratio, spread, features = jolts
    assert list(features.columns) == FeatureEngineer.FEATURE_NAMES and len(FeatureEngineer.FEATURE_NAMES) == 13
    assert features.index[0] == DAYS[199], 'the first day that has 200 days for the long average'
    assert len(features) == N - 199 and not features.isna().any().any()
    for day in features.index:
        want = by_hand(index, gold, dollar, ratio, spread, DAYS.get_loc(day))
        got = features.loc[day]
        for name in FeatureEngineer.FEATURE_NAMES:
            assert got[name] == pytest.approx(want[name], rel=1e-9, abs=1e-12), f'{name} on {day.date()}'


def test_the_jolts_reach_every_limit_an_input_is_held_within(jolts):
    """Without this the test above would say nothing about the limits: a calm market never touches them."""
    features = jolts[-1]
    reached = features.agg(['min', 'max'])
    assert tuple(reached['momentum_21d']) == (-0.2, 0.2) and tuple(reached['momentum_5d']) == (-0.1, 0.1)
    assert tuple(reached['gold_momentum']) == (-0.2, 0.2) and tuple(reached['fx_momentum']) == (-0.1, 0.1)
    assert tuple(reached['vol_momentum']) == (-0.5, 0.5) and tuple(reached['max_drawdown_21d']) == (-0.3, 0.0)
    assert tuple(reached['put_call_ratio']) == (-3.0, 3.0)
    assert 0 < reached['rsi_14']['min'] < 0.1 and 0.9 < reached['rsi_14']['max'] < 1, 'the index of relative strength runs from 0 to 1'
    assert reached['realized_vol']['max'] > 0.6 and reached['trend_score']['max'] > 50, 'a volatility of 60% a year, and a price 50% above its average, in per cent'
    assert -1 <= reached['cross_asset_corr']['min'] < 0 < reached['cross_asset_corr']['max'] <= 1


def test_the_windows_are_those_the_settings_name():
    cfg = StrategyConfig()
    assert (cfg.sma_lookback, cfg.volatility_lookback, cfg.momentum_lookback, cfg.vol_momentum_lookback) == (200, 60, 21, 21)
    prices = path(11, 15000)
    engineer = FeatureEngineer(cfg)
    assert engineer.compute_sma_200(prices).iloc[250] == pytest.approx(prices.iloc[51:251].mean())
    above = engineer.compute_above_sma(prices)
    assert above.iloc[250] == (prices.iloc[250] > prices.iloc[51:251].mean()) and not above.iloc[:199].any(), 'no average yet, so not above it'
    returns = engineer.compute_returns(prices)
    assert len(returns) == N - 1 and returns.iloc[0] == pytest.approx(np.log(prices.iloc[1] / prices.iloc[0]))


def test_a_z_score_needs_three_quarters_of_its_sixty_days_and_is_held_within_three():
    values = pd.Series(np.sin(np.arange(200) / 5.0) + np.arange(200) * 0.01)
    assert rolling_z(values).iloc[:59].isna().all() and rolling_z(values).iloc[59:].notna().all(), 'no value before there are 60 days'
    assert rolling_z(values).iloc[150] == pytest.approx(z(values.to_numpy(), 150))

    holed = values.copy()
    holed.iloc[100:115] = np.nan                      # 15 of the 60 days ending on day 140 are missing: 45 are left
    present = holed.iloc[81:141].dropna()
    assert len(present) == 45
    assert rolling_z(holed).iloc[140] == pytest.approx((holed.iloc[140] - present.mean()) / present.std(ddof=1)), 'three quarters of the window is enough'
    holed.iloc[115] = np.nan                          # one more: 44
    assert np.isnan(rolling_z(holed).iloc[140]), 'fewer is not'

    spiked = values.copy()
    spiked.iloc[150], spiked.iloc[170] = 50.0, -50.0
    assert rolling_z(spiked).iloc[150] == 3.0 and rolling_z(spiked).iloc[170] == -3.0


class Says:
    """A stand-in for a trained model: it answers with a number given beforehand, or with a column of its inputs."""
    def __init__(self, answer):
        self.answer, self.trained_on = answer, []

    def fit(self, X, y):
        self.trained_on.append((X.index[0], X.index[-1], len(X)))
        return self

    def predict_proba(self, X):
        up = X[self.answer].to_numpy(dtype=float) if isinstance(self.answer, str) else np.full(len(X), float(self.answer))
        return np.column_stack([1 - up, up])


def test_on_a_day_without_a_value_an_input_is_the_day_befores_never_the_day_afters():
    """Until 2018 the next contract month had no price on the first day a new month was held. The spread between the
    two months is then missing for that day, and the input keeps the value of the day before."""
    index = path(3, 15000)
    next_month = index * 1.002 + 15 * np.sin(np.arange(N) / 9.0)
    ratio = pd.Series(day_values(DAYS, 'put_call').to_numpy(), index=DAYS)
    engineer = FeatureEngineer(StrategyConfig())
    whole = engineer.compute_features(index, put_call_ratio=ratio, front_month_price=index, back_month_price=next_month)
    gaps = [260, 301, 302, 400]
    holed_month, holed_ratio = next_month.copy(), ratio.copy()
    holed_month.iloc[gaps], holed_ratio.iloc[gaps] = np.nan, np.nan
    holed = engineer.compute_features(index, put_call_ratio=holed_ratio, front_month_price=index, back_month_price=holed_month)
    for name in ('term_structure_slope', 'put_call_ratio'):
        for at in gaps:
            before = at - 1 if at - 1 not in gaps else at - 2
            assert holed[name].loc[DAYS[at]] == holed[name].loc[DAYS[before]], f'{name}: the day without a value has the day before\'s'
            assert holed[name].loc[DAYS[at]] != whole[name].loc[DAYS[at + 1]], 'which is not what the day after would give it'
        assert holed[name].loc[DAYS[259]] == whole[name].loc[DAYS[259]], 'and nothing before the first gap is touched by it'
    others = [c for c in whole.columns if c not in ('term_structure_slope', 'put_call_ratio')]
    pd.testing.assert_frame_equal(holed[others], whole[others])


def test_the_volatility_line_of_a_day_is_made_from_the_days_up_to_it():
    """The line between QUIET and VOLATILE: the level three quarters of the last 252 days' volatility lie under, and
    before there are 252 days, of the days so far (20 at the least). Counted by hand from the volatility itself."""
    config = StrategyConfig(walk_forward_initial_years=3)
    prices = market(days=1500, seed=2, start='2015-01-01')
    returns = FeatureEngineer(config).compute_returns(prices)
    wave = 0.15 + 0.10 * np.sin(np.arange(len(returns)) / 40.0) + 0.02 * np.cos(np.arange(len(returns)) / 3.0)
    features = pd.DataFrame({'x': 0.5, 'realized_vol': wave}, index=returns.index)
    classifier = TAIEXRegimeClassifier(config)
    classifier.model_alpha, classifier.model_alpha2, classifier.model_alpha3, classifier.model_beta = [Says(0.5) for _ in range(4)]
    classifier.walk_forward_train(features, returns)
    line = classifier.vol_thresholds
    assert line.iloc[:19].isna().all(), 'no line before there are 20 days'
    for at in (19, 20, 100, 250):
        assert line.iloc[at] == pytest.approx(np.quantile(wave[:at + 1], 0.75)), f'day {at}: of the days so far'
    for at in (251, 252, 600, len(wave) - 1):
        assert line.iloc[at] == pytest.approx(np.quantile(wave[at - 251:at + 1], 0.75)), f'day {at}: of the 252 days ending on it'
    assert classifier.vol_threshold_on(returns.index[5]) == 0.25, 'before there is a line, the default'
    assert classifier.vol_threshold_on(returns.index[600]) == line.iloc[600] and classifier.vol_threshold == line.iloc[-1]
    assert classifier.vol_threshold_on(returns.index[600] + pd.Timedelta(hours=12)) == line.iloc[600], 'a time between two days has the earlier day\'s line'


# ---------------------------------------------------------------- the model

def walk(answers, config=None, days=1500):
    """`walk_forward_train` with stand-ins for the three boosted models and the tree: (the classifier, the inputs it
    was given, the probabilities it returned)."""
    config = config or StrategyConfig(walk_forward_initial_years=3)
    prices = market(days=days, seed=2, start='2015-01-01')
    returns = FeatureEngineer(config).compute_returns(prices)
    features = pd.DataFrame({'x': (np.arange(len(returns)) * 37 % 101) / 100.0, 'realized_vol': 0.1}, index=returns.index)
    classifier = TAIEXRegimeClassifier(config)
    classifier.model_alpha, classifier.model_alpha2, classifier.model_alpha3, classifier.model_beta = [Says(a) for a in answers]
    return classifier, features, classifier.walk_forward_train(features, returns)


def test_the_probability_is_seven_tenths_the_three_boosted_models_and_three_tenths_the_tree():
    classifier, features, probabilities = walk([0.9, 0.6, 0.3, 0.2])
    first = classifier.window_dates[0]
    assert probabilities[:first].iloc[:-1].isna().all(), 'no probability before the first window'
    blend = 0.7 * (0.9 + 0.6 + 0.3) / 3 + 0.3 * 0.2
    assert blend == pytest.approx(0.48)
    np.testing.assert_allclose(probabilities[first:], blend, rtol=1e-12)
    np.testing.assert_allclose(classifier.predict_proba(features.iloc[-5:]), blend, rtol=1e-12)
    assert all(model.trained_on for model in (classifier.model_alpha, classifier.model_alpha2, classifier.model_alpha3, classifier.model_beta))
    assert classifier.model_alpha.trained_on == classifier.model_beta.trained_on, 'all four are trained on the same days'


def test_a_window_predicts_every_day_until_the_next_one_opens_six_months_on():
    """Each stand-in answers with a column of the inputs, which is different every day. So the probability of a day
    can only be that day's own answer: one carried forward from an earlier day would show."""
    classifier, features, probabilities = walk(['x', 'x', 'x', 'x'])
    dates = features.index
    opened = [dates.get_loc(day) for day in classifier.window_dates]
    assert len(opened) >= 5 and set(np.diff(opened)) == {126}, 'a new window every 126 trading days: six months of 21'
    assert opened[0] == dates.get_indexer([dates[0] + pd.DateOffset(years=3)], method='ffill')[0], 'the first one after the three years this test asks for'
    assert StrategyConfig().walk_forward_step_months == 6 and StrategyConfig().walk_forward_initial_years == 5
    own = features['x'].iloc[opened[0]:]
    assert own.nunique() > 90 and (own.diff().iloc[1:] != 0).all()
    np.testing.assert_allclose(probabilities.iloc[opened[0]:], own.ewm(span=3).mean(), rtol=1e-12,
                               err_msg="every day's own answer, smoothed over three days and no more")
    assert probabilities.iloc[:opened[0]].isna().all()
    # and what each window was trained on ends 42 trading days before it opens, further back each time
    ends = [dates.get_loc(last) for _, last, _ in classifier.model_alpha.trained_on]
    assert [o - e for o, e in zip(opened, ends)] == [43] * len(opened), 'the last day trained on is the 43rd before the window: 42 are left out'
    assert [dates.get_loc(first) for first, _, _ in classifier.model_alpha.trained_on] == [0] * len(opened), 'from the first day there is, each time'


def test_the_models_are_set_as_the_settings_and_the_notes_say():
    cfg = StrategyConfig()
    classifier = TAIEXRegimeClassifier(cfg)
    boosted = [classifier.model_alpha, classifier.model_alpha2, classifier.model_alpha3]
    assert [m.get_params()['random_state'] for m in boosted] == [42, 123, 7] == list(cfg.xgb_seeds), 'three models that differ in their seed'
    for model in boosted:
        params = model.get_params()
        assert (params['n_estimators'], params['max_depth'], params['learning_rate']) == (50, 3, 0.05)
        assert (params['subsample'], params['colsample_bytree'], params['reg_lambda']) == (0.7, 0.7, 1.0)
        pushes = dict(zip(FeatureEngineer.FEATURE_NAMES, params['monotone_constraints']))
        assert len(params['monotone_constraints']) == 13
        assert {name for name, way in pushes.items() if way == -1} == {'realized_vol', 'vol_momentum'}, 'more volatility may only lower the probability'
        assert {name for name, way in pushes.items() if way == 1} == {'trend_score', 'momentum_21d', 'institutional_flow', 'max_drawdown_21d', 'momentum_5d'}
    tree = classifier.model_beta.get_params()
    assert (tree['max_depth'], tree['min_samples_leaf'], tree['random_state']) == (2, 200, 99), 'a tree two levels deep whose leaves hold 200 days or more'


def test_the_settings_are_the_contests():
    """Every setting the rules and the model read, as the contest left it. A changed default is a changed strategy."""
    cfg = StrategyConfig()
    assert {
        'initial_capital': cfg.initial_capital, 'max_margin_utilization': cfg.max_margin_utilization, 'margin_safety_buffer': cfg.margin_safety_buffer,
        'stop_loss_drawdown': cfg.stop_loss_drawdown, 'max_position_margin_pct': cfg.max_position_margin_pct,
        'min_rebalance_days': cfg.min_rebalance_days, 'max_rebalance_days': cfg.max_rebalance_days,
        'drawdown_rebalance_threshold': cfg.drawdown_rebalance_threshold, 'ml_prob_change_threshold': cfg.ml_prob_change_threshold,
        'ml_threshold': cfg.ml_threshold, 'xgb_n_estimators': cfg.xgb_n_estimators, 'xgb_max_depth': cfg.xgb_max_depth, 'xgb_learning_rate': cfg.xgb_learning_rate,
        'walk_forward_initial_years': cfg.walk_forward_initial_years, 'walk_forward_step_months': cfg.walk_forward_step_months,
        'xgb_seeds': cfg.xgb_seeds, 'tree_seed': cfg.tree_seed, 'label_gap_days': cfg.label_gap_days, 'label_margin': cfg.label_margin, 'inputs_left_out': cfg.inputs_left_out,
        'futures_fee_per_contract': cfg.futures_fee_per_contract, 'slippage_ticks': cfg.slippage_ticks, 'risk_free_rate': cfg.risk_free_rate, 'legs': cfg.legs,
    } == {
        'initial_capital': 2_000_000.0, 'max_margin_utilization': 0.75, 'margin_safety_buffer': 0.30,
        'stop_loss_drawdown': 0.08, 'max_position_margin_pct': 0.25,
        'min_rebalance_days': 10, 'max_rebalance_days': 18,
        'drawdown_rebalance_threshold': 0.04, 'ml_prob_change_threshold': 1.0,
        'ml_threshold': 0.55, 'xgb_n_estimators': 50, 'xgb_max_depth': 3, 'xgb_learning_rate': 0.05,
        'walk_forward_initial_years': 5, 'walk_forward_step_months': 6,
        'xgb_seeds': (42, 123, 7), 'tree_seed': 99, 'label_gap_days': None, 'label_margin': 1e-9, 'inputs_left_out': (),
        'futures_fee_per_contract': 20.0, 'slippage_ticks': 1, 'risk_free_rate': 0.015,
        'legs': {'index_futures': 'MTX', 'gold_futures': 'TGF', 'sector_futures': 'XIF'},
    }


# ---------------------------------------------------------------- how sure the rules are

def test_conviction_is_four_weights_on_four_things_counted_by_hand():
    """The model at 0.9 is 0.8 of the way from one half to certain; a 21-day return of 3% is 0.3 of the 10% that
    counts as full; institutions at 0.4 are 0.2 of the 2 that counts as full; a state five days old is half of ten."""
    signals = SignalGenerator(StrategyConfig()).generate(
        regime='TRENDING', ml_prob=0.9, taiex_price=20000.0, momentum_21d=0.03, realized_vol=0.2, institutional_flow=0.4,
        put_call_ratio=0.0, capital=2_000_000.0, margins={'MTX': 10_000.0, 'TGF': 50_000.0, 'XIF': 50_000.0}, regime_days=5)
    conviction = 0.40 * 0.8 + 0.25 * 0.3 + 0.15 * 0.2 + 0.20 * 0.5
    assert conviction == pytest.approx(0.525)
    assert [s.symbol for s in signals] == ['MTX', 'TGF', 'XIF'] and all(s.conviction == pytest.approx(0.525) for s in signals)
    index_leg = signals[0]
    assert index_leg.strength == pytest.approx(0.03 * 10 + 0.4 * 0.2), 'the return, and a fifth of what institutions add'
    # a tenth of the account buys the margin of 20 contracts; half of them times a strength of 0.38 is 3.8, so 3;
    # and 3 times (0.75 + half the conviction) is 3.04, so 3
    assert index_leg.target_contracts == 3

    capped = SignalGenerator(StrategyConfig()).generate(
        regime='CRASH', ml_prob=0.0, taiex_price=20000.0, momentum_21d=-0.5, realized_vol=0.4, institutional_flow=-9.0,
        put_call_ratio=0.0, capital=2_000_000.0, margins={'MTX': 10_000.0, 'TGF': 50_000.0, 'XIF': 50_000.0}, regime_days=400)
    assert all(s.conviction == pytest.approx(1.0) for s in capped), 'each of the four counts for no more than its weight'


def test_conviction_scales_a_position_between_three_quarters_and_one_and_a_quarter_rounded_down_and_never_to_nothing():
    scaled = SignalGenerator._apply_conviction
    assert [scaled(8, c) for c in (0.0, 0.25, 0.5, 1.0)] == [6, 7, 8, 10]
    assert [scaled(3, c) for c in (0.0, 0.49, 0.5, 1.0)] == [2, 2, 3, 3]
    assert scaled(1, 0.0) == 1 and scaled(0, 1.0) == 0, 'one contract stays one; none stays none'
    most = SignalGenerator._max_contracts
    assert most(2_000_000, 77_000) == 2 and most(2_000_000, 10_000) == 20, 'the contracts whose margin fits in a tenth of the account'
    assert most(2_000_000, 300_000) == 1 and most(2_000_000, None) == 1, 'and one at the least'
