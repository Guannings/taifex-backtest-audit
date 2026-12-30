"""Nothing the strategy decides on a day may depend on a later day.

The way to show it: run twice, once on a price history and once on the same history with everything after some day D
replaced by a different future. Whatever was decided up to and including D has to come out the same.
"""
import numpy as np
import pandas as pd
import pytest

from invented import around, day_values, market, with_a_saturday, with_another_future, with_other_values
from taifex_backtest.data.features import FeatureEngineer, rolling_z
from taifex_backtest.strategy.regime import LABEL_HORIZONS, DEFAULT_VOL_THRESHOLD, UP_BY_MORE_THAN, TAIEXRegimeClassifier, forward_labels

HORIZON = max(LABEL_HORIZONS)


def trained(prices, config):
    fe = FeatureEngineer(config)
    classifier = TAIEXRegimeClassifier(config)
    probabilities = classifier.walk_forward_train(fe.compute_features(prices), fe.compute_returns(prices))
    return probabilities, classifier


# ---------------------------------------------------------------- labels

def test_a_label_is_the_sign_of_the_next_10_and_the_next_42_days_and_unknown_where_those_days_are_missing():
    rng = np.random.default_rng(3)
    returns = pd.Series(rng.normal(0, 0.01, 300), index=pd.bdate_range("2020-01-01", periods=300))
    labels = forward_labels(returns)
    r = returns.values
    for t in range(len(r)):
        if t + HORIZON >= len(r):
            assert np.isnan(labels.iloc[t]), f"day {t}: its 42 days ahead are not all in the sample"
        else:
            want = float(r[t + 1:t + 11].sum() > 0 and r[t + 1:t + 43].sum() > 0)
            assert labels.iloc[t] == want, f"day {t}"
    assert labels.isna().sum() == HORIZON
    assert set(labels.dropna().unique()) == {0.0, 1.0}


def test_a_label_does_not_look_at_its_own_day_or_any_day_before():
    returns = pd.Series(np.r_[np.full(100, -0.02), np.full(100, 0.01)], index=pd.bdate_range("2020-01-01", periods=200))
    labels = forward_labels(returns)
    assert labels.iloc[99] == 1.0, "day 99 falls 2%, and every day after it rises"
    assert labels.iloc[100 - HORIZON - 1] == 0.0, "all of its next 42 days still fall"


def test_a_price_that_ends_where_it_began_is_not_up_whatever_scale_it_is_on():
    """On whole-number prices a span can end exactly where it began. The sum of its returns is then zero but for
    rounding, and the sign of rounding changed with the scale of the series, which later changes of month set."""
    rng = np.random.default_rng(0)
    prices = pd.Series(12000.0 + np.cumsum(rng.integers(-120, 121, 600)), index=pd.bdate_range("2020-01-01", periods=600))
    ties = [t for t in range(len(prices) - HORIZON) if prices.iloc[t + 10] == prices.iloc[t] and prices.iloc[t + HORIZON] > prices.iloc[t]]
    if not ties:                                              # make one: day 300 ends its ten days where it began
        prices.iloc[310] = prices.iloc[300]
        prices.iloc[300 + HORIZON] = prices.iloc[300] + 500
        ties = [300]
    t = ties[0]
    signs = set()
    for scale in (1.0, 1.2345, 0.37, 7.77):
        returns = np.log((prices * scale) / (prices * scale).shift(1)).dropna()
        ten = returns.rolling(10).sum().shift(-10).loc[prices.index[t]]
        assert abs(ten) < UP_BY_MORE_THAN, 'zero but for rounding'
        signs.add(np.sign(ten))
        assert forward_labels(returns).loc[prices.index[t]] == 0.0, f'at scale {scale}: unchanged is not up'
    assert len(signs) > 1, 'and the rounding does change sign with the scale, which is why its sign must not be read'
    one_tick_up = prices.copy(); one_tick_up.iloc[t + 10] += 1
    returns = np.log(one_tick_up / one_tick_up.shift(1)).dropna()
    assert forward_labels(returns).loc[prices.index[t]] == 1.0, 'one point higher is up'
    assert UP_BY_MORE_THAN < 1 / 50000 / 1000, 'the margin is far below one tick on any index level'
    from taifex_backtest.config import StrategyConfig
    assert StrategyConfig().label_margin == UP_BY_MORE_THAN, 'and it is the margin the settings carry'


# ---------------------------------------------------------------- the model

def test_a_different_future_leaves_every_earlier_probability_as_it_was(small_config):
    prices = market()
    base, classifier = trained(prices, small_config)
    assert len(classifier.window_dates) >= 8
    days = [classifier.window_dates[2], classifier.window_dates[5], classifier.window_dates[5] + pd.Timedelta(days=40), prices.index[-200]]
    for day in days:
        other, _ = trained(with_another_future(prices, day), small_config)
        upto = base.index[base.index <= day]
        assert len(upto) > 600
        moved = (base.loc[upto] - other.loc[upto]).abs().max()
        assert moved == 0, f"probabilities up to {day.date()} moved by {moved} when only later prices changed"
        later = base.index[base.index > day]
        assert (base.loc[later] - other.loc[later]).abs().max() > 0.01, "and the later ones do differ, so the two runs were not the same run"


def test_training_ends_42_trading_days_before_its_test_window_opens(small_config):
    prices = market()
    _, classifier = trained(prices, small_config)
    features = FeatureEngineer(small_config).compute_features(prices)
    at = features.index.get_indexer
    assert len(classifier.train_ends) == len(classifier.window_dates) >= 8
    for last_trained, first_tested in zip(classifier.train_ends, classifier.window_dates):
        gap = at([first_tested])[0] - at([last_trained])[0]
        assert gap == HORIZON + 1, f"window of {first_tested.date()}: trained up to {last_trained.date()}, {gap} trading days before"


def test_with_the_gap_taken_out_the_future_is_back_in_the_training(small_config):
    from dataclasses import replace
    assert small_config.label_gap_days is None, 'the default is the full 42 days'
    leaky = replace(small_config, label_gap_days=0)
    prices = market()
    base, classifier = trained(prices, leaky)
    at = FeatureEngineer(leaky).compute_features(prices).index.get_indexer
    assert all(at([w])[0] - at([e])[0] == 1 for e, w in zip(classifier.train_ends, classifier.window_dates)), 'training runs up to the day before the window'
    moved = 0.0
    for day in [classifier.window_dates[2], classifier.window_dates[5], classifier.window_dates[7]]:
        other, _ = trained(with_another_future(prices, day), leaky)
        upto = base.index[base.index <= day]
        moved = max(moved, float((base.loc[upto] - other.loc[upto]).abs().max()))
    assert moved > 0.001, 'and a different future now does move earlier probabilities'
    for gap in (41, 42, 60):
        _, c = trained(prices, replace(small_config, label_gap_days=gap))
        assert all(at([w])[0] - at([e])[0] == gap + 1 for e, w in zip(c.train_ends, c.window_dates))


def test_every_day_with_features_gets_a_probability_the_last_ones_too(small_config):
    prices = market()
    probabilities, classifier = trained(prices, small_config)
    first = classifier.window_dates[0]
    assert probabilities.index[-1] == prices.index[-1]
    assert probabilities.loc[first:].notna().all()
    assert probabilities.loc[:first].iloc[:-1].isna().all(), "nothing before the first test window"
    assert ((probabilities.dropna() >= 0) & (probabilities.dropna() <= 1)).all()


def test_the_accuracy_it_reports_counts_only_days_whose_label_is_known(small_config):
    prices = market()
    probabilities, classifier = trained(prices, small_config)
    fe = FeatureEngineer(small_config)
    labels = forward_labels(fe.compute_returns(prices))
    last_window = classifier.window_dates[-1]
    in_window = labels.loc[last_window:]
    assert in_window.isna().sum() == HORIZON and in_window.notna().sum() > 10, 'the last window has days with a label and days without'
    assert len(classifier.test_scores) == len(classifier.window_dates)
    # the last window's score, counted again from the unsmoothed answers of the model as it stands after that window
    features = fe.compute_features(prices).loc[last_window:]
    answers = pd.Series((classifier.predict_proba(features) > 0.5).astype(float), index=features.index)
    known = in_window.dropna().index
    assert classifier.test_scores[-1] == pytest.approx((answers.loc[known] == in_window.loc[known]).mean()), 'right on the days with a label, of the days with a label'
    counted_as_wrong = (answers.reindex(in_window.index) == in_window).mean()
    assert abs(counted_as_wrong - classifier.test_scores[-1]) > 0.05, 'which is not what counting the unlabelled days as misses would give'


# ---------------------------------------------------------------- the volatility line

def test_the_volatility_line_of_a_day_is_made_from_days_up_to_it(small_config):
    prices = market()
    _, classifier = trained(prices, small_config)
    day = prices.index[-300]
    _, other = trained(with_another_future(prices, day), small_config)
    upto = classifier.vol_thresholds.index[classifier.vol_thresholds.index <= day]
    assert (classifier.vol_thresholds.loc[upto] - other.vol_thresholds.loc[upto]).abs().max() == 0
    assert classifier.vol_threshold_on(day) == other.vol_threshold_on(day)
    assert classifier.vol_threshold_on(prices.index[-1]) != other.vol_threshold_on(prices.index[-1])
    vol = FeatureEngineer(small_config).compute_features(prices)["realized_vol"]
    assert classifier.vol_threshold_on(day) == pytest.approx(vol.loc[:day].iloc[-252:].quantile(0.75))
    assert classifier.vol_threshold == classifier.vol_threshold_on(prices.index[-1]), "the dateless value is the latest"


def test_before_any_history_the_line_is_the_default(small_config):
    classifier = TAIEXRegimeClassifier(small_config)
    assert classifier.vol_threshold_on("2020-01-01") == DEFAULT_VOL_THRESHOLD
    _, classifier = trained(market(), small_config)
    assert classifier.vol_threshold_on("1999-01-01") == DEFAULT_VOL_THRESHOLD


def test_the_regime_is_read_against_the_line_it_is_given(small_config):
    classifier = TAIEXRegimeClassifier(small_config)
    quiet = dict(ml_prob=0.5, taiex_above_sma=True, current_vol=0.20, momentum_21d=0.0)
    assert classifier.get_regime(**quiet, vol_threshold=0.25) == "QUIET"
    assert classifier.get_regime(**quiet, vol_threshold=0.15) == "VOLATILE"
    assert classifier.get_regime(**quiet) == "QUIET", "with no line given, the latest one (here the default, 0.25)"


# ---------------------------------------------------------------- features

def every_input(prices, day=None):
    """Invented series for all the model's inputs; with `day`, each one takes another path after it."""
    gold = around(market(days=len(prices), seed=5, start=prices.index[0].strftime('%Y-%m-%d')), 6500)
    put_call, dollar = day_values(prices.index, 'put_call'), day_values(prices.index, 'usdtwd')
    flow = day_values(prices.index, 'usdtwd', seed=21) - 30.0
    spread = day_values(prices.index, 'put_call', seed=31) * 40.0
    if day is not None:
        prices, gold = with_another_future(prices, day), with_another_future(gold, day, seed=98)
        put_call, dollar, flow = with_other_values(put_call, day), with_other_values(dollar, day), with_other_values(flow + 30.0, day) - 30.0
        spread = with_other_values(spread / 40.0, day, seed=78) * 40.0
    return dict(taiex_prices=prices, institutional_net=flow, put_call_ratio=put_call, front_month_price=prices,
                back_month_price=prices + spread, gold_prices=gold, fx_prices=dollar)


def test_a_feature_of_a_day_is_made_from_days_up_to_it_and_early_days_are_dropped_not_filled_backwards(small_config):
    prices = market()
    fe = FeatureEngineer(small_config)
    for given in [dict(taiex_prices=prices), every_input(prices)]:
        features = fe.compute_features(**given)
        assert list(features.columns) == fe.FEATURE_NAMES and features.notna().all().all()
        assert features.index[0] >= prices.index[small_config.sma_lookback - 1], "no row before the 200-day average exists"
        day = prices.index[-400]
        other = fe.compute_features(**(every_input(prices, day) if len(given) > 1 else dict(taiex_prices=with_another_future(prices, day))))
        upto = features.index[features.index <= day]
        assert (features.loc[upto] - other.loc[upto]).abs().max().max() == 0
        later = features.index[features.index > day]
        fed = [c for c in features.columns if features[c].abs().max() > 0]
        assert ((features.loc[later, fed] - other.loc[later, fed]).abs().max() > 0).all(), 'and every input that is fed does follow its series afterwards'
    assert len(fed) == 13, 'with a series for each, all thirteen inputs are alive'
    alone = fe.compute_features(prices)
    assert (alone[['institutional_flow', 'put_call_ratio', 'term_structure_slope', 'gold_momentum', 'fx_momentum', 'cross_asset_corr']] == 0).all().all(), \
        'an input without a series is 0 on every day'


def test_an_input_measured_against_its_own_last_60_days():
    values = day_values(pd.bdate_range('2020-01-01', periods=200), 'put_call')
    z = rolling_z(values)
    assert z.iloc[:59].isna().all() and z.iloc[59:].notna().all(), 'no value until 60 days are in'
    for t in (59, 100, 199):
        window = values.iloc[t - 59:t + 1]
        assert z.iloc[t] == pytest.approx((values.iloc[t] - window.mean()) / window.std(ddof=1))
    spike = values.copy(); spike.iloc[150] = 50.0
    assert rolling_z(spike).iloc[150] == 3.0, 'held within -3 and 3'
    flat = pd.Series(7.0, index=values.index)
    assert (rolling_z(flat).iloc[59:] == 0).all(), 'a series that did not move says nothing: 0, not a gap'
    holed = values.copy(); holed.iloc[[100, 131]] = np.nan
    z = rolling_z(holed)
    assert z.iloc[[100, 131]].isna().all() and z.drop(z.index[[100, 131]]).iloc[59:].notna().all(), 'a missing day costs that day only'
    window = holed.iloc[101 - 59:102].dropna()
    assert len(window) == 59 and z.iloc[101] == pytest.approx((holed.iloc[101] - window.mean()) / window.std(ddof=1)), 'the day after: the 59 days that have a value'
    sparse = values.copy(); sparse.iloc[60:80] = np.nan
    assert rolling_z(sparse).iloc[80:95].isna().all(), 'with fewer than 45 of the 60 there is no value'


# ---------------------------------------------------------------- the whole backtest

DECIDED = ["regime", "ml_prob", "realized_vol", "momentum_21d", "num_positions", "pos_MTX", "pos_TGF", "pos_XIF", "target_MTX", "target_TGF", "target_XIF"]
BOOKED = ["equity", "realized_pnl", "fees", "margin_util"]


def same_up_to(first, second, day):
    """Everything a run decided and booked up to and including `day`: the day's own decision and the targets it
    wrote for the next open are part of it."""
    upto = first.index[first.index <= day]
    assert len(upto) > 250 and first["num_positions"].max() > 0, "the strategy did trade"
    assert first.loc[upto, ["target_MTX", "target_TGF", "target_XIF"]].notna().any(axis=1).sum() > 10, "and wrote targets on many days"
    pd.testing.assert_frame_equal(first.loc[upto, DECIDED + BOOKED], second.loc[upto, DECIDED + BOOKED], check_exact=True)


def test_a_different_future_leaves_the_backtest_up_to_that_day_as_it_was(small_config, invented_market):
    from taifex_backtest.backtest.engine import BacktestEngine
    prices = around(market(days=2300, start='2018-06-01'), 15000)
    start, end = prices.index[-420].strftime("%Y-%m-%d"), prices.index[-1].strftime("%Y-%m-%d")
    train_start = prices.index[650].strftime("%Y-%m-%d")
    first = BacktestEngine(small_config).run(invented_market(prices), start_date=start, end_date=end, train_start=train_start)
    for day in [prices.index[-150], prices.index[-97], prices.index[-31]]:
        second = BacktestEngine(small_config).run(invented_market(with_another_future(prices, day)), start_date=start, end_date=end, train_start=train_start)
        same_up_to(first, second, day)
        assert (first["equity"] != second["equity"]).any()


def test_nor_does_a_different_future_of_everything_else_including_the_levels_later_months_trade_at(small_config, invented_market):
    """The gold and sector futures, the put/call ratio and the dollar rate take other paths after the day too, and the
    contract months first listed after it trade at other levels. Each series runs forward from its first day, so
    not one digit of it before the day may differ, and no decision and no dollar either."""
    from taifex_backtest.backtest.engine import BacktestEngine
    prices = around(market(days=2300, start='2018-06-01'), 15000)
    day = prices.index[-150]
    start, end = prices.index[-420].strftime("%Y-%m-%d"), prices.index[-1].strftime("%Y-%m-%d")
    train_start = prices.index[650].strftime("%Y-%m-%d")
    one, other = invented_market(prices), invented_market(with_another_future(prices, day), other_future_after=day)
    upto = one.index_prices.index[one.index_prices.index <= day]

    for symbol in ['TX', 'MTX', 'TGF', 'XIF']:
        pd.testing.assert_frame_equal(one.series[symbol].loc[upto], other.series[symbol].loc[upto], check_exact=True)
        after = one.series[symbol].index[-1]
        assert one.series[symbol].loc[after, 'adj_settlement'] / one.series[symbol].loc[after, 'settlement'] != \
            pytest.approx(other.series[symbol].loc[after, 'adj_settlement'] / other.series[symbol].loc[after, 'settlement'], rel=1e-3), \
            f'{symbol}: later months do trade at other levels in the other future'
    for name in ['put_call', 'usdtwd']:
        assert (one.extra[name].loc[upto] == other.extra[name].loc[upto]).all() and (one.extra[name].iloc[-100:] != other.extra[name].iloc[-100:]).any()

    first = BacktestEngine(small_config).run(one, start_date=start, end_date=end, train_start=train_start)
    second = BacktestEngine(small_config).run(other, start_date=start, end_date=end, train_start=train_start)
    same_up_to(first, second, day)
    assert (first["equity"] != second["equity"]).any()


def files_as_downloaded_on(whole, target, day):
    """Copy a folder of the exchange's files as it would have stood on `day`: no later month, and of the month of
    `day` only the rows up to it."""
    stamp = day.strftime('%Y/%m/%d')
    for source in sorted((whole / 'raw').glob('*/*.csv')):
        if source.stem > day.strftime('%Y-%m'):
            continue
        lines = source.read_bytes().decode('ms950').split('\r\n')
        kept = [lines[0]] + [line for line in lines[1:] if line and line[:10] <= stamp]
        out = target / 'raw' / source.parent.name / source.name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(('\r\n'.join(kept) + '\r\n').encode('ms950'))
    return target


def test_nor_does_it_matter_where_the_files_end(small_config, tmp_path):
    """The same files cut off at a day, as they would have been downloaded on it: the run on them is the run on
    the whole files, up to that day. Days late in a month are among the cuts, when a contract month is about to end
    or ends that very day."""
    from conftest import write_market
    from invented import third_weekday_from_the_end
    from taifex_backtest.backtest.engine import BacktestEngine, Market
    prices = around(market(days=2300, start='2018-06-01'), 15000)
    start, train_start = prices.index[-420].strftime("%Y-%m-%d"), prices.index[650].strftime("%Y-%m-%d")
    folder = write_market(tmp_path / 'whole', prices)
    whole = BacktestEngine(small_config).run(Market.from_folder(folder, ['MTX', 'TGF', 'XIF']),
                                             start_date=start, end_date=prices.index[-1].strftime("%Y-%m-%d"), train_start=train_start)
    window = prices.index[-140:-20]
    golds_last_day = [d for d in window if d == third_weekday_from_the_end(d.year, d.month)][:2]
    third_wednesdays = [d for d in window if d.dayofweek == 2 and 15 <= d.day <= 21][:1]
    others = [d for d in window if d.day in (3, 19, 20)][:3]
    assert len(golds_last_day) == 2 and len(third_wednesdays) == 1 and len(others) == 3
    for i, day in enumerate(golds_last_day + third_wednesdays + others):
        cut = BacktestEngine(small_config).run(Market.from_folder(files_as_downloaded_on(folder, tmp_path / f'cut{i}', day), ['MTX', 'TGF', 'XIF']),
                                               start_date=start, end_date=day.strftime("%Y-%m-%d"), train_start=train_start)
        assert cut.index[-1] == day
        same_up_to(whole, cut, day)


# ---------------------------------------------------------------- what the second review found still hanging on later rows

def prepared_up_to(market_, config, train_start, day):
    """Every input, every probability and the volatility line of a preparation, up to and including `day`."""
    from taifex_backtest.backtest.engine import BacktestEngine
    prepared = BacktestEngine(config).prepare(market_, train_start=train_start)
    upto = lambda frame: frame[frame.index <= day]
    return {'inputs': upto(prepared.features), 'probabilities': upto(prepared.ml_probs).to_frame('p'), 'above the average': upto(prepared.above_sma).to_frame('above'),
            'volatility line': upto(prepared.classifier.vol_thresholds).to_frame('line'), 'windows': [d for d in prepared.classifier.window_dates if d <= day]}


def the_same(one, other):
    for name in ['inputs', 'probabilities', 'above the average', 'volatility line']:
        assert len(one[name]) > 0, name
        pd.testing.assert_frame_equal(one[name], other[name], check_exact=True, obj=name)
    assert one['windows'] == other['windows']


def test_a_different_future_leaves_every_input_probability_and_line_up_to_that_day_as_it_was(small_config, invented_market):
    """The engine's records show what was decided. This compares what the decisions are made from, digit for digit:
    the thirteen inputs (the spread between contract months among them, which has days without a figure), the
    probabilities, and the line between a quiet market and a volatile one, its first year included."""
    prices = around(market(days=2300, start='2018-06-01'), 15000)
    train_start = prices.index[650].strftime("%Y-%m-%d")
    one = invented_market(prices)
    gaps = one.series['TX']['next_settlement'].isna()
    assert 20 < gaps.sum() < len(gaps) / 5, 'the invented files have the days without a next month that the real ones had until 2018'
    for day in [prices.index[700], prices.index[905], prices.index[1500], prices.index[-150]]:      # the second is in the line's first year
        other = invented_market(with_another_future(prices, day), other_future_after=day)
        the_same(prepared_up_to(one, small_config, train_start, day), prepared_up_to(other, small_config, train_start, day))
    line = prepared_up_to(one, small_config, train_start, prices.index[-1])['volatility line']['line']
    assert line.notna().sum() > 1000 and line.iloc[:300].notna().sum() > 200, 'the line has values in its first year, which the comparison covers'
    slope = prepared_up_to(one, small_config, train_start, prices.index[-1])['inputs']['term_structure_slope']
    assert (slope != 0).sum() > 1000


def files_with_the_exchange_shut_on(whole, target, day):
    """Copy a folder of the exchange's files without any row of `day`: a day on which it did not open."""
    stamp = day.strftime('%Y/%m/%d')
    for source in sorted((whole / 'raw').glob('*/*.csv')):
        lines = source.read_bytes().decode('ms950').split('\r\n')
        kept = [lines[0]] + [line for line in lines[1:] if line and line[:10] != stamp]
        assert len(kept) < len([line for line in lines if line]) or source.stem != day.strftime('%Y-%m'), f'{source.name} has no row of that day to leave out'
        out = target / 'raw' / source.parent.name / source.name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(('\r\n'.join(kept) + '\r\n').encode('ms950'))
    return target


@pytest.mark.parametrize("first, shut, saturday, falls_on, opens_on", [
    (650, False, False, 'Monday', 'that day'),
    (653, False, False, 'Saturday', 'the Friday before'),
    (654, False, False, 'Sunday', 'the Friday before'),
    (650, 'that day', False, 'Monday', 'the first trading day after'),
    (652, 'that day', False, 'Friday', 'the first trading day after'),          # shut on the Friday itself: the Monday, not the Thursday
    (654, 'the Friday before', False, 'Sunday', 'the first trading day after'),  # a weekend date behind a shut Friday: the Monday too
    (653, False, 'that day', 'Saturday', 'the Friday before'),                  # a Saturday the exchange is open on: the Friday all the same
    (654, False, 'the day before', 'Sunday', 'the Friday before'),              # a Sunday behind an open Saturday: the Friday, not the Saturday
])
def test_files_that_end_before_the_first_window_give_no_day_a_model(small_config, tmp_path, first, shut, saturday, falls_on, opens_on):
    """The model's first window opens a set number of years after the first day with inputs: on that date, on the
    Friday before it when it is a Saturday or Sunday, and on the first trading day after it when the exchange is
    shut that day. Files that end before the window opens must give no day a model, and files that end on the day
    it opens must give that day the model longer files give it.

    Placed on the last trading day on or before the date, as the contest's code had it, the opening day of a date
    that is no trading day could only be known from a later row: files that ended on it gave it no model, and files
    one trading day longer gave it one. This test then had one date, a Monday on which the invented exchange is
    open, and passed.

    The last two calendars have a Saturday on which the exchange is open, as the real one was on eleven Saturdays
    from 2013 to 2018. On the Friday nobody can know from the files that the Saturday will have rows, so the window
    opens on the Friday whether it does or not."""
    from conftest import write_market
    from taifex_backtest.backtest.engine import BacktestEngine, Market
    prices = around(market(days=2300, start='2018-06-01'), 15000)
    train_start = prices.index[first].strftime("%Y-%m-%d")
    date = prices.index[first] + pd.DateOffset(years=small_config.walk_forward_initial_years)
    assert date.day_name() == falls_on
    open_saturday = {'that day': date, 'the day before': date - pd.Timedelta(days=1)}[saturday] if saturday else None
    if saturday:
        prices = with_a_saturday(prices, open_saturday)
    folder = write_market(tmp_path / 'written', prices)
    friday_before = date - pd.Timedelta(days=date.weekday() - 4)
    if shut:
        folder = files_with_the_exchange_shut_on(folder, tmp_path / 'whole', {'that day': date, 'the Friday before': friday_before}[shut])
    whole_market = Market.from_folder(folder, ['MTX', 'TGF', 'XIF'])
    whole = BacktestEngine(small_config).prepare(whole_market, train_start=train_start)
    days = whole.ml_probs.index
    assert whole.features.index[0] == prices.index[first], 'the first day with inputs is the day training starts from'
    assert (date in days) == (opens_on == 'that day' or saturday == 'that day')
    if saturday:
        assert open_saturday in days and all(open_saturday in whole_market.series[s].index for s in ['TX', 'MTX', 'TGF', 'XIF']), \
            'every contract has rows on that Saturday'
        assert days[days <= date][-1] == open_saturday != friday_before, 'the last trading day on or before the date is the Saturday'
    opens = whole.classifier.window_dates[0]
    assert opens == {'that day': date, 'the Friday before': date - pd.Timedelta(days=date.weekday() - 4),
                     'the first trading day after': days[days > date][0]}[opens_on]
    assert whole.ml_probs[whole.ml_probs.index < opens].isna().all() and whole.ml_probs[whole.ml_probs.index >= opens].notna().all()
    # the one date this test used to have is looked at from three days before the window; the others from the day before it
    before = [days[days < opens][-200], days[days < opens][-21], days[days < opens][-1]] if (first, shut) == (650, False) else [days[days < opens][-1]]
    if shut == 'the Friday before':
        assert friday_before not in days and days[days < opens][-1] == friday_before - pd.Timedelta(days=1), 'the day before the window is the Thursday'
    start = prices.index[700].strftime("%Y-%m-%d")
    run_whole = BacktestEngine(small_config).run(whole_market, start_date=start, end_date=prices.index[-1].strftime("%Y-%m-%d"), train_start=train_start)
    # with an open Saturday, the files are also cut on it: the day after the window has opened
    for i, day in enumerate(before + [opens] + ([open_saturday] if saturday else [])):
        cut_market = Market.from_folder(files_as_downloaded_on(folder, tmp_path / f'early{i}', day), ['MTX', 'TGF', 'XIF'])
        cut = BacktestEngine(small_config).prepare(cut_market, train_start=train_start)
        assert cut.ml_probs.index[-1] == day
        if day < opens:
            assert cut.ml_probs.isna().all() and cut.classifier.window_dates == [], f'files that end on {day.date()} have no model for any day'
        else:
            assert cut.classifier.window_dates == [opens] and cut.ml_probs.loc[opens] == whole.ml_probs.loc[opens], 'and on the day the window opens they have the same one'
        the_same(prepared_up_to(whole_market, small_config, train_start, day), prepared_up_to(cut_market, small_config, train_start, day))
        run_cut = BacktestEngine(small_config).run(cut_market, start_date=start, end_date=day.strftime("%Y-%m-%d"), train_start=train_start)
        same_up_to(run_whole, run_cut, day)


def test_the_first_window_never_opens_before_500_days_with_inputs_are_in(small_config, tmp_path):
    """There is a floor under the rule above. Asked for one year before the first window, the date is some 260
    invented days after the first day with inputs; the window opens on the 501st such day. That day can be told on
    the day as well: files that end the day before give no day a model, and files that end on it give it the model
    the whole files give."""
    from dataclasses import replace
    from conftest import write_market
    from taifex_backtest.backtest.engine import BacktestEngine, Market
    config = replace(small_config, walk_forward_initial_years=1)
    prices = around(market(days=2300, start='2018-06-01'), 15000)
    train_start = prices.index[650].strftime("%Y-%m-%d")
    folder = write_market(tmp_path / 'written', prices)
    whole_market = Market.from_folder(folder, ['MTX', 'TGF', 'XIF'])
    whole = BacktestEngine(config).prepare(whole_market, train_start=train_start)
    days = whole.ml_probs.index
    assert days[0] == whole.features.index[0] == prices.index[650]
    date = days[0] + pd.DateOffset(years=1)
    assert 250 < days.get_indexer([date], method='bfill')[0] < 270, 'a year after the first day with inputs is far short of 500 days'
    opens = whole.classifier.window_dates[0]
    assert opens == days[500] and len(days[days < opens]) == 500, 'the window opens on the 501st day with inputs'
    assert whole.ml_probs[days < opens].isna().all() and whole.ml_probs[days >= opens].notna().all()
    by_the_date = date - pd.Timedelta(days=date.weekday() - 4) if date.weekday() >= 5 else date     # a Saturday here: the Friday before
    assert whole.classifier.first_window_from == by_the_date < opens, 'the day the date alone would give is noted, and it is long before the floor'
    assert BacktestEngine(small_config).prepare(whole_market, train_start=train_start).classifier.window_dates[0] > opens, \
        'with three years asked for the floor does not come into it'
    start = prices.index[700].strftime("%Y-%m-%d")
    run_whole = BacktestEngine(config).run(whole_market, start_date=start, end_date=prices.index[-1].strftime("%Y-%m-%d"), train_start=train_start)
    for i, day in enumerate([days[499], opens]):
        cut_market = Market.from_folder(files_as_downloaded_on(folder, tmp_path / f'early{i}', day), ['MTX', 'TGF', 'XIF'])
        cut = BacktestEngine(config).prepare(cut_market, train_start=train_start)
        assert cut.ml_probs.index[-1] == day
        if day < opens:
            assert cut.ml_probs.isna().all() and cut.classifier.window_dates == [], 'files that end on the 500th day have no model for any day'
        else:
            assert cut.classifier.window_dates == [opens] and cut.ml_probs.loc[opens] == whole.ml_probs.loc[opens], 'and on the 501st they have the same one'
        the_same(prepared_up_to(whole_market, config, train_start, day), prepared_up_to(cut_market, config, train_start, day))
        run_cut = BacktestEngine(config).run(cut_market, start_date=start, end_date=day.strftime("%Y-%m-%d"), train_start=train_start)
        same_up_to(run_whole, run_cut, day)


def a_days_rows(day, months):
    """Rows of the exchange's daily file for one day, as `daily.load` gives them: {month: (settlement, volume)}."""
    return [{'date': pd.Timestamp(day), 'code': 'TX', 'expiry': month, 'open': price - 5.0, 'high': price + 9.0, 'low': price - 9.0, 'close': price,
             'settlement': price, 'volume': float(volume), 'open_interest': 1000.0, 'session': 'regular'} for month, (price, volume) in months.items()]


def test_the_month_after_the_one_held_is_the_calendars_not_what_a_longer_file_goes_on_to_list():
    """Until 2018 a new contract month was first listed the day after the one before it expired. On that day the file
    held the month now nearest, the quarterly months, and not yet the month after. Taken as "the next one the file
    has", the month after was then a quarterly month in a file that ends that day, and the right one in a file that
    runs on: a figure for the same day that hangs on where the file ends."""
    from taifex_backtest.data import daily
    rows = []
    rows += a_days_rows('2017-05-15', {'201705': (9900.0, 900), '201706': (9880.0, 300), '201709': (9800.0, 40)})
    rows += a_days_rows('2017-05-16', {'201705': (9910.0, 800), '201706': (9890.0, 400), '201709': (9810.0, 50)})
    rows += a_days_rows('2017-05-17', {'201706': (9905.0, 950), '201709': (9825.0, 60)})                       # the third Wednesday: 201705 is gone, 201707 not listed yet
    whole = rows + a_days_rows('2017-05-18', {'201706': (9915.0, 900), '201707': (9895.0, 20), '201709': (9835.0, 70)}) \
                 + a_days_rows('2017-05-19', {'201706': (9925.0, 850), '201707': (9902.0, 35), '201709': (9840.0, 80)})
    cut, runs_on = pd.DataFrame(rows), pd.DataFrame(whole)
    by_calendar = lambda table: daily.continuous(table, held_until=daily.third_wednesday, months_apart=1)
    short, long_ = by_calendar(cut), by_calendar(runs_on)
    pd.testing.assert_frame_equal(short, long_.loc[short.index], check_exact=True)
    assert list(long_['month']) == ['201705', '201705', '201706', '201706', '201706']
    assert np.isnan(long_.loc['2017-05-17', 'next_settlement']) and np.isnan(long_.loc['2017-05-17', 'next_volume']), 'not listed that day: no figure, in either file'
    assert list(long_['next_settlement'].iloc[[0, 1, 3, 4]]) == [9880.0, 9890.0, 9895.0, 9902.0] and list(long_['next_volume'].iloc[[0, 1, 3, 4]]) == [300.0, 400.0, 20.0, 35.0]

    by_the_file = lambda table: daily.continuous(table, held_until=daily.third_wednesday)
    assert by_the_file(cut).loc['2017-05-17', 'next_settlement'] == 9825.0, 'read from the file, the day gets the quarterly month in the file that ends on it'
    assert np.isnan(by_the_file(runs_on).loc['2017-05-17', 'next_settlement']), 'and none in the file that runs on'
    assert daily.month_after('201705') == '201706' and daily.month_after('201712') == '201801' and daily.month_after('202612', 2) == '202702' and daily.month_after('202610', 2) == '202612'


def test_each_contract_names_how_far_apart_its_months_are():
    from taifex_backtest.data.contracts import CONTRACT_SPECS
    assert {symbol: spec.months_apart for symbol, spec in CONTRACT_SPECS.items() if symbol in ('TX', 'MTX', 'XIF', 'TGF')} == {'TX': 1, 'MTX': 1, 'XIF': 1, 'TGF': 2}


def test_nor_does_the_spread_between_months_depend_on_where_the_files_end(small_config, tmp_path):
    """Cut on the first day of a new contract month, when the invented files (like the real ones until 2018) do not
    list the month after yet: every column of every series is, up to that day, what the whole files give."""
    from conftest import write_market
    from taifex_backtest.backtest.engine import Market
    prices = around(market(days=2300, start='2018-06-01'), 15000)
    folder = write_market(tmp_path / 'whole', prices)
    whole = Market.from_folder(folder, ['MTX', 'TGF', 'XIF'])
    first_days = whole.series['TX'].index[whole.series['TX']['rolled']]
    without = [d for d in first_days if np.isnan(whole.series['TX'].loc[d, 'next_settlement'])]
    assert len(without) > 20, 'first days in a new month on which the month after is not listed yet'
    for i, day in enumerate([without[5], without[20], first_days[30], first_days[31]]):
        cut = Market.from_folder(files_as_downloaded_on(folder, tmp_path / f'roll{i}', day), ['MTX', 'TGF', 'XIF'])
        for symbol in ['TX', 'MTX', 'TGF', 'XIF']:
            upto = whole.series[symbol][whole.series[symbol].index <= day]
            pd.testing.assert_frame_equal(cut.series[symbol], upto, check_exact=True, obj=f'{symbol}, files that end on {day.date()}')
