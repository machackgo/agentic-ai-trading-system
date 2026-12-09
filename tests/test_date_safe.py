import datetime as dt

import numpy as np
import pandas as pd
import pytest

from trading_agent.date_safe import (bars_as_of, macd_as_of, price_history_as_of, rsi_as_of,
                                     rsi_band, wilder_rsi)

AFTER_CLOSE = dt.datetime(2026, 12, 1, 20, 0)   # a fixed "now", later than every test bar


def make_bars(start="2026-06-01", end="2026-11-06", seed=0):
    idx = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, len(idx)))
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                         "Close": close, "Volume": 1000}, index=idx)


def test_no_bar_after_decision_date():
    df = make_bars()
    hist = price_history_as_of(df, "2026-10-10", "5d", now_ny=AFTER_CLOSE)
    assert len(hist) == 5
    assert (hist.index <= pd.Timestamp("2026-10-10")).all()
    assert hist.index[-1] == pd.Timestamp("2026-10-09")    # Oct 10 2026 is a Saturday
    # the undated (live) view returns the latest bars, i.e. "future" bars for an Oct 10 decision
    live = price_history_as_of(df, None, "5d")
    assert (live.index > pd.Timestamp("2026-10-10")).sum() == 5


def test_indicators_ignore_future_prices():
    """Look-ahead test: changing every price after the decision date must not change
    RSI, MACD or price history as of that date."""
    df = make_bars()
    altered = df.copy()
    future = altered.index > pd.Timestamp("2026-10-10")
    altered.loc[future, ["Open", "High", "Low", "Close"]] *= 3.0
    for fn in (rsi_as_of, macd_as_of):
        assert fn(df, "2026-10-10", now_ny=AFTER_CLOSE) == fn(altered, "2026-10-10", now_ny=AFTER_CLOSE)
    pd.testing.assert_frame_equal(price_history_as_of(df, "2026-10-10", now_ny=AFTER_CLOSE),
                                  price_history_as_of(altered, "2026-10-10", now_ny=AFTER_CLOSE))
    # sanity: the live values do change
    assert rsi_as_of(df, None) != rsi_as_of(altered, None)


def test_as_of_equals_computation_on_truncated_series():
    df = make_bars()
    trunc = df[df.index <= "2026-10-10"]
    exp_rsi = float(wilder_rsi(trunc["Close"]).iloc[-1])
    assert rsi_as_of(df, "2026-10-10", now_ny=AFTER_CLOSE)["value"] == pytest.approx(exp_rsi)
    c = trunc["Close"]
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    got = macd_as_of(df, "2026-10-10", now_ny=AFTER_CLOSE)
    assert got["macd"] == pytest.approx(float(macd.iloc[-1]))
    assert got["signal"] == pytest.approx(float(sig.iloc[-1]))
    assert got["hist"] == pytest.approx(float((macd - sig).iloc[-1]))
    assert got["as_of"] == "2026-10-09"


def test_wilder_rsi_matches_reference_loop():
    close = make_bars(seed=3)["Close"]
    n = 14
    d = np.diff(close.values)
    gains, losses = np.clip(d, 0, None), np.clip(-d, 0, None)
    # pandas ewm(adjust=False, min_periods=n) seeds with the first value, then recurses
    ag, al = gains[0], losses[0]
    for g, l in zip(gains[1:], losses[1:]):
        ag = ag + (g - ag) / n
        al = al + (l - al) / n
    expected = 100 - 100 / (1 + ag / al)
    assert float(wilder_rsi(close, n).iloc[-1]) == pytest.approx(expected)


def test_rsi_extremes_and_bands():
    up = pd.Series(np.arange(1.0, 40.0), index=pd.bdate_range("2026-01-01", periods=39))
    assert float(wilder_rsi(up).iloc[-1]) == 100.0
    assert rsi_band(70) == "OVERBOUGHT (>=70)"
    assert rsi_band(30) == "OVERSOLD (<=30)"
    assert rsi_band(49).startswith("NEUTRAL (40-60")
    assert "approaching overbought" in rsi_band(65)


def test_minimum_history():
    df = make_bars(start="2026-10-01", end="2026-10-30")      # ~22 bars
    assert rsi_as_of(df, "2026-10-30", now_ny=AFTER_CLOSE) is not None
    assert macd_as_of(df, "2026-10-30", now_ny=AFTER_CLOSE) is None   # needs 35 bars
    assert rsi_as_of(df, "2026-10-10", now_ny=AFTER_CLOSE) is None    # only 8 bars


def test_partial_today_bar_is_dropped_before_close():
    df = make_bars(end="2026-11-06")
    before_close = dt.datetime(2026, 11, 6, 11, 0)
    after_close = dt.datetime(2026, 11, 6, 16, 30)
    assert bars_as_of(df, "2026-11-06", now_ny=before_close).index[-1] == pd.Timestamp("2026-11-05")
    assert bars_as_of(df, "2026-11-06", now_ny=after_close).index[-1] == pd.Timestamp("2026-11-06")
