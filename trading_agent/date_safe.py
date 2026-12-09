"""As-of-date price data and indicators (no look-ahead).

Re-implementation of the notebook's ``_daily_bars`` / ``_wilder_rsi`` /
``get_macd`` / dated ``get_price_history`` logic (cell 36, "Improvement 3").
Every function takes a decision date and only uses daily bars dated on or
before it. The notebook version is what ran; it fetched bars from yfinance
(Alpaca IEX as fallback). Here the caller passes a DataFrame, so the logic can
be tested offline.

Input: a DataFrame indexed by (tz-naive) dates with at least a ``Close``
column (``Open``/``High``/``Low``/``Volume`` for price history).
"""

from __future__ import annotations

import datetime as _dt
from typing import Optional

import pandas as pd

_PERIOD_ROWS = {"1d": 1, "5d": 5, "1mo": 21, "3mo": 63, "6mo": 126, "1y": 252}


def _now_new_york() -> _dt.datetime:
    from zoneinfo import ZoneInfo
    return _dt.datetime.now(ZoneInfo("America/New_York"))


def bars_as_of(df: pd.DataFrame, date, min_rows: int = 1,
               now_ny: Optional[_dt.datetime] = None) -> pd.DataFrame:
    """Rows dated <= ``date``. Returns an empty frame if fewer than ``min_rows``.

    If the last remaining bar is *today* (New York time) and the session has
    not closed yet (before 16:05 ET), it is a partial bar and is dropped, so a
    decision dated today never sees an intraday price as a close.
    ``date=None`` means live use: all rows are kept.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.sort_index()
    if date is not None:
        out = out[out.index <= pd.Timestamp(date)]
        now_ny = now_ny or _now_new_york()
        if len(out) and out.index[-1].date() == now_ny.date() and (now_ny.hour, now_ny.minute) < (16, 5):
            out = out.iloc[:-1]
    return out if len(out) >= min_rows else pd.DataFrame()


def wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI with Wilder smoothing (alpha = 1/period), the definition Alpha Vantage uses."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.where(avg_loss != 0, 100.0)


def rsi_band(value: float) -> str:
    """Plain-text interpretation shown to the model (so it cannot misread RSI)."""
    if value >= 70:
        return "OVERBOUGHT (>=70)"
    if value <= 30:
        return "OVERSOLD (<=30)"
    if value >= 60:
        return "NEUTRAL, upper half (60-70: approaching overbought, not overbought)"
    if value <= 40:
        return "NEUTRAL, lower half (30-40: approaching oversold, not oversold)"
    return "NEUTRAL (40-60: neither overbought nor oversold)"


def rsi_as_of(df: pd.DataFrame, date, period: int = 14,
              now_ny: Optional[_dt.datetime] = None) -> Optional[dict]:
    """RSI(period) from closes dated <= ``date``; ``None`` if too few bars."""
    bars = bars_as_of(df, date, min_rows=period + 1, now_ny=now_ny)
    if bars.empty:
        return None
    rsi = wilder_rsi(bars["Close"], period).dropna()
    value = float(rsi.iloc[-1])
    return {"value": value, "band": rsi_band(value), "as_of": rsi.index[-1].strftime("%Y-%m-%d")}


def macd_as_of(df: pd.DataFrame, date, fast: int = 12, slow: int = 26, signal: int = 9,
               min_rows: int = 35, now_ny: Optional[_dt.datetime] = None) -> Optional[dict]:
    """MACD(12,26,9) from closes dated <= ``date``; ``None`` if fewer than 35 bars."""
    bars = bars_as_of(df, date, min_rows=min_rows, now_ny=now_ny)
    if bars.empty:
        return None
    close = bars["Close"]
    macd = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    sig = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - sig
    m, s, h, h_prev = float(macd.iloc[-1]), float(sig.iloc[-1]), float(hist.iloc[-1]), float(hist.iloc[-2])
    crossover = None
    if (h > 0) != (h_prev > 0):
        crossover = "bullish" if h > 0 else "bearish"
    return {"macd": m, "signal": s, "hist": h,
            "trend": "bullish" if m > s else "bearish",
            "momentum": "rising" if h > h_prev else "falling",
            "fresh_crossover": crossover,
            "as_of": close.index[-1].strftime("%Y-%m-%d")}


def price_history_as_of(df: pd.DataFrame, date, period: str = "5d",
                        now_ny: Optional[_dt.datetime] = None) -> pd.DataFrame:
    """The last N daily bars dated <= ``date`` (N from the period, default 5)."""
    n_rows = _PERIOD_ROWS.get(str(period), 5)
    return bars_as_of(df, date, now_ny=now_ny).tail(n_rows)
