"""Task 2 market-data tools with an as-of-date argument (no look-ahead).

Student-authored code extracted from the CS554 Assignment 2 notebook
(cells: 36, 41).

NOT RUNNABLE STANDALONE. This code ran inside the course-provided notebook
framework, which is not included in this repository (model loading, the Alpaca
wrapper, the tool registry/dispatcher, JSON utilities, the backtester and the
data collector are course material). Names such as `CACHE_DIR`, `WHITELIST`,
`dispatch_tool`, `register_tool`, `get_state`, `submit_order`, `run_backtest`,
`_parse_tool_call`, `_validate_decisions`, `extract_json_array`,
`_build_tools_prompt` and `SimulatedPortfolio` refer to that framework.
Course-written docstrings, TODO text, prompts and stub code were removed; short
docstrings marked "(docstring rewritten)" are mine. Lines removed on purpose are
marked with "[omitted]" comments.

The `register_tool(...)` calls of the course registry are omitted; each tool
was registered under the same name the course template uses.
"""

# ── [Student] Shared helpers: as-of-date daily bars, RSI, Alpha Vantage guard ──
# Backtest safety: every tool accepts an optional `date` ("YYYY-MM-DD").
# llm_agent_decide() injects the backtest date, so on a historical day the
# tools only see bars up to and including that day's close (no look-ahead),
# and never call live endpoints. date=None means live trading.
import re as _re2

_BARS_CACHE = {}          # symbol -> {"df": DataFrame, "t": fetch time}
_AV_STATE = {"day": None, "calls": 0, "last": 0.0}


def _redact(msg) -> str:
    """Remove API keys from any provider message before it is printed or shown."""
    msg = str(msg)
    for k in (globals().get("ALPHA_VANTAGE_API_KEY"), globals().get("ALPACA_API_KEY"),
              globals().get("ALPACA_SECRET_KEY")):
        if isinstance(k, str) and len(k) >= 8 and k in msg:
            msg = msg.replace(k, "[REDACTED]")
    msg = _re2.sub(r"(API key as )\S+", r"\1[REDACTED]", msg)
    msg = _re2.sub(r"(apikey=)[^&\s]+", r"\1[REDACTED]", msg, flags=_re2.I)
    return msg


def _alpaca_daily_bars(symbol: str):
    """Fallback daily bars from Alpaca market data (IEX feed, split-adjusted)."""
    start = (datetime.date.today() - datetime.timedelta(days=400)).isoformat()
    r = requests.get(f"https://data.alpaca.markets/v2/stocks/{symbol}/bars",
                     params={"timeframe": "1Day", "start": start, "limit": 1000,
                             "adjustment": "all", "feed": "iex"},
                     headers={"APCA-API-KEY-ID": ALPACA_API_KEY,
                              "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY},
                     timeout=20)
    if r.status_code != 200:
        return pd.DataFrame()
    bars = r.json().get("bars") or []
    if not bars:
        return pd.DataFrame()
    df = pd.DataFrame(bars)
    df.index = pd.to_datetime(df["t"]).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
    return df[["Open", "High", "Low", "Close", "Volume"]]


def _daily_bars(symbol: str, date: str = None, min_rows: int = 1):
    """Daily OHLCV bars for `symbol`, only rows dated <= `date` (if given).

    Source: yfinance (the same source the 1.14 backtest uses for fill prices),
    cached per session (refreshed every 15 min for live use); Alpaca IEX bars
    are the fallback if yfinance returns nothing.
    """
    symbol = str(symbol).strip().upper()
    ent = _BARS_CACHE.get(symbol)
    if ent is None or (date is None and time.time() - ent["t"] > 900):
        df = pd.DataFrame()
        try:
            df = yf.Ticker(symbol).history(period="1y", auto_adjust=True)
        except Exception:
            df = pd.DataFrame()
        if df is None or df.empty:
            try:
                df = _alpaca_daily_bars(symbol)
            except Exception:
                df = pd.DataFrame()
        if df is not None and not df.empty:
            idx = pd.to_datetime(df.index)
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_localize(None)
            df = df.copy()
            df.index = idx.normalize()
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df = df.dropna(subset=["Close"])
        ent = {"df": df, "t": time.time()}
        _BARS_CACHE[symbol] = ent
    df = ent["df"]
    if df is None or df.empty:
        return pd.DataFrame()
    if date is not None:
        df = df[df.index <= pd.Timestamp(date)]
        # Today's bar is partial until the close: a backtest dated today must
        # not see an intraday price as if it were the closing price.
        try:
            from zoneinfo import ZoneInfo
            now_ny = datetime.datetime.now(ZoneInfo("America/New_York"))
            if (len(df) and df.index[-1].date() == now_ny.date()
                    and (now_ny.hour, now_ny.minute) < (16, 5)):
                df = df.iloc[:-1]
        except Exception:
            pass
    return df if len(df) >= min_rows else pd.DataFrame()


def _wilder_rsi(close, period: int = 14):
    """RSI with Wilder smoothing (same definition Alpha Vantage uses)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(avg_loss != 0, 100.0)
    return rsi


def _rsi_band(value: float) -> str:
    """Explicit interpretation so the model cannot misread the number."""
    if value >= 70:
        return "OVERBOUGHT (>=70)"
    if value <= 30:
        return "OVERSOLD (<=30)"
    if value >= 60:
        return "NEUTRAL, upper half (60-70: approaching overbought, not overbought)"
    if value <= 40:
        return "NEUTRAL, lower half (30-40: approaching oversold, not oversold)"
    return "NEUTRAL (40-60: neither overbought nor oversold)"


def _alpha_vantage(params: dict):
    """Call Alpha Vantage within the free-tier budget. Returns (data, error_text)."""
    today = datetime.date.today().isoformat()
    if _AV_STATE["day"] != today:
        _AV_STATE.update({"day": today, "calls": 0})
    # Results are cached on Drive (quotes 15 min, RSI 60 min) so loops and
    # restarts do not spend the 25-calls/day free quota on repeated requests.
    ttl = 900 if params.get("function") == "GLOBAL_QUOTE" else 3600
    ckey = json.dumps(params, sort_keys=True)
    cpath = os.path.join(CACHE_DIR, "alpha_vantage_cache.json")
    try:
        with open(cpath) as f:
            av_cache = json.load(f)
    except Exception:
        av_cache = {}
    hit = av_cache.get(ckey)
    if hit and time.time() - hit["t"] < ttl:
        return hit["data"], None
    budget = int(globals().get("AV_DAILY_BUDGET", 20))
    if _AV_STATE["calls"] >= budget:
        return None, f"daily budget of {budget} calls used"
    key = globals().get("ALPHA_VANTAGE_API_KEY") or ""
    if not key or key == "YOUR API KEYS HERE":
        return None, "no Alpha Vantage key configured"
    wait = 1.2 - (time.time() - _AV_STATE["last"])      # free tier: ~1 request/second
    if wait > 0:
        time.sleep(wait)
    for attempt in (1, 2):
        try:
            _AV_STATE["calls"] += 1
            _AV_STATE["last"] = time.time()
            resp = requests.get(ALPHA_VANTAGE_BASE_URL, params={**params, "apikey": key}, timeout=15)
            if resp.status_code != 200:
                return None, f"HTTP {resp.status_code}"
            data = resp.json()
        except Exception as e:
            return None, _redact(f"{type(e).__name__}: {e}")
        msg = str(data.get("Note") or data.get("Information") or "")
        if msg and ("per second" in msg or "sparingly" in msg) and attempt == 1:
            time.sleep(1.5)                       # burst limit: wait and retry once
            continue
        break
    for k in ("Note", "Information", "Error Message"):
        if k in data:
            if k != "Error Message" and "per day" in str(data[k]):
                _AV_STATE["calls"] = budget       # daily quota used up: stop calling today
            return None, _redact(data[k])[:160]
    try:
        av_cache = {k: v for k, v in av_cache.items() if time.time() - v["t"] < 86400}
        av_cache[ckey] = {"t": time.time(), "data": data}
        with open(cpath, "w") as f:
            json.dump(av_cache, f)
    except Exception:
        pass
    return data, None


# [omitted] the course-provided get_price_history(symbol, period) (no date argument).
#           The student code below keeps it as `_get_price_history_provided` for live calls.

# [Student — safety exception, no look-ahead] The provided get_price_history above
# is kept unchanged and still answers live calls (date=None). In a backtest it
# would return TODAY's bars for a historical decision date, so this wrapper adds
# an optional `date`: only bars up to and including that day are returned, in
# the same output format. Name, required arguments and defaults are unchanged.
_get_price_history_provided = get_price_history


def get_price_history(symbol: str, period: str = "5d", date: str = None) -> str:
    symbol = str(symbol).strip().upper()
    if date is None:
        return _get_price_history_provided(symbol, period)
    try:
        n_rows = {"1d": 1, "5d": 5, "1mo": 21, "3mo": 63, "6mo": 126, "1y": 252}.get(str(period), 5)
        hist = _daily_bars(symbol, date=date).tail(n_rows)
        if hist.empty:
            return f"No price history available for {symbol}."
        lines = [f"Price history for {symbol} ({period}):"]
        for day, row in hist.iterrows():
            lines.append(f"  {day.strftime('%Y-%m-%d')}: O={row['Open']:.2f} H={row['High']:.2f} "
                         f"L={row['Low']:.2f} C={row['Close']:.2f} V={int(row['Volume'])}")
        return "\n".join(lines)
    except Exception as e:
        return f"Price history fetch failed for {symbol}: {_redact(e)}"



def get_rsi(symbol: str, interval: str = "daily", time_period: int = 14, date: str = None) -> str:
    """RSI(14): Alpha Vantage when live, Wilder RSI from daily closes <= `date` otherwise. (docstring rewritten)"""

    try:
        symbol = str(symbol).strip().upper()
        try:
            time_period = max(2, min(100, int(time_period)))
        except (TypeError, ValueError):
            time_period = 14
        note = ""
        if date is None and interval == "daily":
            data, err = _alpha_vantage({"function": "RSI", "symbol": symbol,
                                        "interval": "daily", "time_period": time_period,
                                        "series_type": "close"})
            ta = (data or {}).get("Technical Analysis: RSI") or {}
            if ta:
                latest = max(ta.keys())
                value = float(ta[latest]["RSI"])
                return (f"RSI({time_period}) for {symbol}: {value:.1f} -> {_rsi_band(value)} "
                        f"[{latest}] (source: Alpha Vantage)")
            note = f" (Alpha Vantage unavailable: {err or 'empty response'}; computed locally)"
        # Backtest date, or Alpha Vantage unavailable: Wilder RSI from daily closes
        bars = _daily_bars(symbol, date=date, min_rows=time_period + 1)
        if bars.empty:
            return f"RSI unavailable for {symbol}: not enough price data" + (f" up to {date}" if date else "")
        rsi = _wilder_rsi(bars["Close"], time_period).dropna()
        value = float(rsi.iloc[-1])
        latest = rsi.index[-1].strftime("%Y-%m-%d")
        return (f"RSI({time_period}) for {symbol}: {value:.1f} -> {_rsi_band(value)} "
                f"[{latest}] (source: daily closes){note}")
    except Exception as e:
        return f"RSI fetch failed for {symbol}: {_redact(e)}"



def get_macd(symbol: str, interval: str = "daily", date: str = None) -> str:
    """MACD(12,26,9) from daily closes <= `date` (Alpha Vantage MACD is premium-only). (docstring rewritten)"""

    try:
        symbol = str(symbol).strip().upper()
        bars = _daily_bars(symbol, date=date, min_rows=35)
        if bars.empty:
            return f"MACD unavailable for {symbol}: fewer than 35 daily closes" + (f" up to {date}" if date else "")
        close = bars["Close"]
        macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        signal = macd.ewm(span=9, adjust=False).mean()
        hist = macd - signal
        m, sg, h = float(macd.iloc[-1]), float(signal.iloc[-1]), float(hist.iloc[-1])
        h_prev = float(hist.iloc[-2])
        trend = "bullish (MACD above signal)" if m > sg else "bearish (MACD below signal)"
        momentum = "histogram rising" if h > h_prev else "histogram falling"
        cross = ""
        if (hist.iloc[-1] > 0) != (hist.iloc[-2] > 0):
            cross = "; fresh bullish crossover" if h > 0 else "; fresh bearish crossover"
        latest = close.index[-1].strftime("%Y-%m-%d")
        return (f"MACD for {symbol} [{latest}]: MACD={m:.4f}, Signal={sg:.4f}, "
                f"Hist={h:.4f} ({trend}, {momentum}{cross})")
    except Exception as e:
        return f"MACD fetch failed for {symbol}: {_redact(e)}"



def get_global_quote(symbol: str, date: str = None) -> str:
    """Quote: Alpha Vantage GLOBAL_QUOTE when live; last daily bar <= `date` otherwise. (docstring rewritten)"""

    try:
        symbol = str(symbol).strip().upper()
        note = ""
        if date is None:
            data, err = _alpha_vantage({"function": "GLOBAL_QUOTE", "symbol": symbol})
            q = (data or {}).get("Global Quote") or {}
            if q.get("05. price"):
                price = float(q["05. price"])
                change = float(q.get("09. change") or 0)
                pct = q.get("10. change percent") or "n/a"
                vol = int(float(q.get("06. volume") or 0))
                day = q.get("07. latest trading day", "")
                return (f"Quote {symbol}: ${price:,.2f} | change: {change:+.2f} ({pct}) | "
                        f"vol: {vol:,} [{day}] (source: Alpha Vantage)")
            note = f" (Alpha Vantage unavailable: {err or 'empty response'}; from daily bars)"
        bars = _daily_bars(symbol, date=date, min_rows=2)
        if bars.empty:
            return f"Quote unavailable for {symbol}" + (f" up to {date}" if date else "")
        last, prev = bars.iloc[-1], bars.iloc[-2]
        change = float(last["Close"] - prev["Close"])
        pct = change / float(prev["Close"]) * 100
        return (f"Quote {symbol}: ${float(last['Close']):,.2f} | change: {change:+.2f} ({pct:+.2f}%) | "
                f"vol: {int(last['Volume']):,} [{bars.index[-1].strftime('%Y-%m-%d')}]{note}")
    except Exception as e:
        return f"Quote fetch failed for {symbol}: {_redact(e)}"



def search_market_news(topic: str = "technology", date: str = None) -> str:
    """Optional C: market-wide Alpaca news, keyword-filtered; counts the most-mentioned tickers. (docstring rewritten)"""
    try:
        topic = str(topic or "").strip().lower()
        params = {"limit": 50, "sort": "desc"}
        if date is not None:
            params["start"] = f"{date}T00:00:00Z"
            params["end"] = _session_close_utc(date)
        resp = requests.get("https://data.alpaca.markets/v1beta1/news", params=params,
                            headers={"APCA-API-KEY-ID": ALPACA_API_KEY,
                                     "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY}, timeout=30)
        if resp.status_code != 200:
            return f"Market news unavailable (status {resp.status_code})"
        import html
        news = resp.json().get("news") or []
        if topic and topic not in ("all", "market", "markets", "any"):
            kept = [a for a in news if topic in (str(a.get("headline", "")) + " " +
                                                 str(a.get("summary", ""))).lower()]
            news = kept or news          # keyword too narrow -> keep all
        counts = {}
        for a in news:
            for sym in a.get("symbols") or []:
                counts[sym] = counts.get(sym, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        lines = [f"Top mentioned tickers for topic={topic or 'all'} ({len(news)} articles):"]
        for sym, n in ranked[:10]:
            tag = "" if sym in WHITELIST else " (not tradeable)"
            lines.append(f"  {sym}: {n} articles{tag}")
        lines.append("Headlines:")
        for a in news[:8]:
            lines.append(f"  - {html.unescape(str(a.get('headline', '')))[:120]} "
                         f"[{', '.join((a.get('symbols') or [])[:4])}]")
        return "\n".join(lines)
    except Exception as e:
        return f"Market news unavailable: {_redact(type(e).__name__)}"



def get_market_snapshot(symbols: list, date: str = None) -> str:
    """[Student addition] One-line-per-symbol technical summary from daily bars
    (no Alpha Vantage calls). Used to ground the agent's first message."""
    rows = []
    for sym in symbols:
        try:
            b = _daily_bars(sym, date=date, min_rows=35)
            if b.empty:
                rows.append(f"  {sym}: no data")
                continue
            c = b["Close"]
            r = float(_wilder_rsi(c, 14).iloc[-1])
            macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
            h = float((macd - macd.ewm(span=9, adjust=False).mean()).iloc[-1])
            rows.append(
                f"  {sym}: close ${float(c.iloc[-1]):,.2f} | 1d {float(c.iloc[-1] / c.iloc[-2] - 1) * 100:+.2f}% | "
                f"5d {float(c.iloc[-1] / c.iloc[-6] - 1) * 100:+.2f}% | RSI14 {r:.1f} = {_rsi_band(r).split(' (')[0]} | "
                f"MACD {'bullish' if h > 0 else 'bearish'} [{c.index[-1].strftime('%Y-%m-%d')}]")
        except Exception as e:
            rows.append(f"  {sym}: unavailable ({type(e).__name__})")
    return "\n".join(rows)


def get_extra_context(symbols: list, date: str = None, include_market_news: bool = True) -> str:
    """Concatenate history / RSI / MACD / quote for each symbol (+ optional market news). (docstring rewritten)"""

    results = []
    tools = [get_price_history, get_rsi, get_macd, get_global_quote]
    for symbol in symbols or []:
        results.append(f"=== Extra Context for {symbol} ===")
        for tool in tools:
            try:
                out = tool(symbol, date=date)
                if out:
                    results.append(str(out))
            except Exception as e:
                results.append(f"{tool.__name__} failed for {symbol}: {_redact(type(e).__name__)}")
        results.append("=" * 44)
    if include_market_news:
        try:
            mkt = search_market_news("all", date=date)
            if mkt:
                results.append(mkt[:800])
        except Exception:
            pass
    return "\n".join(results) if results else ""


# ---------------------------------------------------------------------------
# Cell 41 (student cell): Improvement 3 before/after demo, kept for reference.
# ---------------------------------------------------------------------------
def _improvement3_demo():
    _imp3_day = (datetime.date.today() - datetime.timedelta(days=30)).isoformat()
    _imp3_before = _get_price_history_provided("NVDA", "5d")
    _imp3_after = get_price_history("NVDA", "5d", date=_imp3_day)
    _imp3_dates = lambda txt: [ln.split(":")[0].strip() for ln in txt.splitlines()[1:] if ln.strip()[:2] == "20"]
    _b, _a = _imp3_dates(_imp3_before), _imp3_dates(_imp3_after)
    print(f"Backtest decision day: {_imp3_day}")
    print(f"BEFORE (provided tool, no date): bars {_b[0] if _b else '-'} .. {_b[-1] if _b else '-'} -> "
          f"{sum(d > _imp3_day for d in _b)} of {len(_b)} bars are AFTER the decision day (look-ahead)")
    print(f"AFTER  (date={_imp3_day})     : bars {_a[0] if _a else '-'} .. {_a[-1] if _a else '-'} -> "
          f"{sum(d > _imp3_day for d in _a)} of {len(_a)} bars after the decision day")
    print()
    print(f"Live (date=None)  : {get_macd('NVDA')}")
    print(f"As of {_imp3_day}: {get_macd('NVDA', date=_imp3_day)}")
    print(f"As of {_imp3_day}: {get_rsi('NVDA', date=_imp3_day)}")
    print(f"As of {_imp3_day}: {get_global_quote('NVDA', date=_imp3_day)}")
    print()
    print(search_market_news("earnings")[:900])
