"""News retrieval with a dated cache (Alpaca News API).

Student-authored code extracted from the CS554 Assignment 2 notebook
(cells: 19).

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
"""

# [omitted] _get_news_cache_path(): course-provided helper (Drive cache path per date).

_SESSION_CLOSE_CACHE = {}


def _session_close_utc(date_str: str) -> str:
    """[Student] UTC timestamp of the regular-session close on `date_str`.

    16:00 America/New_York (20:00Z in EDT, 21:00Z in EST); early-close days
    (e.g. 13:00 ET) come from the Alpaca market calendar when keys are set.
    Used so backtest news never includes articles published after the close.
    """
    if date_str in _SESSION_CLOSE_CACHE:
        return _SESSION_CLOSE_CACHE[date_str]
    from zoneinfo import ZoneInfo
    d = datetime.date.fromisoformat(date_str)
    hh, mm = 16, 0
    try:
        key = globals().get("ALPACA_API_KEY", "")
        if key and key != "YOUR API KEYS HERE":
            r = requests.get("https://paper-api.alpaca.markets/v2/calendar",
                             params={"start": date_str, "end": date_str},
                             headers={"APCA-API-KEY-ID": ALPACA_API_KEY,
                                      "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY},
                             timeout=10)
            if r.status_code == 200 and r.json():
                day = r.json()[0]
                if day.get("date") == date_str and day.get("close"):
                    hh, mm = (int(x) for x in day["close"].split(":")[:2])
    except Exception:
        pass
    close_ny = datetime.datetime(d.year, d.month, d.day, hh, mm, tzinfo=ZoneInfo("America/New_York"))
    out = close_ny.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _SESSION_CLOSE_CACHE[date_str] = out
    return out



def get_news_for_symbols(symbols: list, limit: int = NEWS_LIMIT,
                         date: str = None) -> str:
    """Fetch Alpaca news for `symbols` in batches of 5, cache by date, return text.

    Historical calls (`date` given) only see articles published before that
    day's regular-session close. (docstring rewritten)
    """
    import html


    if isinstance(symbols, str):
        symbols = symbols.replace(" ", ",").split(",")
    symbols = [str(s).strip().upper() for s in (symbols or []) if str(s).strip()]
    symbols = list(dict.fromkeys(symbols))
    if not symbols:
        return "No news data available (no symbols requested)"


    date_str = date if date is not None else datetime.date.today().isoformat()
    cache_path = _get_news_cache_path(date_str)
    cache_key = ",".join(sorted(symbols)) + f"|{limit}"

    cache_data = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cache_data = json.load(f)
            if not isinstance(cache_data, dict):
                cache_data = {}
            entries = cache_data.get("entries", {})
            if isinstance(entries, dict) and isinstance(entries.get(cache_key), str):
                print(f"  [News] Cache hit ({date_str})")
                return entries[cache_key]
            if ("entries" not in cache_data and isinstance(cache_data.get("text"), str)
                    and sorted(cache_data.get("symbols") or []) == sorted(symbols)
                    and "No news data available" not in cache_data["text"]):
                print(f"  [News] Cache hit ({date_str})")
                return cache_data["text"]
        except Exception as e:
            print(f"  [News] Cache read failed ({type(e).__name__}); fetching from API")
            cache_data = {}

    params_time = {}
    if date is not None:
        params_time = {"start": f"{date_str}T00:00:00Z",
                       "end": _session_close_utc(date_str)}

    batches = [symbols[i:i+5] for i in range(0, len(symbols), 5)]
    all_news = []
    n_ok = 0
    for b_i, batch in enumerate(batches):
        if b_i > 0:
            time.sleep(2)
        try:
            resp = requests.get("https://data.alpaca.markets/v1beta1/news", params={
                "symbols": ",".join(batch),

                "limit": min(50, max(1, int(limit)) * len(batch)),
                "sort": "desc",
                **params_time,
            }, headers={
                "APCA-API-KEY-ID": ALPACA_API_KEY,
                "APCA-API-SECRET-KEY": ALPACA_SECRET_KEY,
            }, timeout=30)
            if resp.status_code != 200:
                print(f"  [News] API status {resp.status_code} for {','.join(batch)}")
                continue
            data = resp.json()
            news = data.get("news") or []
            n_ok += 1
        except Exception as e:
            print(f"  [News] Request failed for {','.join(batch)}: {type(e).__name__}")
            continue

        block = [f"=== News: {','.join(batch)} [{date_str}] ===",
                 f"({len(news)} articles)", ""]
        for j, art in enumerate(news, 1):
            headline = html.unescape(art.get("headline") or "").strip()
            summary = html.unescape(art.get("summary") or "").strip()
            tickers = ", ".join(art.get("symbols") or [])
            block.append(f"[{j}] {headline}")
            block.append(f"    {art.get('source', 'unknown')} | {art.get('created_at', '')}")
            block.append(f"    Tickers: {tickers}")
            block.append(f"    Summary: {summary[:200]}{'...' if len(summary) > 200 else ''}")
            block.append("-" * 50)
        all_news.append("\n".join(block))

    if n_ok == 0 or not all_news:
        return "No news data available"
    text = "\n".join(all_news)

    try:
        if not isinstance(cache_data.get("entries"), dict):
            cache_data["entries"] = {}
        cache_data["entries"][cache_key] = text
        cache_data.update({"text": text, "timestamp": time.time(),
                           "date": date_str, "symbols": symbols})
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False)
    except Exception as e:
        print(f"  [News] Cache write failed: {e}")

    return text
