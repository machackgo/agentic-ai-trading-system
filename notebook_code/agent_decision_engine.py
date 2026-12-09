"""Multi-turn tool-calling agent: parsing, validation, grounding checks, retries.

Student-authored code extracted from the CS554 Assignment 2 notebook
(cells: 27, 39).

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

The course-provided system prompt used by the "legacy" setting is not
reproduced; `professor_system` / `professor_conversation` stand for it.
"""

import inspect as _inspect

LAST_AGENT_TRACE = {}
FOCUS_CORE = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOG"]
MAX_TOOL_CALLS = 4
_JSON_DEC = json.JSONDecoder()


def _iter_json_values(text: str, opener: str):
    """Yield (start, value) for every JSON value starting with `opener` in text."""
    for i, ch in enumerate(text):
        if ch == opener:
            try:
                val, _ = _JSON_DEC.raw_decode(text[i:])
                yield i, val
            except ValueError:
                continue


def _parse_tool_call_robust(text: str):
    """Professor's _parse_tool_call first; then tolerate a missing closing tag,
    a ```json fence, or a bare {"name":..., "arguments":...} object that names a
    registered tool. A JSON *array* is never treated as a tool call."""
    tc = _parse_tool_call(text)
    if isinstance(tc, dict) and isinstance(tc.get("name"), str):
        if not isinstance(tc.get("arguments"), dict):
            tc["arguments"] = tc.get("parameters") if isinstance(tc.get("parameters"), dict) else {}
        return tc
    stripped = text.strip()
    if stripped.startswith("["):
        return None
    start = text.find("<tool_call>")
    search_in = text[start + len("<tool_call>"):] if start != -1 else text
    for _, val in _iter_json_values(search_in, "{"):
        if isinstance(val, dict) and isinstance(val.get("name"), str):
            name = val["name"]
            if start == -1 and name not in _tool_registry:
                continue
            args = val.get("arguments", val.get("parameters", {}))
            return {"name": name, "arguments": args if isinstance(args, dict) else {}}
        if start != -1:
            break
    return None


def _extract_decisions(text: str):
    """Return a list of decision dicts from the model text, or None."""
    for _, val in _iter_json_values(text, "["):
        if isinstance(val, list) and val and all(isinstance(x, dict) for x in val):
            if any("action" in x for x in val):
                return val
    arr = extract_json_array(text)
    if arr:
        try:
            val = json.loads(arr)
            if isinstance(val, list) and val and all(isinstance(x, dict) for x in val):
                return val
        except ValueError:
            pass
    objs = [v for _, v in _iter_json_values(text, "{") if isinstance(v, dict)]
    for v in reversed(objs):
        if isinstance(v.get("decisions"), list):
            return [x for x in v["decisions"] if isinstance(x, dict)] or None
        if "action" in v and ("symbol" in v or "ticker" in v):
            return [v]
    return None


def _normalize_tool_args(name: str, args: dict, date: str = None) -> dict:
    """Map common argument mistakes to the tool signature and pin the date.
    The model can never choose the date: backtests always use the agent's date."""
    args = dict(args) if isinstance(args, dict) else {}
    for k in ("date", "end_date", "as_of"):
        args.pop(k, None)
    if "ticker" in args and "symbol" not in args:
        args["symbol"] = args.pop("ticker")
    if "tickers" in args and "symbols" not in args:
        args["symbols"] = args.pop("tickers")
    if name == "get_news":
        syms = args.get("symbols", args.get("symbol", []))
        if isinstance(syms, str):
            syms = [s for s in syms.replace(" ", ",").split(",") if s]
        return {"symbols": [str(s).upper() for s in (syms or [])][:10]}
    func = _tool_registry.get(name, {}).get("func")
    if func is None:
        return args
    try:
        params = _inspect.signature(func).parameters
    except (TypeError, ValueError):
        return args
    if "symbol" in params and "symbol" not in args and isinstance(args.get("symbols"), list) and args["symbols"]:
        args["symbol"] = args["symbols"][0]
    if isinstance(args.get("symbol"), list):
        args["symbol"] = args["symbol"][0] if args["symbol"] else ""
    if isinstance(args.get("symbol"), str):
        args["symbol"] = args["symbol"].strip().upper()
    args = {k: v for k, v in args.items() if k in params}
    if "date" in params:
        args["date"] = date
    return args


def _as_int_qty(q):
    if isinstance(q, bool):
        return q
    if isinstance(q, float) and q.is_integer():
        return int(q)
    if isinstance(q, str) and q.strip().isdigit():
        return int(q.strip())
    return q


def _last_price(symbol: str, date: str = None):
    try:
        bars = _daily_bars(symbol, date=date)
        if not bars.empty:
            return float(bars["Close"].iloc[-1])
    except Exception:
        pass
    return None


def _validate_decisions_portfolio(items: list, state: dict, universe: list,
                                  date: str = None) -> list:
    """Professor's _validate_decisions() + portfolio feasibility:
    - actions/symbols normalised, integer-like qty accepted ("5", 5.0)
    - SELL of a symbol not held -> HOLD; SELL qty > held -> clipped to held
    - BUY clipped to available cash (when a price is known)
    - one decision per symbol (the first one wins)"""
    if not isinstance(items, list):
        items = []
    pre = []
    for it in items:
        if not isinstance(it, dict):
            continue
        it = dict(it)
        it["action"] = str(it.get("action", "hold")).strip().lower()
        sym = it.get("symbol") or it.get("ticker")
        it["symbol"] = str(sym).strip().upper() if sym else sym
        it["qty"] = _as_int_qty(it.get("qty"))
        it["reason"] = str(it.get("reason") or "")
        pre.append(it)
    out = _validate_decisions(pre)
    if out and all(d.get("reason") == "validation_fallback" for d in out):
        return out
    held = {p["symbol"]: float(p.get("qty") or 0) for p in state.get("positions", [])}
    cash = float(state.get("cash") or 0.0)
    seen, final = set(), []
    for d in out:
        sym = d.get("symbol")
        if not sym or sym in seen:
            continue
        seen.add(sym)
        d = dict(d)
        if d["action"] == "sell":
            h = int(held.get(sym, 0))
            if h <= 0:
                d.update(action="hold", qty=None, reason="no_position_to_sell")
            elif d["qty"] > h:
                d["qty"] = h
        elif d["action"] == "buy":
            px = _last_price(sym, date) if "_daily_bars" in globals() else None
            if px:
                affordable = int((cash * 0.98) // px)
                if affordable <= 0:
                    d.update(action="hold", qty=None, reason="insufficient_cash")
                else:
                    d["qty"] = min(d["qty"], affordable)
                    cash -= d["qty"] * px
        final.append(d)
    final = [d for d in final if d.get("symbol")]
    return final or [d for d in out if d.get("symbol")] or _validate_decisions([])


def _tool_schemas() -> list:
    """Registered (implemented) tools as JSON schemas for Qwen's native tool calling."""
    out = []
    for name, info in _tool_registry.items():
        if info["func"] is None:
            continue
        props = {}
        for k, desc in info["params"].items():
            d = str(desc)
            if d.startswith("list"):
                props[k] = {"type": "array", "items": {"type": "string"}, "description": d}
            elif d.startswith("int"):
                props[k] = {"type": "integer", "description": d}
            else:
                props[k] = {"type": "string", "description": d}
        out.append({"type": "function", "function": {
            "name": name, "description": info["description"],
            "parameters": {"type": "object", "properties": props, "required": list(props)[:1]}}})
    return out


def _render_prompt(messages: list, tok, fmt: str) -> str:
    """Render the conversation for generation (ends with the assistant cue).
    chatml: Qwen chat template with native tool schemas (tool results use the
    "tool" role); legacy: the <|system|>/<|user|> tags from the 1.12 stub."""
    if fmt == "chatml" and getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, tools=_tool_schemas() or None,
                                       tokenize=False, add_generation_prompt=True)
    tags = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>", "tool": "<|user|>"}
    out = "".join(f"{tags[m['role']]}\n{m['content']}\n" for m in messages)
    return out + "<|assistant|>\n"


def _generate(tok, model, prompt: str, max_new_tokens: int = 512, inputs=None) -> str:
    if inputs is None:
        inputs = tok(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    kw = dict(max_new_tokens=max_new_tokens, eos_token_id=tok.eos_token_id,
              pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    if globals().get("GEN_SAMPLING", False):
        kw.update(do_sample=True, temperature=0.7, top_p=0.9)
    else:
        kw.update(do_sample=False, repetition_penalty=1.05)
    with torch.no_grad():
        try:
            out = model.generate(**inputs, stop_strings=["</tool_call>"], tokenizer=tok, **kw)
        except (TypeError, ValueError):
            out = model.generate(**inputs, **kw)
    text = tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
    del out, inputs
    if str(getattr(model, "device", "")).startswith("mps"):
        torch.mps.empty_cache()
    for marker in ("<|user|>", "<|system|>", "<|im_start|>"):
        if marker in text:
            text = text.split(marker)[0].strip()
    if "</tool_call>" in text:
        text = text[: text.index("</tool_call>") + len("</tool_call>")]
    return text



def _reason_is_evidence(reason) -> bool:
    """[v3.2] A BUY/SELL reason must be prose (>= 8 chars), not a copy of the tool calls.
    Observed 2026-11-06 (base and LoRA): reason = "[{'name': 'get_rsi', 'arguments': ...}]"."""
    r = str(reason or "").strip()
    if len(r) < 8:
        return False
    low = r.lower().replace('"', "'")
    return not (("'name':" in low and "'arguments'" in low) or low.startswith("[{") or "<tool_call>" in low)


_GENERIC_REASONS = {"", "short reason", "reason", "evidence", "n/a", "none", "x",
                    "<the tool values and news you relied on>", "evidence from your tool results",
                    "validation_fallback", "invalid_qty", "no_position_to_sell", "insufficient_cash",
                    "contradictory_evidence"}


def _neutralize_hedges(low: str) -> str:
    """Remove negated / hedged indicator phrases before keyword matching, e.g. the
    tool's own band text "approaching overbought, not overbought", "neither
    overbought nor oversold", "upper/lower half", and the MACD histogram slope when
    the MACD state (bullish/bearish) is stated (the state wins, the slope is not a
    direction claim)."""
    import re as _re_n
    t = low
    for _ in range(3):
        t = _re_n.sub(r"\b(neither|nor|not|approaching|near|no longer)\s+(?:\w+\s+){0,2}?(overbought|oversold)\b", " ", t)
    t = _re_n.sub(r"\b(lower|upper) half\b", " ", t)
    if _re_n.search(r"\b(bullish|bearish)\b", t):
        t = _re_n.sub(r"\bhistogram (rising|falling)\b", " ", t)
    return t


def _grounding_check(decisions: list, date: str = None) -> dict:
    """[Student] Compare indicator claims in each decision's `reason` with the
    real values as of `date` (same data the tools use).
    Flags: 'overbought' with RSI < 70, 'oversold' with RSI > 30, a quoted RSI
    number more than 3 points off, MACD bullish/bearish with the wrong sign.
    Returns {"claims": n, "errors": [...], "generic": n_generic_reasons, "n": n_decisions}."""
    import re as _re_g
    res = {"claims": 0, "errors": [], "generic": 0, "n": 0, "inconsistent": []}
    if "_daily_bars" not in globals():
        return res
    for d in decisions or []:
        if d.get("reason") in GUARD_REASONS:
            continue
        res["n"] += 1
        r = str(d.get("reason") or "").strip()
        if r.lower() in _GENERIC_REASONS or len(r) < 8:
            res["generic"] += 1
            continue
        sym, low = d.get("symbol"), r.lower()
        low_n = _neutralize_hedges(low)
        try:
            bars = _daily_bars(sym, date=date, min_rows=35)
        except Exception:
            bars = None
        if bars is None or bars.empty:
            continue
        c = bars["Close"]
        rsi = float(_wilder_rsi(c, 14).iloc[-1])
        macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        hist = float((macd - macd.ewm(span=9, adjust=False).mean()).iloc[-1])
        def err(kind):
            res["errors"].append({"symbol": sym, "claim": kind, "rsi": round(rsi, 1),
                                  "macd_hist": round(hist, 4), "reason": r[:120]})
        if "overbought" in low_n:
            res["claims"] += 1
            if rsi < 70:
                err("overbought")
        if "oversold" in low_n:
            res["claims"] += 1
            if rsi > 30:
                err("oversold")
        for m in _re_g.finditer(r"rsi\s*(?:\(14\)|14)?\s*(?:of|is|=|:|at|~)?\s*(\d{1,3}(?:\.\d+)?)", low):
            v = float(m.group(1))
            if v == 14 and "rsi 14" in low:
                continue
            res["claims"] += 1
            if abs(v - rsi) > 3:
                err(f"rsi_value {v}")
        if _re_g.search(r"macd[^.;,]{0,20}bullish|bullish[^.;,]{0,10}macd", low):
            res["claims"] += 1
            if hist < 0:
                err("macd_bullish")
        if _re_g.search(r"macd[^.;,]{0,20}bearish|bearish[^.;,]{0,10}macd", low):
            res["claims"] += 1
            if hist > 0:
                err("macd_bearish")

        sig = float(macd.ewm(span=9, adjust=False).mean().iloc[-1])
        actual = {"macd": float(macd.iloc[-1]), "signal": sig, "hist": hist}
        for key, pat in (("macd", r"macd\s*[=:]\s*(-?\d+\.\d+)"), ("signal", r"signal\s*[=:]\s*(-?\d+\.\d+)"),
                         ("hist", r"hist(?:ogram)?\s*[=:]\s*(-?\d+\.\d+)")):
            for m in _re_g.finditer(pat, low):
                v, a = float(m.group(1)), actual[key]
                res["claims"] += 1
                if abs(v - a) > max(0.02, 0.02 * abs(a)):
                    err(f"{key}_value {v}")
        for m in _re_g.finditer(r"(?<![\w.])(-?\d+\.\d{3,})", r):
            v = float(m.group(1))
            for a in actual.values():
                if abs(a) > 1e-6 and abs(abs(v) - abs(a)) <= 0.0006 + 0.001 * abs(a) and (v > 0) != (a > 0):
                    res["claims"] += 1
                    err(f"sign_mismatch {v} vs {a:.4f}")
                    break
        bull = len(_re_g.findall(r"bullish|oversold|rising|uptrend|upgrade|beat|strong|positive|gain", low_n))
        bear = len(_re_g.findall(r"bearish|overbought|falling|downtrend|downgrade|miss|weak|negative|decline", low_n))
        if d.get("action") == "buy" and bear and not bull:
            res["inconsistent"].append({"symbol": sym, "action": "buy", "reason": r[:120]})
        if d.get("action") == "sell" and bull and not bear:
            res["inconsistent"].append({"symbol": sym, "action": "sell", "reason": r[:120]})
    return res


GUARD_REASONS = ("validation_fallback", "invalid_qty", "no_position_to_sell", "insufficient_cash",
                 "contradictory_evidence")


def _apply_evidence_guard(decisions: list, grounding: dict) -> list:
    """[Student] Contradictory-evidence guard (after the single grounding retry):
    a BUY/SELL whose reason still misquotes a tool value / sign, or cites only
    opposite-direction evidence, becomes HOLD (reason "contradictory_evidence")."""
    bad = {e["symbol"] for e in grounding.get("errors", [])}
    bad |= {(i["symbol"], i["action"]) for i in grounding.get("inconsistent", [])}
    out = []
    for d in decisions:
        d = dict(d)
        if d.get("action") in ("buy", "sell") and (d.get("symbol") in bad or (d.get("symbol"), d["action"]) in bad):
            d.update(action="hold", qty=None, reason="contradictory_evidence")
        out.append(d)
    return out


def _guard_events(raw_items: list, decisions: list) -> list:
    """Every place where a validator/guard changed the model's BUY/SELL proposal."""
    events, seen = [], set()
    final = {}
    for d in decisions:
        final.setdefault(d.get("symbol"), d)
    for it in raw_items or []:
        if not isinstance(it, dict):
            continue
        act = str(it.get("action", "")).strip().lower()
        if act not in ("buy", "sell"):
            continue
        sym = str(it.get("symbol") or it.get("ticker") or "").strip().upper()
        qty = _as_int_qty(it.get("qty"))
        prop = f"{act.upper()} {qty} {sym or '?'}"
        if sym in seen:
            events.append({"proposed": prop, "result": "DROPPED", "reason": "duplicate_symbol"})
            continue
        seen.add(sym)
        f = final.get(sym)
        if f is None:
            events.append({"proposed": prop, "result": "DROPPED",
                           "reason": "not_whitelisted" if sym not in WHITELIST else "dropped"})
        elif f["action"] == "hold":
            events.append({"proposed": prop, "result": "HOLD", "reason": f.get("reason") or "hold"})
        elif f["action"] != act:
            events.append({"proposed": prop, "result": f"{f['action'].upper()} {f['qty']} {sym}", "reason": "action_changed"})
        elif str(f["qty"]) != str(qty):
            why = "sell_clipped_to_held" if act == "sell" else ("max_qty" if isinstance(qty, int) and qty > MAX_QTY_PER_TRADE else "buy_clipped_to_cash")
            events.append({"proposed": prop, "result": f"{act.upper()} {f['qty']} {sym}", "reason": why})
    return events


def _canonical_completion(decisions: list) -> str:
    """Training target in exactly the format the system prompt asks for."""
    return json.dumps([{"action": d["action"], "symbol": d.get("symbol"),
                        "qty": d["qty"] if d["action"] != "hold" else 0,
                        "reason": (d.get("reason") or "")[:120]} for d in decisions])



def llm_agent_decide(tok, model, state: dict,
                     universe: list = None,
                     date: str = None,
                     max_turns: int = 6,
                     extra_context: str = None,
                     past_reflections: list = None):
    """Run the research loop (tool calls) and return
    (decisions, prompt_text, completion_json, n_tool_calls). (docstring rewritten)"""
    if universe is None:
        universe = WHITELIST
    universe = [s for s in universe if s in WHITELIST] or list(WHITELIST)
    fmt = globals().get("PROMPT_FORMAT", "chatml")
    global LAST_AGENT_TRACE

    # all-HOLD fallback (same shape as the course stub's fallback)
    fallback = [{"symbol": s, "action": "hold", "qty": None, "order_type": "market",
                 "limit_price": None, "reason": "validation_fallback"} for s in universe]

    # [omitted] course-provided system prompt and legacy "<|system|>/<|user|>" conversation
    #           (cell 27, the 1.12 template). They define `professor_system`, `professor_conversation`
    #           and `tool_calls_made = []`; only used when PROMPT_FORMAT == "legacy".
    professor_system, professor_conversation = ..., ...   # placeholder, see note above
    tool_calls_made = []
    tools_block = ""   # chatml: tools go to the chat template as JSON schemas
    improved_system = f"""You are a disciplined stock-trading agent managing a PAPER trading portfolio (no real money).
Goal: grow portfolio equity with risk-aware trades that are supported by evidence from your tools.

PROCESS
1. Your FIRST reply must be exactly one tool call. Call one tool per reply.
2. Use only facts that appear in the account state, the market snapshot or tool results.
   Never invent prices, indicator values or news.
3. When you have enough evidence (usually 1-3 tool calls) reply with ONLY the final JSON array.
{tools_block}
HOW TO READ INDICATORS
- RSI >= 70 is overbought; RSI <= 30 is oversold; anything between 30 and 70 is NEUTRAL
  (for example RSI 49 is neutral, NOT overbought).
- MACD above its signal line (positive histogram) = bullish momentum; below = bearish momentum.
- News has no sentiment score: judge the headlines and summaries yourself.

TRADING RULES
- Trade only symbols from the tradeable universe given in the user message.
- Your final answer must contain at least one BUY or SELL.
- SELL only symbols you currently hold, and never more shares than you hold.
  If you hold no shares, every trade must be a BUY.
- qty is a whole number from 1 to {MAX_QTY_PER_TRADE}; the total cost of all buys must stay below your cash.
- Size positions by conviction: small qty when the evidence is weak or mixed.
- You may add HOLD entries for symbols you analysed but do not want to trade (qty 0).

FINAL ANSWER FORMAT (a JSON array only, no markdown, no other text). One object per symbol:
[{{"action": "buy|sell|hold", "symbol": "TICKER", "qty": <whole number>, "reason": "<one plain-English sentence with the RSI, MACD, price and news facts behind this decision>"}}]
Every object MUST have a non-empty "reason": a sentence in your own words that quotes the actual numbers from YOUR tool results for that symbol. Never put tool names, tool calls or JSON in the reason."""

    # first user message = account state + grounded context
    positions = state.get("positions", []) or []
    held_syms = [p["symbol"] for p in positions if p.get("symbol") in universe]
    if len(universe) <= 8:
        focus = list(universe)
    else:
        focus = list(dict.fromkeys(held_syms[:4] + [s for s in FOCUS_CORE if s in universe]))[:8]
    if not focus:
        focus = list(universe[:5])
    compact_state = {k: state.get(k) for k in ("cash", "equity", "buying_power", "positions")}
    compact_state["max_qty_per_trade"] = MAX_QTY_PER_TRADE
    snapshot = "unavailable (Task 2 tools not loaded)"
    if "get_market_snapshot" in globals():
        try:
            snapshot = get_market_snapshot(focus, date=date)
        except Exception as e:
            snapshot = f"unavailable ({type(e).__name__})"
    if past_reflections:
        refl = "\n".join(f"  {i}. {r}" for i, r in enumerate(past_reflections, 1))
    else:
        refl = "  none yet"
    improved_user_msg = (
        f"Decision date: {date or 'today (live trading)'}\n"
        f"Account State:\n{json.dumps(compact_state, indent=2)}\n\n"
        f"Tradeable universe ({len(universe)} symbols): {', '.join(universe)}\n\n"
        f"Market snapshot (daily closes, as of the decision date):\n{snapshot}\n\n"
        + (f"Extra context from research tools:\n{str(extra_context)[:2500]}\n\n" if extra_context else "")
        + f"Past reflections from similar trades (memory):\n{refl}\n\n"
        "Start by calling a tool."
    )
    if fmt == "chatml":
        system = improved_system
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": improved_user_msg}]
    else:

        legacy_user = "Account State:\n" + json.dumps(state, indent=2)
        if extra_context:
            legacy_user += f"\n\nExtra context from research tools:\n{str(extra_context)[:2500]}"
        if past_reflections:
            legacy_user += "\n\nPast reflections:\n" + "\n".join(f"- {r}" for r in past_reflections)
        messages = [{"role": "system", "content": professor_system},
                    {"role": "user", "content": legacy_user}]
    conversation = _render_prompt(messages, tok, fmt)
    if fmt != "chatml" and not extra_context and not past_reflections:
        assert conversation == professor_conversation
    trace = {"date": date, "format": fmt, "turns": 0, "tool_calls": [], "tool_errors": 0,
             "nudges": 0, "parse_failures": 0, "fallback": False, "final_raw": "", "decided_without_tool": False,
             "raw_decisions": None}
    LAST_AGENT_TRACE = trace
    cache_results = {}

    # ---------- LOOP ----------
    for turn in range(max_turns):
        last_turn = turn == max_turns - 1
        if last_turn and messages[-1]["role"] in ("user", "tool"):
            messages[-1]["content"] += ("\n\nThis is your last turn. Output ONLY the final "
                                        "JSON decision array now.")
        conversation = _render_prompt(messages, tok, fmt)

        inputs = tok(conversation, return_tensors="pt")

        try:
            response = _generate(tok, model, conversation, inputs=inputs)
        except Exception as e:
            print(f"  [Agent] generation error: {type(e).__name__}: {e}")
            break
        trace["turns"] = turn + 1

        # 4b. parse
        tc = _parse_tool_call_robust(response)

        # 4c. tool call
        if tc is not None and not last_turn:
            name = tc.get("name", "")
            args = _normalize_tool_args(name, tc.get("arguments", {}), date)
            if name == "get_news" and not args.get("symbols"):
                args["symbols"] = focus[:5]
            shown = {k: v for k, v in args.items() if k != "date"}
            print(f"  [Agent turn {turn+1}] → {name}({list(shown.values())})")
            key = json.dumps([name, shown], sort_keys=True, default=str)
            if key in cache_results:
                result = cache_results[key] + "\n(You already retrieved this. Use it or decide.)"
            else:
                result = dispatch_tool(name, args, date=date)
                cache_results[key] = result
            ok = not (result.startswith("Unknown tool") or result.startswith("[Tool")
                      or "fetch failed" in result)
            trace["tool_errors"] += 0 if ok else 1
            print("    " + "\n    ".join(str(result)[:200].splitlines()[:4]))
            tool_calls_made.append({"tool": name, "args": shown})
            trace["tool_calls"].append({"tool": name, "args": shown, "ok": ok})
            follow = "Call another tool if you need more data, or output the final JSON array."
            if len(tool_calls_made) >= MAX_TOOL_CALLS:
                follow = "You have enough data. Output ONLY the final JSON decision array now."
            messages.append({"role": "assistant",
                             "content": "<tool_call>\n" + json.dumps({"name": name, "arguments": shown}) + "\n</tool_call>"})
            messages.append({"role": "tool" if fmt == "chatml" else "user",
                             "content": f"[Result of {name}]:\n{str(result)[:3000]}\n\n{follow}"})
            continue


        if not tool_calls_made and not last_turn:
            trace["nudges"] += 1
            messages.append({"role": "assistant", "content": response[:1500]})
            messages.append({"role": "user", "content": (
                "Before deciding you must call a tool. Reply with exactly one tool call, e.g.\n"
                '<tool_call>{"name": "get_news", "arguments": {"symbols": ["' + '", "'.join(focus[:3]) + '"]}}</tool_call>')})
            continue

        # 4d. final decision
        print(f"  [Agent] Finalising — {turn+1} turn(s), {len(tool_calls_made)} tool call(s)")
        print("    " + response[:300].replace("\n", "\n    "))
        trace["final_raw"] = response[:2000]
        trace["decided_without_tool"] = not tool_calls_made
        items = _extract_decisions(response)
        missing = [x for x in (items or []) if str(x.get("action", "")).lower() in ("buy", "sell")
                   and not _reason_is_evidence(x.get("reason"))]
        if fmt == "chatml" and items and missing and not last_turn and not trace.get("reason_nudges"):

            trace["reason_nudges"] = 1
            trace["nudges"] += 1
            messages.append({"role": "assistant", "content": response[:1500]})
            messages.append({"role": "user", "content": (
                "Each BUY/SELL needs a reason that quotes the tool values you saw (RSI, MACD, price change, news). "
                "Output the final JSON array again with a reason for every decision.")})
            continue
        if items:
            decisions = _validate_decisions_portfolio(items, state, universe, date=date)

            rejected = [ev for ev in _guard_events(items, decisions)
                        if ev["reason"] in ("invalid_qty", "no_position_to_sell", "insufficient_cash")]
            if fmt == "chatml" and rejected and not last_turn and not trace.get("validation_retries"):
                trace["validation_retries"] = 1
                trace["nudges"] += 1
                held_txt = ", ".join(f"{p['symbol']} {p['qty']}" for p in positions) or "none"
                why = {"invalid_qty": f"qty must be a whole number from 1 to {MAX_QTY_PER_TRADE}",
                       "no_position_to_sell": "you do not hold this stock, so you cannot sell it",
                       "insufficient_cash": "not enough cash"}
                facts = "; ".join(f"{ev['proposed']}: {why[ev['reason']]}" for ev in rejected[:4])
                print(f"  [Agent] validation retry: {facts}")
                messages.append({"role": "assistant", "content": response[:1500]})
                messages.append({"role": "user", "content": (
                    f"These decisions cannot be executed: {facts}. Shares you hold: {held_txt}. "
                    "Output the final JSON array again; every BUY/SELL must be executable.")})
                continue
            g_chk = _grounding_check(decisions, date)
            if g_chk["errors"] and not last_turn and not trace.get("grounding_retries"):

                trace["grounding_retries"] = 1
                trace["nudges"] += 1
                facts = "; ".join(f"{e['symbol']}: RSI {e['rsi']}, MACD histogram {e['macd_hist']} "
                                  f"(your reason: '{e['reason'][:60]}' -> {e['claim']})" for e in g_chk["errors"][:3])
                messages.append({"role": "assistant", "content": response[:1500]})
                messages.append({"role": "user", "content": (
                    f"Some reasons contradict the tool results: {facts}. Re-read the tool results above and "
                    "output the final JSON array again with correct numbers and signs.")})
                continue
            trace["raw_decisions"] = items
            if not all(d.get("reason") == "validation_fallback" for d in decisions):
                trace["grounding"] = _grounding_check(decisions, date)
                decisions = _apply_evidence_guard(decisions, trace["grounding"])
                trace["guard_events"] = _guard_events(items, decisions)
                for ev in trace["guard_events"]:
                    print(f"  [GUARD] model proposed {ev['proposed']} -> {ev['result']} ({ev['reason']})")

                trace["messages"] = [dict(m) for m in messages]
                trace["tools"] = _tool_schemas() if fmt == "chatml" else None
                print("    Final decisions after guards:")
                for d in decisions:
                    q = d["qty"] if d["action"] != "hold" else "-"
                    print(f"    → {str(d['action']).upper():4s} {str(d.get('symbol')):<5} qty={q}  {str(d.get('reason') or '')[:60]}")
                LAST_AGENT_TRACE = trace
                return decisions, conversation, _canonical_completion(decisions), len(tool_calls_made)
        trace["parse_failures"] += 1
        if not last_turn:
            trace["nudges"] += 1
            messages.append({"role": "assistant", "content": response[:1500]})
            messages.append({"role": "user", "content": (
                "Now output ONLY the final JSON array, for example:\n"
                '[{"action": "buy", "symbol": "' + focus[0] + '", "qty": 5, "reason": "short reason"}]')})
            continue
        break



    print("  [Agent] No valid decision — fallback (all HOLD).")
    trace["fallback"] = True
    LAST_AGENT_TRACE = trace
    return fallback, conversation, json.dumps(fallback), len(tool_calls_made)




# ---------------------------------------------------------------------------
# Cell 39 (student cell): Improvement 2 before/after smoke test (n = 3 dates).
# ---------------------------------------------------------------------------
def _improvement2_demo():
    global PROMPT_FORMAT, GEN_SAMPLING
    import contextlib as _imp2_ctx, io as _imp2_io

    _imp2_dates = ["2026-10-27", "2026-10-28", "2026-10-29"]
    _imp2_universe = WHITELIST[:5]
    _imp2_saved = (PROMPT_FORMAT, GEN_SAMPLING)
    _imp2_rows = []
    _imp2_settings = (("legacy", True, "BEFORE (provided prompt + sampling)"),
                      ("chatml", False, "AFTER (chat template + retries + greedy)"))
    try:
        for _fmt, _sample, _label in _imp2_settings:
            PROMPT_FORMAT, GEN_SAMPLING = _fmt, _sample
            for _d in _imp2_dates:
                torch.manual_seed(0)
                _st = SimulatedPortfolio(100_000.0).get_state({}, timestamp=0)
                with _imp2_ctx.redirect_stdout(_imp2_io.StringIO()):          # keep the output short
                    _dec, _p, _c, _n = llm_agent_decide(tok, model, _st, universe=_imp2_universe, date=_d)
                _tr = LAST_AGENT_TRACE
                _trades = [f"{x['action']} {x['qty']} {x['symbol']}" for x in _dec if x["action"] in ("buy", "sell")]
                _imp2_rows.append((_label, _d, _n, _tr["nudges"], _tr["parse_failures"], _tr["fallback"],
                                   ", ".join(_trades) or "-"))
    finally:
        PROMPT_FORMAT, GEN_SAMPLING = _imp2_saved

    print(f"{'setting':42s} {'date':10s} tools nudges parse_fail fallback executable decision")
    for _r in _imp2_rows:
        print(f"{_r[0]:42s} {_r[1]:10s} {_r[2]:5d} {_r[3]:6d} {_r[4]:10d} {str(_r[5]):8s} {_r[6]}")
    _imp2_tot = {}
    for _fmt, _sample, _label in _imp2_settings:
        _sub = [r for r in _imp2_rows if r[0] == _label]
        _imp2_tot[_fmt] = dict(tool_days=sum(r[2] > 0 for r in _sub), nudges=sum(r[3] for r in _sub),
                               parse_failures=sum(r[4] for r in _sub), fallbacks=sum(r[5] for r in _sub),
                               executable_days=sum(r[6] != "-" for r in _sub))
        print(f"{_label}: " + " | ".join(f"{k} {v}" for k, v in _imp2_tot[_fmt].items()))
    # plain comparison of the numbers above (fewer is better for nudges / parse failures / fallbacks)
    _imp2_cmp = []
    for _k, _lower in (("tool_days", False), ("nudges", True), ("parse_failures", True),
                       ("fallbacks", True), ("executable_days", False)):
        _b, _a = _imp2_tot["legacy"][_k], _imp2_tot["chatml"][_k]
        _imp2_cmp.append(f"{_k}: " + ("same" if _a == _b else ("AFTER better" if (_a < _b) == _lower else "AFTER worse"))
                         + f" ({_b} -> {_a})")
