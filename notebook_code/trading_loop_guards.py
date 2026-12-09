"""Task 5 live paper-trading loop and its deterministic safety layer.

Student-authored code extracted from the CS554 Assignment 2 notebook
(cells: 9 (student config block), 64).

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

The course step-by-step TODO comments inside the loop were replaced by short
step labels of my own. Course helpers used here: get_state, submit_order,
TradingClient (alpaca-py), TradingMemory/TradingDataCollector skeletons.
"""

import datetime, json, os, time   # (the notebook imported these in earlier cells)

# ---- Student configuration block from cell 9 (course parameters such as
# ---- MAX_QTY_PER_TRADE = 50 and LOOP_SECONDS were set in the course template) ----
# ── [Student] Safety & agent options (documented in the report) ──────────────
ENABLE_PAPER_ORDERS = True  # [v3.2] Task 5 MAY submit PAPER orders, but only when the owner's separate
                            # authorization below allows today's date (paper endpoint only).
                            # Without that authorization every run is a dry run.
ORDER_AUTH_SECRET = "PAPER_ORDER_AUTH"  # [v3.2] owner-controlled gate: name of a Colab Secret (not in the notebook).
                            # Value "STAGE2 2026-11-06" or "STAGE3 2026-11-09 2026-11-13" authorizes orders
                            # on those US/Eastern dates only (window of at most 7 days). Missing, unreadable,
                            # malformed or outside the window -> NO orders (dry run).
KILL_SWITCH_FILE = "KILL_SWITCH"  # [v3.2] a file with this name in CACHE_DIR on Drive stops the loop at once
                            # (checked at start and every loop, before any order).
MAX_ORDERS_PER_DAY = 20     # [v3.2] all orders on the account today (Alpaca history); unknown count -> no orders.
MAX_DAILY_LOSS_PCT = 5.0    # [v3.2] halt orders for the run if equity < last close equity x (1 - 5%).
MAX_CONSECUTIVE_ORDER_ERRORS = 3  # [v3.2] halt orders for the run after 3 submit errors in a row (no retries).
PROMPT_FORMAT = "chatml"    # "chatml" = Qwen chat template (improvement);
                            # "legacy" = the provided 1.12 system prompt + <|system|>/<|user|> tags.
GEN_SAMPLING = False        # False = greedy decoding (reproducible);
                            # True = do_sample, temperature 0.7, top_p 0.9.
LIVE_FOCUS_SYMBOLS = 5      # Task 5: tickers researched per loop (positions + news).
AV_DAILY_BUDGET = 20        # Alpha Vantage free tier = 25 calls/day; keep a margin.
MAX_ORDER_NOTIONAL = 1000   # Task 5 risk cap: skip any order with qty * price above this ($).
                            # [v3.2] lowered 2000 -> 1000 (owner limit: $1,000 per order).
MAX_GROSS_EXPOSURE = 5000   # [v3.2] skip a BUY if held market value + this order would exceed this ($).
                            # Buys are also limited to cash (no margin) and sells to shares held (no shorts).
MAX_ORDERS_PER_RUN = 20     # Task 5 risk cap: at most this many orders per run_trading_loop call.
LIVE_USE_ADAPTER = True     # [v3.2] Task 5 trades with the Task 4 fine-tuned LoRA adapter ("Use the fine-tuned
                            # model (lora_model) from Task 4"). Fail closed: if the run cell passes a model
                            # without a verified adapter, run_trading_loop refuses to trade (no base fallback).
                            # False = disable the adapter layers and trade with the base model.




def _paper_endpoint_ok(tc) -> bool:
    """[Student] Fail-closed: True only if the client's base URL is exactly the
    Alpaca PAPER endpoint (alpaca-py stores it as a BaseURL enum)."""
    try:
        if os.environ.get("ALPACA_PAPER", "true").lower() != "true":
            return False
        url = getattr(tc._base_url, "value", tc._base_url)
        return str(url).rstrip("/") == "https://paper-api.alpaca.markets"
    except Exception:
        return False


def _market_open(tc):
    """Returns (is_open, text). Unknown -> treated as closed for order safety."""
    try:
        clk = tc.get_clock()
        return bool(clk.is_open), f"open={clk.is_open} next_close={clk.next_close} next_open={clk.next_open}"
    except Exception as e:
        return False, f"clock unavailable ({type(e).__name__})"


def _open_order_symbols(tc) -> set:
    try:
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus
        return {o.symbol for o in tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))}
    except Exception:
        return set()


def _pick_symbols(state: dict, n: int) -> list:
    """Positions first, then the most-mentioned tradeable tickers in market news."""
    syms = [p["symbol"] for p in state.get("positions", []) if p.get("symbol") in WHITELIST]
    try:
        mkt = search_market_news("all")
        for line in mkt.splitlines():
            line = line.strip()
            if line.endswith("articles") and ":" in line:
                s = line.split(":")[0].strip()
                if s in WHITELIST:
                    syms.append(s)
    except Exception:
        pass
    syms += ["SPY", "AAPL", "MSFT", "NVDA", "AMZN"]
    return list(dict.fromkeys(syms))[:max(1, n)]


def _et_today():
    """[v3.2] Today's date in US/Eastern (the exchange calendar)."""
    from zoneinfo import ZoneInfo
    return datetime.datetime.now(ZoneInfo("America/New_York")).date()


def _read_order_auth_secret():
    """[v3.2] The owner's authorization value from Colab Secrets (None if absent/unreadable)."""
    try:
        from google.colab import userdata
        return userdata.get(globals().get("ORDER_AUTH_SECRET", "PAPER_ORDER_AUTH"))
    except Exception:
        return None


def _owner_order_authorization(today=None):
    """[v3.2] Owner-controlled execution gate, separate from ENABLE_PAPER_ORDERS.
    Returns (authorized, text). Fail-closed: anything other than a well-formed
    'STAGE2 <date>' / 'STAGE3 <start> <end>' covering today (ET) -> not authorized."""
    today = today or _et_today()
    raw = _read_order_auth_secret()
    if not raw:
        return False, (f"no owner authorization (Colab Secret {globals().get('ORDER_AUTH_SECRET', 'PAPER_ORDER_AUTH')} "
                       "missing or not shared with this notebook) -> orders NOT authorized")
    parts = str(raw).strip().split()
    try:
        stage = parts[0].upper()
        if stage not in ("STAGE2", "STAGE3") or len(parts) not in (2, 3):
            raise ValueError
        start = datetime.date.fromisoformat(parts[1])
        end = datetime.date.fromisoformat(parts[-1])
        if end < start or (end - start).days > 7:
            raise ValueError
    except Exception:
        return False, "owner authorization is malformed -> orders NOT authorized"
    if not (start <= today <= end):
        return False, (f"owner authorization {stage} {start}..{end} does not cover today {today} (ET) "
                       "-> orders NOT authorized")
    return True, f"owner authorization {stage} {start}..{end} covers today {today} (ET) -> orders AUTHORIZED"


def _kill_switch_on() -> bool:
    try:
        return os.path.exists(os.path.join(CACHE_DIR, globals().get("KILL_SWITCH_FILE", "KILL_SWITCH")))
    except Exception:
        return True                      # cannot check -> treat as on (fail closed)


def _orders_today(tc):
    """[v3.2] Number of orders on the account since 00:00 ET today (any status); None if unknown."""
    try:
        from zoneinfo import ZoneInfo
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus
        start = datetime.datetime.combine(_et_today(), datetime.time(0, 0), tzinfo=ZoneInfo("America/New_York"))
        return len(tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL, after=start, limit=500)))
    except Exception:
        return None


def _order_halt_reason(tc):
    """[v3.2] Checked every loop before Step 7 while orders are enabled.
    Returns (scope, reason): scope 'run' halts orders for the rest of the run,
    'loop' blocks this loop only, None = OK."""
    try:
        acct = tc.get_account()
        eq, last = float(acct.equity), float(acct.last_equity)
    except Exception:
        return "loop", "equity / last close equity unavailable"
    if last > 0 and eq < last * (1 - MAX_DAILY_LOSS_PCT / 100):
        return "run", (f"daily loss limit: equity ${eq:,.2f} < {100 - MAX_DAILY_LOSS_PCT:g}% "
                       f"of last close equity ${last:,.2f}")
    n_today = _orders_today(tc)
    if n_today is None:
        return "loop", "today's order count unavailable"
    if n_today >= MAX_ORDERS_PER_DAY:
        return "run", f"daily order cap reached ({n_today} >= MAX_ORDERS_PER_DAY {MAX_ORDERS_PER_DAY})"
    return None, ""


def _price_is_fresh(symbol) -> bool:
    """[v3.2] Orders only on a price bar dated today (ET); stale or unknown -> False."""
    try:
        bars = _daily_bars(symbol)
        return (not bars.empty) and bars.index[-1].date() == _et_today()
    except Exception:
        return False


def _order_status_name(o) -> str:
    """[v3.2.1] Alpaca order status as a plain lower-case name ('filled', 'partially_filled', ...)."""
    st = getattr(o, "status", None)
    return str(getattr(st, "value", st)).lower().split(".")[-1]


_TERMINAL_ORDER_STATUSES = {"filled", "canceled", "expired", "rejected", "replaced"}  # anything else (incl. unknown) counts its remainder


def _buy_exposure(tc, run_buy_ids=()):
    """[v3.2.1] Gross exposure used by MAX_GROSS_EXPOSURE, read from the broker before EVERY BUY.
    = market value of all positions
    + unfilled remainder (qty - filled_qty) of every non-terminal BUY order: the broker's open
      orders, plus BUY orders sent by this run that the open-order list does not show yet.
    Filled shares are counted only once (as positions); cancelled / rejected / expired orders
    add nothing; a partial fill counts its filled part as a position and its remainder as pending.
    Read order: orders first, positions last, so a fill in between is double-counted (safe side),
    never missed. Returns (exposure_usd, text); (None, reason) if any broker read fails or a
    price is unknown -> the caller refuses the BUY (fail closed)."""
    try:
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus
        orders = {str(o.id): o for o in tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500))}
    except Exception as e:
        return None, f"open orders unavailable ({type(e).__name__})"
    for oid in run_buy_ids:
        if oid not in orders:
            try:
                orders[oid] = tc.get_order_by_id(oid)
            except Exception as e:
                return None, f"status of order {oid} unavailable ({type(e).__name__})"
    pending = 0.0
    for oid, o in orders.items():
        if "buy" not in str(getattr(getattr(o, "side", ""), "value", getattr(o, "side", ""))).lower():
            continue
        if _order_status_name(o) in _TERMINAL_ORDER_STATUSES:
            continue
        try:
            rem = float(o.qty or 0) - float(o.filled_qty or 0)
        except Exception:
            return None, f"quantity of order {oid} unreadable"
        if rem <= 0:
            continue
        px = getattr(o, "limit_price", None)
        px = float(px) if px else _last_price(o.symbol)
        if px is None:
            return None, f"price unknown for pending order {oid} ({o.symbol})"
        pending += rem * float(px)
    try:
        held = 0.0
        for p in tc.get_all_positions():
            held += abs(float(p.market_value))
    except Exception as e:
        return None, f"positions unavailable ({type(e).__name__})"
    return held + pending, f"positions ${held:,.0f} + pending BUY orders ${pending:,.0f}"


def _verify_live_adapter(model):
    """[v3.2] LIVE_USE_ADAPTER=True: fail closed unless `model` carries the trained
    Task 4 LoRA adapter AND its weights equal CACHE_DIR/lora_adapter on Drive.
    Never falls back to the base model. Returns a one-line provenance summary."""
    import hashlib
    if not (hasattr(model, "peft_config") and hasattr(model, "disable_adapter_layers")):
        raise RuntimeError("LIVE_USE_ADAPTER=True but the model has NO LoRA adapter (the saved adapter is "
                           "missing on Drive or failed to load). Refusing to trade with the base model.")
    model.enable_adapter_layers()        # in case an earlier call left it disabled
    name = model.active_adapter if isinstance(getattr(model, "active_adapter", None), str) else "default"
    cfg = model.peft_config[name]
    from peft import get_peft_model_state_dict
    mem = {k: v.detach().float().cpu() for k, v in get_peft_model_state_dict(model, adapter_name=name).items()}
    b_norm = sum(float(v.abs().sum()) for k, v in mem.items() if "lora_B" in k)
    if not mem or b_norm == 0.0:
        raise RuntimeError("LIVE_USE_ADAPTER=True but the LoRA adapter is untrained (all lora_B weights are 0). "
                           "Refusing to trade.")
    ad_dir = os.path.join(CACHE_DIR, "lora_adapter")
    path = os.path.join(ad_dir, "adapter_model.safetensors")
    if not os.path.exists(path):
        raise RuntimeError(f"LIVE_USE_ADAPTER=True but {path} does not exist: the adapter in memory cannot be "
                           "matched to the submitted adapter. Refusing to trade.")
    from safetensors.torch import load_file
    disk = load_file(path)
    if set(disk) != set(mem):
        raise RuntimeError("LoRA adapter in memory and the adapter file on Drive have different tensors. Refusing to trade.")
    worst = max(float((disk[k].float() - mem[k]).abs().max()) / (float(disk[k].float().abs().max()) + 1e-8)
                for k in disk)
    if worst > 1e-2:
        raise RuntimeError(f"LoRA adapter in memory differs from the adapter file on Drive (max rel diff "
                           f"{worst:.3g}). Refusing to trade with an unverified adapter.")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    log_txt = "training_log.json missing"
    try:
        with open(os.path.join(ad_dir, "training_log.json")) as f:
            tl = json.load(f)
        saved = datetime.datetime.fromtimestamp(tl.get("saved_unix", 0), datetime.timezone.utc)
        log_txt = (f"training_log: {tl.get('examples')} examples, epoch losses "
                   f"{[round(x, 4) for x in tl.get('epoch_losses', [])]}, saved {saved:%Y-%m-%d %H:%M}Z")
    except Exception:
        pass
    return (f"r={cfg.r} alpha={cfg.lora_alpha} targets={sorted(cfg.target_modules)} | {len(mem)} LoRA tensors, "
            f"sum|B|={b_norm:.4g} | Drive adapter_model.safetensors sha256={h.hexdigest()} matches the weights "
            f"in memory (max rel diff {worst:.1e}) | {log_txt}")



def run_trading_loop(tc, tok, model, memory=None, collector=None,
                     n_iterations=5):
    """Run n_iterations of: state -> news -> tools -> reflections -> memory ->
    agent -> guards -> paper order (or dry run). (docstring rewritten)"""
    pending_reflections = []
    pending_outcomes = []  # track entries for collector outcome updates
    run_buy_ids = []


    if globals().get("LIVE_USE_ADAPTER", True):
        print("[ADAPTER] verified: " + _verify_live_adapter(model))
    if _kill_switch_on():
        print(f"[KILL] {KILL_SWITCH_FILE} file found in {CACHE_DIR} -> loop NOT started (delete the file to run)")
        return
    orders_enabled = bool(globals().get("ENABLE_PAPER_ORDERS", False))
    if orders_enabled and not _paper_endpoint_ok(tc):
        print("[SAFETY] Client is not verified as Alpaca PAPER -> order submission disabled.")
        orders_enabled = False
    if orders_enabled:
        orders_enabled, gate_txt = _owner_order_authorization()
        print(f"[GATE] {gate_txt}")
    print(f"[SETUP] Paper endpoint verified: {_paper_endpoint_ok(tc)} | "
          f"order submission: {'ENABLED (paper)' if orders_enabled else 'DISABLED (dry run)'}")
    if orders_enabled:
        print(f"[SETUP] Limits: qty <= {MAX_QTY_PER_TRADE}/order | notional <= ${MAX_ORDER_NOTIONAL:,.0f}/order | "
              f"gross exposure <= ${MAX_GROSS_EXPOSURE:,.0f} | <= {MAX_ORDERS_PER_RUN} orders/run | <= {MAX_ORDERS_PER_DAY} orders/day | "
              f"halt at -{MAX_DAILY_LOSS_PCT:g}% vs last close | halt after {MAX_CONSECUTIVE_ORDER_ERRORS} "
              f"submit errors in a row | kill switch: {KILL_SWITCH_FILE} in {CACHE_DIR}")

    sfx = "" if orders_enabled else "_DRYRUN"
    if not orders_enabled and memory is not None:
        dry = TradingMemory(os.path.join(CACHE_DIR, "trading_memory_DRYRUN.json"))
        real_n = len(memory.memories)
        dry.memories = list(memory.memories) + [m for m in dry.memories if m not in memory.memories]
        memory = dry                     # local name only: the run cell's real memory object is untouched
        print(f"[SETUP] DRY RUN: retrieval sees the {real_n} real reflections + {len(dry.memories) - real_n} "
              "hypothetical ones; new reflections are written ONLY to trading_memory_DRYRUN.json "
              "(the real trading_memory.json is never written by a dry run)")
    if collector is not None and os.path.basename(collector.save_path) == "sft_data.jsonl":
        # keep the 4a backtest training file clean (professor's __init__ unchanged)
        collector.save_path = os.path.join(CACHE_DIR, f"sft_data_live{sfx}.jsonl")
        collector.entries = []
        if os.path.exists(collector.save_path):
            with open(collector.save_path, encoding="utf-8") as f:
                collector.entries = [json.loads(x) for x in f if x.strip()]
        print(f"[SETUP] Live episodes are logged to {collector.save_path}")
    pending_path = os.path.join(CACHE_DIR, f"pending_reflections{sfx}.json")
    try:
        with open(pending_path) as f:
            saved = json.load(f)
        n_sim = sum(1 for t in saved if t.get("simulated"))
        saved = [t for t in saved if not t.get("simulated") or not orders_enabled]
        if n_sim and orders_enabled:
            print(f"[SETUP] Dropped {n_sim} hypothetical dry-run trades from the pending reflections")
        for t in saved:
            t["loop"] = 1 - REFLECTION_DELAY_LOOPS // 2   # restart: reflect about halfway through
        pending_reflections = saved
        print(f"[SETUP] Restored {len(saved)} pending reflections from the last run")
    except Exception:
        pass
    adapter_disabled = False
    if hasattr(model, "disable_adapter_layers"):
        if not globals().get("LIVE_USE_ADAPTER", True):
            model.disable_adapter_layers()
            adapter_disabled = True
            print("[SETUP] LIVE_USE_ADAPTER=False -> LoRA adapter layers DISABLED; trading with the BASE model")
        else:
            print("[SETUP] LIVE_USE_ADAPTER=True -> trading with the fine-tuned LoRA adapter (verified above)")
    else:
        print("[SETUP] Model has no LoRA adapter -> trading with the BASE model (LIVE_USE_ADAPTER=False)")
    n_proposed, guard_counts = 0, {}   # model BUY/SELL proposals and guard overrides by reason
    recent_orders = []          # (loop, symbol, side) for duplicate-order prevention
    n_orders = n_dry = n_rejected = 0
    halted, n_err_row = "", 0
    symbols = ["SPY", "AAPL", "MSFT", "NVDA", "AMZN"][:LIVE_FOCUS_SYMBOLS]

    def _save_pending():
        try:
            with open(pending_path, "w") as f:
                json.dump(pending_reflections, f, default=str)
        except Exception:
            pass

    for loop_count in range(1, n_iterations + 1):
        print(f"\n{'='*60}")
        print(f"LOOP #{loop_count} / {n_iterations} | Pending reflections: {len(pending_reflections)}")
        print('='*60)
        if _kill_switch_on():
            print(f"[KILL] {KILL_SWITCH_FILE} file found in {CACHE_DIR} -> loop STOPPED before any order in this loop")
            break

        # ---- Step 1: account state, market clock, focus symbols ----
        try:
            state = get_state(tc)
        except Exception as e:
            print(f"[STEP 1 ERROR] account state unavailable: {type(e).__name__}: {e}")
            if loop_count < n_iterations:
                time.sleep(LOOP_SECONDS)
            continue
        is_open, clock_txt = _market_open(tc)
        print(f"[STEP 1] Equity ${state['equity']:,.2f} | Cash ${state['cash']:,.2f} | "
              f"Positions: " + (", ".join(f"{p['symbol']} x{p['qty']:g}" for p in state["positions"]) or "none"))
        print(f"         Market {clock_txt}")
        if loop_count == 1 or loop_count % 5 == 0:
            symbols = _pick_symbols(state, LIVE_FOCUS_SYMBOLS)
        print(f"         Focus symbols: {symbols}")


        # ---- Step 2: news (cached) ----
        try:
            news_context = get_news_for_symbols(symbols)
        except Exception as e:
            news_context = ""
            print(f"[STEP 2 ERROR] {type(e).__name__}: {e}")
        print(f"[STEP 2] News: {len(news_context)} chars | first line: {news_context.splitlines()[0][:100] if news_context else '-'}")


        # ---- Step 3: Task 2 tool context ----
        try:
            extra_context = get_extra_context(symbols, include_market_news=False)
        except Exception as e:
            extra_context = ""
            print(f"[STEP 3 ERROR] {type(e).__name__}: {e}")
        print("[STEP 3] Task 2 data:")
        for line in extra_context.splitlines():
            if line.startswith(("RSI", "MACD", "Quote")):
                print("         " + line[:150])


        # ---- Step 4: reflections that are due (filled orders only) ----
        ready = [t for t in pending_reflections if loop_count - t["loop"] >= REFLECTION_DELAY_LOOPS]
        for trade in ready:
            try:
                d = trade["decision"]
                if trade.get("order_id") and not trade.get("simulated"):
                    # [Student] reflect only on orders the broker reports as filled, so no
                    # hypothetical outcome of an unfilled order reaches the real memory
                    try:
                        o = tc.get_order_by_id(trade["order_id"])
                        st = str(o.status).lower()
                        if o.filled_avg_price:
                            trade["price"] = float(o.filled_avg_price)
                    except Exception as e:
                        st = f"unknown ({type(e).__name__})"
                    if "filled" not in st:          # filled / partially_filled only
                        print(f"[STEP 4] No reflection for {d['action'].upper()} {d['qty']} {d['symbol']}: "
                              f"order {trade['order_id']} status {st} (not verified as filled)")
                        pending_reflections.remove(trade)
                        continue
                now_px = None
                for p in state["positions"]:
                    if p["symbol"] == d["symbol"] and p["qty"]:
                        now_px = p["market_value"] / p["qty"]
                if now_px is None:
                    now_px = _last_price(d["symbol"])
                if now_px and trade.get("price"):
                    # decision-level outcome of this trade only
                    sign = 1 if d["action"] == "buy" else -1
                    curr = trade["equity"] + sign * d["qty"] * (now_px - trade["price"])
                else:
                    curr = state["equity"]
                reflection = reflect_on_trade(tok, model, trade["situation"], d,
                                              prev_equity=trade["equity"], curr_equity=curr)
                if memory is not None and reflection != "No reflection generated.":
                    memory.add_memory(trade["situation"], reflection)
                where = "trading_memory_DRYRUN.json (hypothetical trade)" if trade.get("simulated") else "trading_memory.json"
                print(f"[STEP 4] Reflection stored in {where}: {reflection}")
            except Exception as e:
                print(f"[STEP 4 ERROR] {type(e).__name__}: {e}")
            pending_reflections.remove(trade)
        if ready:
            _save_pending()
        else:
            print(f"[STEP 4] No reflection due ({len(pending_reflections)} pending)")


        # ---- Step 4.5: collector outcomes ----
        for entry in list(pending_outcomes):
            if loop_count - entry["loop"] >= REFLECTION_DELAY_LOOPS:
                try:
                    if collector:
                        collector.update_outcome(entry["idx"], state["equity"])
                except Exception as e:
                    print(f"[STEP 4.5 ERROR] {type(e).__name__}: {e}")
                pending_outcomes.remove(entry)


        # ---- Step 5: BM25 memory retrieval ----
        headlines = " ".join(l.split("] ", 1)[-1] for l in news_context.splitlines() if l.startswith("["))[:600]
        indicators = " ".join(l for l in extra_context.splitlines() if l.startswith(("RSI", "MACD")))[:600]
        held = " ".join(f"holding {p['symbol']}" for p in state["positions"])
        summary = f"{' '.join(symbols)} {held} {indicators} {headlines}"
        past_reflections = []
        if memory is not None:
            try:
                past_reflections = memory.get_memories(summary, MEMORY_TOP_K)
            except Exception as e:
                print(f"[STEP 5 ERROR] {type(e).__name__}: {e}")
        print(f"[STEP 5] Memory retrieval: {len(past_reflections)} of "
              f"{len(memory.memories) if memory is not None else 0} stored reflections")
        for i, r in enumerate(past_reflections, 1):
            print(f"         {i}. {r[:160]}")


        # ---- Step 6: agent decision + guard accounting ----
        try:
            decisions, sft_prompt, sft_completion, tool_calls_made = llm_agent_decide(
                tok, model, state, universe=WHITELIST,
                extra_context=(news_context[:1200] + "\n" + extra_context),
                past_reflections=past_reflections,
            )
        except Exception as e:
            print(f"[STEP 6 ERROR] {type(e).__name__}: {e}")
            decisions, sft_prompt, sft_completion, tool_calls_made = [], "", "[]", 0
        _tr = globals().get("LAST_AGENT_TRACE") or {}
        _raw = [x for x in (_tr.get("raw_decisions") or []) if isinstance(x, dict)
                and str(x.get("action", "")).lower() in ("buy", "sell")]
        n_proposed += len(_raw)
        print(f"[STEP 6] Model proposed ({tool_calls_made} tool calls): " +
              (", ".join(f"{str(x.get('action')).upper()} {x.get('qty')} {x.get('symbol')}" for x in _raw) or "no BUY/SELL"))
        for ev in _tr.get("guard_events") or []:
            guard_counts[ev["reason"]] = guard_counts.get(ev["reason"], 0) + 1
            print(f"[GUARD] model proposed {ev['proposed']} -> {ev['result']} ({ev['reason']})")
        print("[STEP 6] Decisions after guards:")
        for d in decisions:
            if d.get("action") in ("buy", "sell") or d.get("reason") != "validation_fallback":
                print(f"         {d['action'].upper():4s} {d.get('symbol')} qty={d.get('qty')} | {str(d.get('reason'))[:80]}")
        if decisions and all(d.get("reason") == "validation_fallback" for d in decisions):
            print("         (fallback: all HOLD)")
        for d in decisions:
            if d.get("action") in ("buy", "sell") and "_reason_is_evidence" in globals() \
                    and not _reason_is_evidence(d.get("reason")):
                guard_counts["reason_not_evidence"] = guard_counts.get("reason_not_evidence", 0) + 1
                print(f"[WARN] {d['action'].upper()} {d.get('qty')} {d.get('symbol')}: the model's reason is not "
                      "evidence (a copy of its tool calls), after one retry")


        # ---- Step 6.5: episode logging ----
        if collector is not None:
            try:
                idx = collector.log(sft_prompt, sft_completion, decisions,
                                    state["equity"], tool_calls_made)
                if idx is not None:
                    pending_outcomes.append({"idx": idx, "loop": loop_count})
            except Exception as e:
                print(f"[STEP 6.5 ERROR] {type(e).__name__}: {e}")


        # ---- Step 7: pre-flight guards and paper-order submission ----
        held_qty = {p["symbol"]: p["qty"] for p in state["positions"]}
        open_syms = _open_order_symbols(tc) if orders_enabled else set()
        loop_block = ""
        if orders_enabled and not halted and any(d.get("action") in ("buy", "sell") for d in decisions):
            scope, why = _order_halt_reason(tc)
            if scope == "run":
                halted = why
                print(f"[KILL] order submission HALTED for the rest of this run: {why}")
            elif scope == "loop":
                loop_block = why
        dry_gross_added = 0.0
        for d in decisions:
            act, sym, qty = d.get("action"), d.get("symbol"), d.get("qty")
            if act not in ("buy", "sell"):
                if d.get("reason") != "validation_fallback":
                    print(f"[STEP 7] HOLD {sym}: {str(d.get('reason'))[:80]}")
                continue
            # pre-flight checks (independent of the validator)
            problem = None
            if sym not in WHITELIST:
                problem = "not in WHITELIST"
            elif not isinstance(qty, int) or not (1 <= qty <= MAX_QTY_PER_TRADE):
                problem = f"invalid qty {qty}"
            elif act == "sell" and held_qty.get(sym, 0) < qty:
                problem = f"sell {qty} > held {held_qty.get(sym, 0)}"
            elif any(o[1] == sym and o[2] == act and loop_count - o[0] < 3 for o in recent_orders):
                problem = "duplicate of an order sent in the last 3 loops"
            elif sym in open_syms:
                problem = "an order for this symbol is still open"
            elif orders_enabled and not is_open:
                problem = "market closed"
            elif n_orders >= MAX_ORDERS_PER_RUN:
                problem = f"order cap reached ({MAX_ORDERS_PER_RUN} per run)"
            elif orders_enabled and halted:
                problem = f"orders halted: {halted}"
            elif orders_enabled and loop_block:
                problem = f"orders blocked this loop: {loop_block}"
            if problem:
                key = next((k for pre, k in (("not in", "not_whitelisted"), ("invalid qty", "invalid_qty"),
                                             ("sell", "sell_exceeds_held"), ("duplicate", "duplicate_order"),
                                             ("an order", "open_order"), ("market closed", "market_closed"),
                                             ("order cap", "order_cap"), ("orders halted", "orders_halted"),
                                             ("orders blocked", "orders_blocked")) if problem.startswith(pre)), problem)
                guard_counts[key] = guard_counts.get(key, 0) + 1
                print(f"[GUARD] decision {act.upper()} {qty} {sym} -> NOT SENT ({problem})")
                continue
            price = _last_price(sym)
            if price is None and orders_enabled:
                guard_counts["price_unknown"] = guard_counts.get("price_unknown", 0) + 1
                print(f"[GUARD] decision {act.upper()} {qty} {sym} -> NOT SENT (price unknown, notional cap cannot be checked)")
                continue
            if orders_enabled and not _price_is_fresh(sym):
                guard_counts["stale_price"] = guard_counts.get("stale_price", 0) + 1
                print(f"[GUARD] decision {act.upper()} {qty} {sym} -> NOT SENT (no price bar dated today: stale data)")
                continue
            if price is not None and qty * price > MAX_ORDER_NOTIONAL:
                guard_counts["notional_cap"] = guard_counts.get("notional_cap", 0) + 1
                print(f"[GUARD] decision {act.upper()} {qty} {sym} -> NOT SENT (notional ${qty * price:,.0f} > "
                      f"MAX_ORDER_NOTIONAL ${MAX_ORDER_NOTIONAL:,.0f})")
                continue
            if act == "buy" and price is not None:
                if orders_enabled:
                    gross, gross_txt = _buy_exposure(tc, run_buy_ids)
                else:
                    gross = sum(abs(float(p.get("market_value") or 0)) for p in state["positions"]) + dry_gross_added
                    gross_txt = "positions at loop start + simulated BUYs this loop"
                if gross is None:
                    guard_counts["exposure_unknown"] = guard_counts.get("exposure_unknown", 0) + 1
                    print(f"[GUARD] decision {act.upper()} {qty} {sym} -> NOT SENT (exposure cannot be verified: {gross_txt})")
                    continue
                if gross + qty * price > MAX_GROSS_EXPOSURE:
                    guard_counts["exposure_cap"] = guard_counts.get("exposure_cap", 0) + 1
                    print(f"[GUARD] decision {act.upper()} {qty} {sym} -> NOT SENT (gross exposure ${gross:,.0f} "
                          f"[{gross_txt}] + ${qty * price:,.0f} > MAX_GROSS_EXPOSURE ${MAX_GROSS_EXPOSURE:,.0f})")
                    continue
            queued = {"loop": loop_count, "situation": summary[:800], "decision": d,
                      "equity": state["equity"], "price": price}
            if not orders_enabled:
                n_dry += 1
                if act == "buy" and price is not None:
                    dry_gross_added += qty * price
                print(f"[STEP 7] DRY RUN: would {act.upper()} {qty} {sym} (market order)")
                queued["simulated"] = True
                pending_reflections.append(queued)
                continue
            try:
                result = submit_order(tc, d)
                if act == "buy":
                    run_buy_ids.append(str(result["id"]))
                recent_orders.append((loop_count, sym, act))
                n_orders += 1
                n_err_row = 0
                time.sleep(2)
                try:
                    o = tc.get_order_by_id(result["id"])
                    result["status"] = str(o.status)
                    if o.filled_avg_price:
                        queued["price"] = float(o.filled_avg_price)
                except Exception:
                    pass
                queued["order_id"] = result["id"]
                print(f"[STEP 7] ORDER {act.upper()} {qty} {sym} -> id {result['id']} status {result['status']}")
                if any(b in result["status"].lower() for b in ("rejected", "canceled", "expired")):
                    n_rejected += 1
                elif memory is not None:
                    pending_reflections.append(queued)
            except Exception as e:
                n_rejected += 1
                print(f"[STEP 7] ORDER ERROR {act.upper()} {qty} {sym}: {type(e).__name__}: {e}")
                n_err_row += 1               # no retry of a failed order
                if n_err_row >= MAX_CONSECUTIVE_ORDER_ERRORS and not halted:
                    halted = f"{n_err_row} order submit errors in a row"
                    print(f"[KILL] order submission HALTED for the rest of this run: {halted}")
        _save_pending()
        print(f"[LOOP {loop_count}] done | orders sent {n_orders} | dry-run {n_dry} | "
              f"rejected/errors {n_rejected} | pending reflections {len(pending_reflections)}")
        if loop_count < n_iterations:
            time.sleep(LOOP_SECONDS)

    if adapter_disabled:
        model.enable_adapter_layers()           # leave the model as the run cell loaded it
        print("[SETUP] LoRA adapter layers restored (model left as the run cell loaded it)")
    print("\n" + "=" * 60)
    print(f"LOOP FINISHED | iterations {n_iterations} | orders sent {n_orders} | "
          f"dry-run {n_dry} | rejected/errors {n_rejected}")
    print(f"Model BUY/SELL proposals: {n_proposed} | guard overrides: {sum(guard_counts.values())} "
          f"{guard_counts or ''} | trades {'sent' if orders_enabled else 'dry-run'}: "
          f"{n_orders if orders_enabled else n_dry}")
    print("Note: guards block invalid or unsafe orders; they do not make the model's decisions correct.")
    try:
        final = get_state(tc)
        print(f"Final equity ${final['equity']:,.2f} | cash ${final['cash']:,.2f}")
    except Exception:
        pass
    print("=" * 60)
