"""Decision-level GOOD/BAD labelling (Improvement 1).

Student-authored code extracted from the CS554 Assignment 2 notebook
(cells: 29).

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

Excerpts from the course `TradingDataCollector` class: only the student
additions are reproduced, wrapped in two small functions for readability.
The course's own loop and baseline rule ("portfolio PnL >= threshold") are not
reproduced; they set e["label"] before the student code runs.
"""

def extra_log_fields(cleaned_real_trades):
    """Fields the student added to each logged episode in `log()`. (docstring rewritten)"""
    return {
        # [Student] decision date + executable trades for decision-level labels
        "date":         (globals().get("LAST_AGENT_TRACE") or {}).get("date"),
        "trades":       [{"action": d["action"], "symbol": d["symbol"], "qty": d["qty"]}
                         for d in cleaned_real_trades],
        # [Student] grounding check of the reasons (see 1.12 _grounding_check)
        "grounding_errors": len(((globals().get("LAST_AGENT_TRACE") or {}).get("grounding") or {}).get("errors", [])),
        "generic_reasons":  ((globals().get("LAST_AGENT_TRACE") or {}).get("grounding") or {}).get("generic", 0),
        # [Student, post-test revision] native message trace for SFT rendering/checks
        "messages":     (globals().get("LAST_AGENT_TRACE") or {}).get("messages"),
        "tools":        (globals().get("LAST_AGENT_TRACE") or {}).get("tools"),
    }


def apply_decision_level_label(e, n_trades, prices, dates, threshold=0.0, min_trades=1):
    """Relabel one episode after the course rule set e["label"]. (docstring rewritten)

    `prices` = {symbol: {date: close}}, `dates` = sorted trading dates; in the notebook
    both come from CACHE_DIR/historical_prices.json written by the backtester.
    """
    # [Student change — Improvement 1, direction 3 (training data)]
    # The professor's rule below is computed first and kept unchanged as
    # e["label_professor_rule"]; the decision-level rule then overrides it:
    #   The portfolio PnL mostly measures positions bought on earlier days,
    #   and pnl == 0 usually means nothing was executed (e.g. a SELL of shares
    #   not held). When the entry has a date and trades, the label is
    #   decision_pnl = sum(sign * qty * (close[next day] - close[day]))
    #   (sign = +1 for BUY, -1 for SELL); "good" only if decision_pnl >
    #   threshold (strictly); no next-day price (the last backtest day) ->
    #   "bad". GOOD entries whose reasons contradict the indicator values or
    #   are empty/generic are demoted to "bad" (label_rule "grounding_filter").
    #   Entries without a date (live loop) use the professor's rule with a
    #   strict ">" so pnl == 0 is never "good".
    # [Student] Improvement 1: keep the professor's label, then apply ours
    e["label_professor_rule"] = e["label"]
    if n_trades < min_trades:
        e["label"] = "bad"
        e["label_rule"] = "no_trade"
    elif e.get("date") and e.get("trades") and e["date"] in dates:
        i = dates.index(e["date"])
        nxt = dates[i + 1] if i + 1 < len(dates) else None
        dpnl, known = 0.0, 0
        for t in e["trades"]:
            p0 = prices.get(t["symbol"], {}).get(e["date"])
            p1 = prices.get(t["symbol"], {}).get(nxt) if nxt else None
            if p0 is None or p1 is None:
                continue
            sign = 1 if t["action"] == "buy" else -1
            dpnl += sign * t["qty"] * (p1 - p0)
            known += 1
        e["decision_pnl"] = round(dpnl, 2) if known else None
        if not known:
            e["label"], e["label_rule"] = "bad", "no_next_day_price"
        else:
            e["label"] = "good" if dpnl > threshold else "bad"
            e["label_rule"] = "decision_pnl"
        # a profitable trade justified by false or empty reasons is not a good example
        if e["label"] == "good" and (e.get("grounding_errors") or e.get("generic_reasons")):
            e["label"], e["label_rule"] = "bad", "grounding_filter"
    else:
        e["label"] = "good" if e["pnl"] > threshold else "bad"
        e["label_rule"] = "portfolio_pnl_strict"
    return e


def print_rule_comparison(newly):
    """Print GOOD/BAD counts under both rules and up to two disagreements. (docstring rewritten)"""
    pg = sum(e["label_professor_rule"] == "good" for e in newly)
    og = sum(e["label"] == "good" for e in newly)
    dis = [e for e in newly if e["label_professor_rule"] != e["label"]]
    rules = {}
    for e in newly:
        rules[e.get("label_rule")] = rules.get(e.get("label_rule"), 0) + 1
    print("\n  Labelling rule comparison (Improvement 1)      GOOD   BAD")
    print(f"    professor rule (portfolio PnL >= 0)        {pg:5d} {len(newly) - pg:5d}")
    print(f"    decision-level rule (own trades, > 0)      {og:5d} {len(newly) - og:5d}")
    print(f"    episodes where the rules disagree: {len(dis)} of {len(newly)} | our rule used: {rules}")
    dis.sort(key=lambda e: e.get("label_rule") != "decision_pnl")   # PnL disagreements first
    for e in dis[:2]:
        trades = ", ".join(f"{t['action']} {t['qty']} {t['symbol']}" for t in e.get("trades") or [])
        print(f"    e.g. {e.get('date')} [{trades}]: portfolio PnL ${e['pnl']:+.2f} -> professor "
              f"{e['label_professor_rule'].upper()}; own-trade PnL "
              f"{'$%+.2f' % e['decision_pnl'] if e.get('decision_pnl') is not None else 'n/a'} -> ours "
              f"{e['label'].upper()} ({e.get('label_rule')})")
