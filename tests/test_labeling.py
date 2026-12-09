from trading_agent.labeling import (compare_rules, decision_level_label, decision_pnl,
                                    portfolio_pnl_label)

DATES = ["2026-09-08", "2026-09-09", "2026-09-10"]
PRICES = {
    "META": {"2026-09-09": 700.00, "2026-09-10": 690.70},   # -9.30 per share
    "AAPL": {"2026-09-09": 200.00, "2026-09-10": 202.00},   # +2.00 per share
}


def entry(trades, date="2026-09-09", pnl=0.0, **kw):
    e = {"trades": trades, "date": date, "pnl": pnl}
    e.update(kw)
    return e


def test_portfolio_rule():
    assert portfolio_pnl_label(0.0, 1) == "good"          # >= 0 counts as good
    assert portfolio_pnl_label(-0.01, 1) == "bad"
    assert portfolio_pnl_label(100.0, 0) == "bad"         # no trade


def test_decision_pnl_signs():
    buy = [{"action": "buy", "symbol": "AAPL", "qty": 3}]
    sell = [{"action": "sell", "symbol": "AAPL", "qty": 3}]
    assert decision_pnl(buy, PRICES, "2026-09-09", "2026-09-10") == 6.0
    assert decision_pnl(sell, PRICES, "2026-09-09", "2026-09-10") == -6.0
    assert decision_pnl(buy, PRICES, "2026-09-09", None) is None


def test_portfolio_gain_but_own_trade_loss_is_bad():
    """Mirrors the notebook's example: portfolio +$136.69, own META buy -$9.30."""
    e = entry([{"action": "buy", "symbol": "META", "qty": 1}], pnl=136.69)
    assert portfolio_pnl_label(e["pnl"], 1) == "good"
    r = decision_level_label(e, PRICES, DATES)
    assert (r.label, r.rule, r.decision_pnl) == ("bad", "decision_pnl", -9.3)


def test_zero_own_pnl_is_bad_strict_threshold():
    prices = {"AAPL": {"2026-09-09": 200.0, "2026-09-10": 200.0}}
    r = decision_level_label(entry([{"action": "buy", "symbol": "AAPL", "qty": 1}]), prices, DATES)
    assert r.label == "bad"


def test_profitable_but_ungrounded_reason_is_bad():
    trades = [{"action": "buy", "symbol": "AAPL", "qty": 1}]
    assert decision_level_label(entry(trades), PRICES, DATES).label == "good"
    assert decision_level_label(entry(trades, grounding_errors=1), PRICES, DATES).rule == "grounding_filter"
    assert decision_level_label(entry(trades, generic_reasons=1), PRICES, DATES).label == "bad"


def test_non_executable_and_missing_next_day():
    assert decision_level_label(entry([]), PRICES, DATES).rule == "no_trade"
    last_day = entry([{"action": "buy", "symbol": "AAPL", "qty": 1}], date="2026-09-10")
    assert decision_level_label(last_day, PRICES, DATES).rule == "no_next_day_price"


def test_live_entry_without_date_uses_strict_portfolio_rule():
    e = entry([{"action": "buy", "symbol": "AAPL", "qty": 1}], date=None, pnl=0.0)
    r = decision_level_label(e, PRICES, DATES)
    assert (r.label, r.rule) == ("bad", "portfolio_pnl_strict")


def test_compare_rules_counts():
    entries = [
        entry([{"action": "buy", "symbol": "META", "qty": 1}], pnl=136.69),   # prof good, ours bad
        entry([{"action": "buy", "symbol": "AAPL", "qty": 1}], pnl=-5.0),     # prof bad, ours good
        entry([{"action": "buy", "symbol": "AAPL", "qty": 1}], pnl=5.0),      # both good
    ]
    c = compare_rules(entries, PRICES, DATES)
    assert c["portfolio_rule"] == {"good": 2, "bad": 1}
    assert c["decision_rule"] == {"good": 2, "bad": 1}
    assert c["disagreements"] == 2
