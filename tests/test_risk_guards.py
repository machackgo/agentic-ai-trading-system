import datetime as dt

import pytest

from trading_agent.risk_guards import (GuardLimits, OrderContext, apply_evidence_guard, buy_exposure,
                                       clip_to_portfolio, ConsecutiveErrorTracker, evaluate_order,
                                       is_paper_endpoint, order_halt_reason, parse_owner_authorization,
                                       reason_is_evidence, session_orders_enabled)

WL = {"AAPL", "MSFT", "SPY", "NVDA"}


def ctx(**kw):
    base = dict(loop=10, whitelist=WL, held_qty={"AAPL": 5}, price=100.0, price_is_fresh=True,
                gross_exposure=0.0)
    base.update(kw)
    return OrderContext(**base)


def buy(sym="MSFT", qty=1):
    return {"action": "buy", "symbol": sym, "qty": qty}


def test_valid_buy_is_sent():
    d = evaluate_order(buy(qty=5), ctx())
    assert d.send and d.reason is None


def test_hold_is_never_sent():
    assert evaluate_order({"action": "hold", "symbol": "AAPL", "qty": 0}, ctx()).reason == "hold"


def test_not_whitelisted():
    assert evaluate_order(buy("TSLA"), ctx()).reason == "not_whitelisted"


@pytest.mark.parametrize("qty", [0, -1, 51, 2.5, "5", None, True])
def test_invalid_qty(qty):
    assert evaluate_order(buy(qty=qty), ctx(price=1.0)).reason == "invalid_qty"


def test_qty_cap_boundary():
    assert evaluate_order(buy(qty=50), ctx(price=10.0)).send          # 50 shares, $500
    assert evaluate_order(buy(qty=51), ctx(price=10.0)).reason == "invalid_qty"


def test_sell_only_holdings():
    assert evaluate_order({"action": "sell", "symbol": "AAPL", "qty": 5}, ctx()).send
    assert evaluate_order({"action": "sell", "symbol": "AAPL", "qty": 6}, ctx()).reason == "sell_exceeds_held"
    assert evaluate_order({"action": "sell", "symbol": "MSFT", "qty": 1}, ctx()).reason == "sell_exceeds_held"


def test_duplicate_window_is_three_loops():
    recent = [(8, "MSFT", "buy")]
    assert evaluate_order(buy(), ctx(loop=10, recent_orders=recent)).reason == "duplicate_order"
    assert evaluate_order(buy(), ctx(loop=11, recent_orders=recent)).send
    # opposite side is not a duplicate
    assert evaluate_order(buy(), ctx(loop=10, recent_orders=[(9, "MSFT", "sell")])).send


def test_open_order_blocks():
    assert evaluate_order(buy(), ctx(open_order_symbols={"MSFT"})).reason == "open_order"


def test_market_closed_only_when_orders_enabled():
    assert evaluate_order(buy(), ctx(market_open=False)).reason == "market_closed"
    assert evaluate_order(buy(), ctx(market_open=False, orders_enabled=False)).send


def test_orders_per_run_cap():
    assert evaluate_order(buy(), ctx(orders_sent_this_run=19)).send
    assert evaluate_order(buy(), ctx(orders_sent_this_run=20)).reason == "order_cap"


def test_halt_and_loop_block():
    assert evaluate_order(buy(), ctx(halted="daily loss")).reason == "orders_halted"
    assert evaluate_order(buy(), ctx(loop_block="count unknown")).reason == "orders_blocked"


def test_unknown_or_stale_price_blocks_live_orders():
    assert evaluate_order(buy(), ctx(price=None)).reason == "price_unknown"
    assert evaluate_order(buy(), ctx(price_is_fresh=False)).reason == "stale_price"
    # dry run: still evaluated, no price-freshness requirement
    assert evaluate_order(buy(), ctx(price_is_fresh=False, orders_enabled=False)).send


def test_notional_cap_boundary():
    assert evaluate_order(buy(qty=10), ctx(price=100.0)).send                  # exactly $1,000
    assert evaluate_order(buy(qty=10), ctx(price=100.01)).reason == "notional_cap"


def test_gross_exposure_cap():
    assert evaluate_order(buy(qty=10), ctx(price=100.0, gross_exposure=4000.0)).send   # = $5,000
    assert evaluate_order(buy(qty=10), ctx(price=100.0, gross_exposure=4000.01)).reason == "exposure_cap"
    assert evaluate_order(buy(qty=1), ctx(gross_exposure=None)).reason == "exposure_unknown"
    # sells reduce exposure and are not checked against the cap
    assert evaluate_order({"action": "sell", "symbol": "AAPL", "qty": 5}, ctx(gross_exposure=9e9)).send


def test_buy_exposure_counts_pending_remainders_once():
    orders = [
        {"status": "new", "qty": 5, "filled_qty": 0, "last_price": 100.0},              # 500 pending
        {"status": "partially_filled", "qty": 10, "filled_qty": 4, "limit_price": 50},  # 300 pending
        {"status": "filled", "qty": 3, "filled_qty": 3, "last_price": 100.0},           # in positions
        {"status": "canceled", "qty": 9, "filled_qty": 0, "last_price": 100.0},         # nothing
    ]
    assert buy_exposure([1000.0, -200.0], orders) == pytest.approx(1000 + 200 + 500 + 300)
    assert buy_exposure([], [{"status": "new", "qty": 1, "filled_qty": 0}]) is None   # price unknown


def test_exposure_rechecked_per_buy_prevents_overshoot():
    """v3.2.1 fix: several BUYs in one loop cannot exceed the cap together."""
    def run(update_exposure):
        exposure, sent = 3500.0, []
        for sym in ("MSFT", "NVDA", "SPY"):
            if evaluate_order(buy(sym, 7), ctx(price=100.0, gross_exposure=exposure)).send:
                sent.append(sym)
                if update_exposure:          # v3.2.1: re-read from the broker before every BUY
                    exposure += 7 * 100.0
        return sent
    assert run(update_exposure=False) == ["MSFT", "NVDA", "SPY"]   # v3.2 bug: 3500 + 2100 = 5600
    assert run(update_exposure=True) == ["MSFT", "NVDA"]          # fixed: stops at 4900


def test_clip_to_portfolio_cash_and_holdings():
    decisions = [
        {"action": "buy", "symbol": "msft", "qty": "8"},
        {"action": "buy", "symbol": "NVDA", "qty": 5.0},
        {"action": "sell", "symbol": "AAPL", "qty": 9},
        {"action": "sell", "symbol": "SPY", "qty": 1},
        {"action": "buy", "symbol": "MSFT", "qty": 1},   # duplicate symbol -> dropped
    ]
    out = clip_to_portfolio(decisions, cash=1000.0, held={"AAPL": 5},
                            prices={"MSFT": 100.0, "NVDA": 100.0})
    by = {d["symbol"]: d for d in out}
    assert len(out) == 4
    assert by["MSFT"]["qty"] == 8                       # 8 * 100 = 800 <= 980
    assert by["NVDA"]["qty"] == 1                       # 180 left * 0.98 -> 1 share
    assert by["AAPL"]["qty"] == 5                       # clipped to holding
    assert by["SPY"]["action"] == "hold" and by["SPY"]["reason"] == "no_position_to_sell"


def test_clip_to_portfolio_insufficient_cash():
    out = clip_to_portfolio([buy("MSFT", 1)], cash=50.0, held={}, prices={"MSFT": 100.0})
    assert out[0]["action"] == "hold" and out[0]["reason"] == "insufficient_cash"


def test_daily_loss_halt():
    lim = GuardLimits()
    assert order_halt_reason(95_000.0, 100_000.0, 0, lim) == (None, "")          # exactly -5%: allowed
    assert order_halt_reason(94_999.99, 100_000.0, 0, lim)[0] == "run"
    assert order_halt_reason(None, 100_000.0, 0, lim)[0] == "loop"


def test_orders_per_day_halt():
    assert order_halt_reason(1.0, 1.0, 19)[0] is None
    assert order_halt_reason(1.0, 1.0, 20)[0] == "run"
    assert order_halt_reason(1.0, 1.0, None)[0] == "loop"


def test_three_consecutive_errors_halt():
    t = ConsecutiveErrorTracker()
    assert t.record_error() == ""
    assert t.record_error() == ""
    t.record_success()
    assert t.record_error() == "" and t.record_error() == ""
    assert t.record_error().startswith("3 order submit errors")


@pytest.mark.parametrize("raw,today,ok", [
    ("STAGE3 2026-11-09 2026-11-13", dt.date(2026, 11, 11), True),
    ("STAGE3 2026-11-09 2026-11-13", dt.date(2026, 11, 17), False),   # outside window
    ("STAGE2 2026-11-06", dt.date(2026, 11, 6), True),
    ("stage2 2026-11-06", dt.date(2026, 11, 7), False),
    ("STAGE3 2026-11-01 2026-11-09", dt.date(2026, 11, 5), False),    # 8-day window: malformed
    ("STAGE3 2026-11-13 2026-11-09", dt.date(2026, 11, 10), False),   # end before start
    ("STAGE4 2026-11-09", dt.date(2026, 11, 9), False),
    ("STAGE3 2026-11-09 x", dt.date(2026, 11, 9), False),
    ("", dt.date(2026, 11, 9), False),
    (None, dt.date(2026, 11, 9), False),
])
def test_owner_authorization(raw, today, ok):
    assert parse_owner_authorization(raw, today)[0] is ok


def test_paper_endpoint_check():
    assert is_paper_endpoint("https://paper-api.alpaca.markets/")
    assert not is_paper_endpoint("https://api.alpaca.markets")
    assert not is_paper_endpoint("https://paper-api.alpaca.markets", alpaca_paper_env="false")

    class Enum:
        value = "https://paper-api.alpaca.markets"
    assert is_paper_endpoint(Enum())


def test_session_gate():
    assert session_orders_enabled(True, True, True, False, True) == (True, True, "paper orders enabled")
    assert session_orders_enabled(True, True, False, False)[:2] == (True, False)    # dry run
    assert session_orders_enabled(True, False, True, False)[:2] == (True, False)
    assert session_orders_enabled(True, True, True, True)[:2] == (False, False)     # kill switch
    assert session_orders_enabled(True, True, True, False, False)[:2] == (False, False)  # adapter


def test_evidence_guard_and_reason_check():
    decs = [buy("MSFT", 1), {"action": "sell", "symbol": "AAPL", "qty": 1}, buy("NVDA", 1)]
    out = apply_evidence_guard(decs, bad_symbols={"MSFT"}, inconsistent={("AAPL", "sell")})
    assert [d["action"] for d in out] == ["hold", "hold", "buy"]
    assert out[0]["reason"] == "contradictory_evidence"
    assert not reason_is_evidence("[{'name': 'get_rsi', 'arguments': {'symbol': 'AAPL'}}]")
    assert not reason_is_evidence("buy")
    assert reason_is_evidence("RSI 57.7 is neutral and MACD is bullish")
