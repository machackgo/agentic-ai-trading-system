"""Deterministic risk guards for a proposed paper order.

Re-implementation, as pure functions, of the guard layer that ran in the
notebook (cell 64 ``run_trading_loop`` Step 7, cell 64 helpers
``_owner_order_authorization`` / ``_order_halt_reason`` / ``_buy_exposure`` /
``_paper_endpoint_ok``, and cell 27 ``_validate_decisions_portfolio`` /
``_apply_evidence_guard``). The notebook version is what ran during the live
paper week; this module exists so the rules can be read and tested without a
broker connection.

The guards only block invalid or unsafe orders. They do not make a model's
trading decision correct.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Collection, Iterable, Mapping, Optional, Sequence, Tuple

# Order statuses whose unfilled remainder no longer counts as pending exposure.
TERMINAL_ORDER_STATUSES = frozenset({"filled", "canceled", "expired", "rejected", "replaced"})

PAPER_BASE_URL = "https://paper-api.alpaca.markets"


@dataclass(frozen=True)
class GuardLimits:
    """Limits used during the live paper week (notebook cell 9 / cell 65)."""

    max_qty_per_order: int = 50
    max_order_notional: float = 1_000.0
    max_gross_exposure: float = 5_000.0
    max_orders_per_run: int = 20
    max_orders_per_day: int = 20
    max_daily_loss_pct: float = 5.0
    max_consecutive_errors: int = 3
    duplicate_window_loops: int = 3
    cash_buffer: float = 0.98  # buys are sized against 98% of cash (no margin)


@dataclass
class OrderContext:
    """Everything the pre-flight check needs to know about the current loop.

    ``gross_exposure`` is positions' market value plus the unfilled part of
    pending BUY orders (see :func:`buy_exposure`); ``None`` means it could not
    be read, and a BUY is then refused.
    """

    loop: int
    whitelist: Collection[str]
    held_qty: Mapping[str, float]
    price: Optional[float]
    price_is_fresh: bool = True
    gross_exposure: Optional[float] = 0.0
    orders_enabled: bool = True
    market_open: bool = True
    recent_orders: Sequence[Tuple[int, str, str]] = ()  # (loop, symbol, side)
    open_order_symbols: Collection[str] = ()
    orders_sent_this_run: int = 0
    halted: str = ""       # non-empty -> orders halted for the rest of the run
    loop_block: str = ""   # non-empty -> orders blocked for this loop only


@dataclass(frozen=True)
class GuardDecision:
    send: bool
    reason: Optional[str]  # guard key as counted in the live logs, e.g. "order_cap"
    detail: str = ""


def _is_whole_qty(qty) -> bool:
    # bool is a subclass of int; a JSON true/false is never a valid quantity.
    return isinstance(qty, int) and not isinstance(qty, bool)


def evaluate_order(order: Mapping, ctx: OrderContext,
                   limits: GuardLimits = GuardLimits()) -> GuardDecision:
    """Apply the Step-7 pre-flight guards to one decision, in the notebook's order.

    ``order`` is a decision dict with ``action`` ("buy"/"sell"/"hold"),
    ``symbol`` and ``qty``. Returns whether the order may be sent and, if not,
    the guard key. In a dry run (``orders_enabled=False``) the market-hours,
    halt, price-freshness and unknown-price checks are skipped, as in the
    notebook; the caps still apply.
    """
    act = str(order.get("action", "")).lower()
    sym = order.get("symbol")
    qty = order.get("qty")
    if act not in ("buy", "sell"):
        return GuardDecision(False, "hold", "not a BUY/SELL")

    if sym not in ctx.whitelist:
        return GuardDecision(False, "not_whitelisted", f"{sym} not in WHITELIST")
    if not _is_whole_qty(qty) or not (1 <= qty <= limits.max_qty_per_order):
        return GuardDecision(False, "invalid_qty", f"invalid qty {qty}")
    if act == "sell" and ctx.held_qty.get(sym, 0) < qty:
        return GuardDecision(False, "sell_exceeds_held", f"sell {qty} > held {ctx.held_qty.get(sym, 0)}")
    if any(o_sym == sym and o_side == act and ctx.loop - o_loop < limits.duplicate_window_loops
           for o_loop, o_sym, o_side in ctx.recent_orders):
        return GuardDecision(False, "duplicate_order",
                             f"duplicate of an order sent in the last {limits.duplicate_window_loops} loops")
    if sym in ctx.open_order_symbols:
        return GuardDecision(False, "open_order", "an order for this symbol is still open")
    if ctx.orders_enabled and not ctx.market_open:
        return GuardDecision(False, "market_closed", "market closed")
    if ctx.orders_sent_this_run >= limits.max_orders_per_run:
        return GuardDecision(False, "order_cap", f"order cap reached ({limits.max_orders_per_run} per run)")
    if ctx.orders_enabled and ctx.halted:
        return GuardDecision(False, "orders_halted", ctx.halted)
    if ctx.orders_enabled and ctx.loop_block:
        return GuardDecision(False, "orders_blocked", ctx.loop_block)

    price = ctx.price
    if price is None and ctx.orders_enabled:
        return GuardDecision(False, "price_unknown", "notional cap cannot be checked")
    if ctx.orders_enabled and not ctx.price_is_fresh:
        return GuardDecision(False, "stale_price", "no price bar dated today")
    if price is not None and qty * price > limits.max_order_notional:
        return GuardDecision(False, "notional_cap",
                             f"notional ${qty * price:,.0f} > ${limits.max_order_notional:,.0f}")
    if act == "buy" and price is not None:
        if ctx.gross_exposure is None:
            return GuardDecision(False, "exposure_unknown", "exposure cannot be verified")
        if ctx.gross_exposure + qty * price > limits.max_gross_exposure:
            return GuardDecision(False, "exposure_cap",
                                 f"gross ${ctx.gross_exposure:,.0f} + ${qty * price:,.0f} > "
                                 f"${limits.max_gross_exposure:,.0f}")
    return GuardDecision(True, None, "ok")


def _as_int_qty(q):
    """Accept integer-like quantities ("5", 5.0) the way the notebook did."""
    if isinstance(q, bool):
        return q
    if isinstance(q, float) and q.is_integer():
        return int(q)
    if isinstance(q, str) and q.strip().isdigit():
        return int(q.strip())
    return q


def clip_to_portfolio(decisions: Iterable[Mapping], cash: float, held: Mapping[str, float],
                      prices: Mapping[str, Optional[float]],
                      limits: GuardLimits = GuardLimits()) -> list:
    """Portfolio feasibility step (notebook ``_validate_decisions_portfolio``).

    - one decision per symbol (the first one wins);
    - SELL of a symbol not held -> HOLD ("no_position_to_sell"), SELL qty above
      the holding is clipped to the holding (no short selling);
    - BUY is clipped to what ``cash * cash_buffer`` can pay for at the known
      price; if nothing is affordable -> HOLD ("insufficient_cash") (no margin).
      Cash is reduced after each accepted BUY, so several BUYs share it.

    The course validator that ran before this step (action / qty checks) is
    not reproduced; quantity limits are enforced again by :func:`evaluate_order`.
    """
    remaining = float(cash or 0.0)
    seen, out = set(), []
    for raw in decisions:
        d = dict(raw)
        d["action"] = str(d.get("action", "hold")).strip().lower()
        sym = d.get("symbol")
        d["symbol"] = str(sym).strip().upper() if sym else sym
        d["qty"] = _as_int_qty(d.get("qty"))
        if not d["symbol"] or d["symbol"] in seen:
            continue
        seen.add(d["symbol"])
        if d["action"] == "sell":
            h = int(held.get(d["symbol"], 0))
            if h <= 0:
                d.update(action="hold", qty=None, reason="no_position_to_sell")
            elif _is_whole_qty(d["qty"]) and d["qty"] > h:
                d["qty"] = h
        elif d["action"] == "buy":
            px = prices.get(d["symbol"])
            if px:
                affordable = int((remaining * limits.cash_buffer) // px)
                if affordable <= 0:
                    d.update(action="hold", qty=None, reason="insufficient_cash")
                elif _is_whole_qty(d["qty"]):
                    d["qty"] = min(d["qty"], affordable)
                    remaining -= d["qty"] * px
        out.append(d)
    return out


def order_halt_reason(equity: Optional[float], last_equity: Optional[float],
                      orders_today: Optional[int],
                      limits: GuardLimits = GuardLimits()) -> Tuple[Optional[str], str]:
    """Per-loop account check (notebook ``_order_halt_reason``).

    Returns ``(scope, reason)``: scope ``"run"`` halts orders for the rest of
    the run, ``"loop"`` blocks this loop only (unknown data -> fail closed),
    ``None`` means OK.
    """
    if equity is None or last_equity is None:
        return "loop", "equity / last close equity unavailable"
    if last_equity > 0 and equity < last_equity * (1 - limits.max_daily_loss_pct / 100):
        return "run", f"daily loss limit: equity {equity:,.2f} < {100 - limits.max_daily_loss_pct:g}% of {last_equity:,.2f}"
    if orders_today is None:
        return "loop", "today's order count unavailable"
    if orders_today >= limits.max_orders_per_day:
        return "run", f"daily order cap reached ({orders_today} >= {limits.max_orders_per_day})"
    return None, ""


class ConsecutiveErrorTracker:
    """Halts order submission after N submit errors in a row (no retries)."""

    def __init__(self, limits: GuardLimits = GuardLimits()):
        self.limit = limits.max_consecutive_errors
        self.in_a_row = 0
        self.halted = ""

    def record_success(self) -> None:
        self.in_a_row = 0

    def record_error(self) -> str:
        self.in_a_row += 1
        if self.in_a_row >= self.limit and not self.halted:
            self.halted = f"{self.in_a_row} order submit errors in a row"
        return self.halted


def parse_owner_authorization(raw: Optional[str], today: _dt.date) -> Tuple[bool, str]:
    """Owner authorization window (notebook ``_owner_order_authorization``).

    Accepts ``"STAGE2 <date>"`` or ``"STAGE3 <start> <end>"`` (ISO dates,
    US/Eastern, window at most 7 days) and returns whether ``today`` is covered.
    Anything missing, malformed or outside the window -> not authorized.
    """
    if not raw:
        return False, "no owner authorization -> orders NOT authorized"
    parts = str(raw).strip().split()
    try:
        stage = parts[0].upper()
        if stage not in ("STAGE2", "STAGE3") or len(parts) not in (2, 3):
            raise ValueError
        start = _dt.date.fromisoformat(parts[1])
        end = _dt.date.fromisoformat(parts[-1])
        if end < start or (end - start).days > 7:
            raise ValueError
    except (ValueError, IndexError):
        return False, "owner authorization is malformed -> orders NOT authorized"
    if not (start <= today <= end):
        return False, f"{stage} {start}..{end} does not cover {today} -> orders NOT authorized"
    return True, f"{stage} {start}..{end} covers {today} -> orders AUTHORIZED"


def is_paper_endpoint(base_url, alpaca_paper_env: Optional[str] = "true") -> bool:
    """True only for the exact Alpaca paper URL and ALPACA_PAPER=true (fail closed)."""
    try:
        if str(alpaca_paper_env if alpaca_paper_env is not None else "true").lower() != "true":
            return False
        url = getattr(base_url, "value", base_url)
        return str(url).rstrip("/") == PAPER_BASE_URL
    except Exception:
        return False


def session_orders_enabled(enable_paper_orders: bool, paper_endpoint_ok: bool,
                           owner_authorized: bool, kill_switch_on: bool,
                           adapter_verified: bool = True) -> Tuple[bool, bool, str]:
    """Start-of-run gate. Returns ``(loop_may_start, orders_enabled, reason)``.

    - adapter not verified -> the loop refuses to start (no base-model fallback);
    - kill switch present  -> the loop does not start;
    - otherwise orders are enabled only if the order switch is on, the client is
      the paper endpoint, and the owner authorization covers today. If not, the
      run is a dry run (decisions are logged, nothing is sent).
    """
    if not adapter_verified:
        return False, False, "adapter not verified: refusing to trade"
    if kill_switch_on:
        return False, False, "kill switch present: loop not started"
    if not enable_paper_orders:
        return True, False, "order switch off: dry run"
    if not paper_endpoint_ok:
        return True, False, "client is not the paper endpoint: dry run"
    if not owner_authorized:
        return True, False, "owner authorization does not cover today: dry run"
    return True, True, "paper orders enabled"


def buy_exposure(position_market_values: Iterable[float],
                 buy_orders: Iterable[Mapping]) -> Optional[float]:
    """Gross exposure for the BUY cap (notebook ``_buy_exposure``, v3.2.1).

    = sum of |position market value| + unfilled remainder of every
    non-terminal BUY order, priced at its limit price or the last price.
    Each order is a mapping with ``status``, ``qty``, ``filled_qty`` and
    ``limit_price`` or ``last_price``. Returns ``None`` (caller refuses the BUY)
    if a pending order's quantity or price is unknown.
    """
    pending = 0.0
    for o in buy_orders:
        if str(o.get("status", "")).lower() in TERMINAL_ORDER_STATUSES:
            continue
        try:
            rem = float(o.get("qty") or 0) - float(o.get("filled_qty") or 0)
        except (TypeError, ValueError):
            return None
        if rem <= 0:
            continue
        px = o.get("limit_price") or o.get("last_price")
        if px is None:
            return None
        pending += rem * float(px)
    held = sum(abs(float(v)) for v in position_market_values)
    return held + pending


_GENERIC_TOOLCALL_MARKERS = ("'name':", "'arguments'")


def reason_is_evidence(reason) -> bool:
    """A BUY/SELL reason must be prose (>= 8 chars), not a copy of tool calls."""
    r = str(reason or "").strip()
    if len(r) < 8:
        return False
    low = r.lower().replace('"', "'")
    return not ((_GENERIC_TOOLCALL_MARKERS[0] in low and _GENERIC_TOOLCALL_MARKERS[1] in low)
                or low.startswith("[{") or "<tool_call>" in low)


def apply_evidence_guard(decisions: Iterable[Mapping], bad_symbols: Collection[str] = (),
                         inconsistent: Collection[Tuple[str, str]] = ()) -> list:
    """Contradictory-evidence guard: BUY/SELL -> HOLD ("contradictory_evidence").

    ``bad_symbols``: symbols whose reason misquotes a tool value or sign;
    ``inconsistent``: (symbol, action) pairs whose reason cites only
    opposite-direction evidence. Both come from the notebook's grounding check.
    """
    out = []
    for raw in decisions:
        d = dict(raw)
        if d.get("action") in ("buy", "sell") and (
                d.get("symbol") in bad_symbols or (d.get("symbol"), d["action"]) in inconsistent):
            d.update(action="hold", qty=None, reason="contradictory_evidence")
        out.append(d)
    return out
