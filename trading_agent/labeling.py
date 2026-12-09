"""GOOD/BAD labels for logged agent episodes.

Two rules, side by side:

* ``portfolio_pnl_label`` - the course's baseline rule: GOOD when the whole
  portfolio's next-step P&L is >= threshold and the episode had a trade.
* ``decision_level_label`` - my rule (notebook cell 29, "Improvement 1"):
  GOOD only if the next-day P&L of *that day's own trades* is strictly
  positive AND the reasons were grounded (no contradicted indicator claims,
  no empty/generic reasons). Episodes without an executable trade, or whose
  next-day price is unknown, are BAD.

The notebook version (inside the course ``TradingDataCollector.auto_label``)
is what produced the 4a labels; this module re-states the same logic as pure
functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Mapping, Optional, Sequence


@dataclass(frozen=True)
class LabelResult:
    label: str                      # "good" | "bad"
    rule: str                       # which branch decided the label
    decision_pnl: Optional[float] = None


def portfolio_pnl_label(pnl: float, n_trades: int, threshold: float = 0.0,
                        min_trades: int = 1) -> str:
    """Baseline rule: "good" if n_trades >= min_trades and pnl >= threshold."""
    if n_trades < min_trades:
        return "bad"
    return "good" if pnl >= threshold else "bad"


def decision_pnl(trades: Iterable[Mapping], prices: Mapping[str, Mapping[str, float]],
                 date: str, next_date: Optional[str]) -> Optional[float]:
    """Sum of sign * qty * (close[next_date] - close[date]) over the day's trades.

    sign = +1 for BUY, -1 for SELL. Trades without both prices are skipped;
    returns ``None`` when no trade could be priced.
    """
    total, known = 0.0, 0
    for t in trades:
        p0 = prices.get(t["symbol"], {}).get(date)
        p1 = prices.get(t["symbol"], {}).get(next_date) if next_date else None
        if p0 is None or p1 is None:
            continue
        sign = 1 if t["action"] == "buy" else -1
        total += sign * t["qty"] * (p1 - p0)
        known += 1
    return round(total, 2) if known else None


def decision_level_label(entry: Mapping, prices: Mapping[str, Mapping[str, float]],
                         dates: Sequence[str], threshold: float = 0.0,
                         min_trades: int = 1) -> LabelResult:
    """Decision-level label for one episode.

    ``entry`` keys: ``trades`` (list of {action, symbol, qty} that were
    executable), ``date`` (decision date), ``pnl`` (portfolio P&L, used only
    when the entry has no date, i.e. live episodes), ``grounding_errors`` and
    ``generic_reasons`` (counts from the reason check), optional ``n_trades``.
    """
    trades = list(entry.get("trades") or [])
    n_trades = entry.get("n_trades", len(trades))
    if n_trades < min_trades:
        return LabelResult("bad", "no_trade")
    date = entry.get("date")
    if date and trades and date in dates:
        i = list(dates).index(date)
        nxt = dates[i + 1] if i + 1 < len(dates) else None
        dpnl = decision_pnl(trades, prices, date, nxt)
        if dpnl is None:
            return LabelResult("bad", "no_next_day_price")
        if dpnl > threshold:
            if entry.get("grounding_errors") or entry.get("generic_reasons"):
                # a profitable trade justified by false or empty reasons is not a good example
                return LabelResult("bad", "grounding_filter", dpnl)
            return LabelResult("good", "decision_pnl", dpnl)
        return LabelResult("bad", "decision_pnl", dpnl)
    pnl = entry.get("pnl")
    return LabelResult("good" if pnl is not None and pnl > threshold else "bad",
                       "portfolio_pnl_strict")


def compare_rules(entries: Iterable[Mapping], prices: Mapping[str, Mapping[str, float]],
                  dates: Sequence[str], threshold: float = 0.0, min_trades: int = 1) -> dict:
    """Count GOOD/BAD under both rules and the episodes where they disagree."""
    rows: List[dict] = []
    for e in entries:
        trades = list(e.get("trades") or [])
        n = e.get("n_trades", len(trades))
        prof = portfolio_pnl_label(e.get("pnl", 0.0), n, threshold, min_trades)
        ours = decision_level_label(e, prices, dates, threshold, min_trades)
        rows.append({"date": e.get("date"), "professor": prof, "ours": ours.label,
                     "rule": ours.rule, "decision_pnl": ours.decision_pnl, "pnl": e.get("pnl")})
    n = len(rows)
    pg = sum(r["professor"] == "good" for r in rows)
    og = sum(r["ours"] == "good" for r in rows)
    return {
        "episodes": n,
        "portfolio_rule": {"good": pg, "bad": n - pg},
        "decision_rule": {"good": og, "bad": n - og},
        "disagreements": sum(r["professor"] != r["ours"] for r in rows),
        "rows": rows,
    }
