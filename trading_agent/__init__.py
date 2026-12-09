"""Portable, testable re-implementations of the student-designed parts of the
CS554 LLM paper-trading agent.

The notebook versions in ``notebook_code/`` are what actually ran (in Colab,
inside the course framework). The modules here re-state the same rules as
small pure functions so they can be unit-tested without the course framework,
a GPU, or any broker/API keys.
"""

from .risk_guards import (GuardLimits, OrderContext, GuardDecision, evaluate_order,
                          clip_to_portfolio, order_halt_reason, parse_owner_authorization,
                          is_paper_endpoint, buy_exposure, session_orders_enabled,
                          ConsecutiveErrorTracker)
from .labeling import (portfolio_pnl_label, decision_pnl, decision_level_label,
                       compare_rules)
from .date_safe import (bars_as_of, wilder_rsi, rsi_as_of, macd_as_of, rsi_band,
                        price_history_as_of)
from .memory import ReflectionMemory

__all__ = [
    "GuardLimits", "OrderContext", "GuardDecision", "evaluate_order", "clip_to_portfolio",
    "order_halt_reason", "parse_owner_authorization", "is_paper_endpoint", "buy_exposure",
    "session_orders_enabled", "ConsecutiveErrorTracker",
    "portfolio_pnl_label", "decision_pnl", "decision_level_label", "compare_rules",
    "bars_as_of", "wilder_rsi", "rsi_as_of", "macd_as_of", "rsi_band", "price_history_as_of",
    "ReflectionMemory",
]
__version__ = "0.1.0"
