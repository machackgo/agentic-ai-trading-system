#!/usr/bin/env python3
"""Summarize the agent's daily trading logs into aggregate JSON.

Usage:
    python scripts/summarize_live_logs.py LOG [LOG ...] > results/live_week_summary.json

Reads only the run-level summary lines the notebook printed:

    ===== Run started <date> <time> UTC =====
    [ADAPTER] verified: ... sha256=<hex> ...
    [SETUP] Paper endpoint verified: True | order submission: ENABLED (paper)
    LOOP #<n> / <N> | ...
    [STEP 1] Equity $<x> | ...                       (first loop of the run only)
    [STEP 7] ORDER <SIDE> <qty> <SYM> -> id <...> status <STATUS>   (only the status is kept)
    LOOP FINISHED | iterations N | orders sent N | dry-run N | rejected/errors N
    Model BUY/SELL proposals: N | guard overrides: N {...} | trades ...
    Final equity $<x> | cash $<y>

Output contains counts and equity snapshots only: no news text, no order IDs,
no symbols or quantities of individual orders. A log file may contain several
runs (e.g. a restart); every run is listed, and the session summary uses the
last run that printed LOOP FINISHED.

"Orders sent" counts submissions accepted by the paper API. The order status
is the one logged about 2 seconds after submission; it is not a reconciled
fill record.
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from typing import Dict, List, Optional

RE_RUN = re.compile(r"^===== Run started (\S+ \S+) UTC =====")
RE_ADAPTER = re.compile(r"^\[ADAPTER\] verified: .*sha256=([0-9a-f]{64})")
RE_SETUP = re.compile(r"^\[SETUP\] Paper endpoint verified: (\w+) \| order submission: (ENABLED|DISABLED)")
RE_LOOP = re.compile(r"^LOOP #(\d+) / (\d+)")
RE_STEP1 = re.compile(r"^\[STEP 1\] Equity \$([\d,]+\.\d+)")
RE_ORDER = re.compile(r"^\[STEP 7\] ORDER (BUY|SELL) .* status (\S+)")
RE_FINISHED = re.compile(r"^LOOP FINISHED \| iterations (\d+) \| orders sent (\d+) \| dry-run (\d+) \| "
                         r"rejected/errors (\d+)")
RE_PROPOSALS = re.compile(r"^Model BUY/SELL proposals: (\d+) \| guard overrides: (\d+)\s*(\{.*\})?")
RE_FINAL = re.compile(r"^Final equity \$([\d,]+\.\d+) \| cash \$([\d,]+\.\d+)")


def _money(s: str) -> float:
    return float(s.replace(",", ""))


def _new_run(started: Optional[str]) -> dict:
    return {"started_utc": started, "adapter_sha256": None, "paper_endpoint_verified": None,
            "order_submission": None, "loops_started": 0, "opening_equity": None,
            "order_status_at_log_time": {}, "finished": False}


def parse_log(text: str) -> List[dict]:
    runs: List[dict] = []
    cur: Optional[dict] = None
    for line in text.splitlines():
        line = line.rstrip()
        m = RE_RUN.match(line)
        if m:
            cur = _new_run(m.group(1))
            runs.append(cur)
            continue
        if cur is None:
            if not line.strip():
                continue
            cur = _new_run(None)
            runs.append(cur)
        if (m := RE_ADAPTER.match(line)):
            cur["adapter_sha256"] = m.group(1)
        elif (m := RE_SETUP.match(line)):
            cur["paper_endpoint_verified"] = m.group(1) == "True"
            cur["order_submission"] = "paper" if m.group(2) == "ENABLED" else "dry_run"
        elif (m := RE_LOOP.match(line)):
            cur["loops_started"] += 1
        elif (m := RE_STEP1.match(line)):
            if cur["opening_equity"] is None:
                cur["opening_equity"] = _money(m.group(1))
        elif (m := RE_ORDER.match(line)):
            st = m.group(2).split(".")[-1].lower()
            cur["order_status_at_log_time"][st] = cur["order_status_at_log_time"].get(st, 0) + 1
        elif (m := RE_FINISHED.match(line)):
            cur.update(finished=True, iterations=int(m.group(1)), orders_sent=int(m.group(2)),
                       dry_run_decisions=int(m.group(3)), rejected_or_errors=int(m.group(4)))
        elif (m := RE_PROPOSALS.match(line)):
            cur["model_buy_sell_proposals"] = int(m.group(1))
            cur["guard_overrides"] = int(m.group(2))
            cur["guard_overrides_by_reason"] = ast.literal_eval(m.group(3)) if m.group(3) else {}
        elif (m := RE_FINAL.match(line)):
            cur["final_equity"] = _money(m.group(1))
            cur["final_cash"] = _money(m.group(2))
    return runs


def summarize(paths: List[str]) -> dict:
    sessions: Dict[str, dict] = {}
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            runs = parse_log(f.read())
        done = [r for r in runs if r["finished"]]
        main = done[-1] if done else (runs[-1] if runs else _new_run(None))
        name = os.path.splitext(os.path.basename(p))[0]
        sessions[name] = {
            "mode": main.get("order_submission"),
            "runs_in_file": len(runs),
            "incomplete_runs": [{"started_utc": r["started_utc"], "loops_started": r["loops_started"],
                                 "orders_sent": r.get("orders_sent", 0)} for r in runs if not r["finished"]],
            **{k: main.get(k) for k in (
                "started_utc", "adapter_sha256", "paper_endpoint_verified", "loops_started",
                "iterations", "orders_sent", "dry_run_decisions", "rejected_or_errors",
                "model_buy_sell_proposals", "guard_overrides", "guard_overrides_by_reason",
                "order_status_at_log_time", "opening_equity", "final_equity", "final_cash")},
        }
    paper = {k: v for k, v in sessions.items() if v["mode"] == "paper" and v.get("iterations")}
    totals = {
        "paper_sessions": sorted(paper),
        "loops": sum(v["iterations"] for v in paper.values()),
        "orders_sent": sum(v["orders_sent"] for v in paper.values()),
        "model_buy_sell_proposals": sum(v["model_buy_sell_proposals"] or 0 for v in paper.values()),
        "guard_overrides": sum(v["guard_overrides"] or 0 for v in paper.values()),
    }
    if paper:
        first, last = sorted(paper)[0], sorted(paper)[-1]
        open_eq, final_eq = paper[first]["opening_equity"], paper[last]["final_equity"]
        totals.update(opening_equity=open_eq, final_equity=final_eq)
        if open_eq and final_eq is not None:
            totals["change_usd"] = round(final_eq - open_eq, 2)
            totals["change_pct"] = round((final_eq - open_eq) / open_eq * 100, 5)
        statuses: Dict[str, int] = {}
        for v in paper.values():
            for st, n in (v["order_status_at_log_time"] or {}).items():
                statuses[st] = statuses.get(st, 0) + n
        totals["order_status_at_log_time"] = statuses
    return {
        "note": ("Alpaca PAPER account (simulated broker, no real money). 'orders_sent' = submissions "
                 "accepted by the paper API; 'order_status_at_log_time' = status logged ~2 s after "
                 "submission, not a reconciled fill record. Dry-run sessions send no orders and are "
                 "excluded from paper totals."),
        "sessions": sessions,
        "paper_totals": totals,
    }


def main(argv: List[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    json.dump(summarize(argv), sys.stdout, indent=2, sort_keys=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
