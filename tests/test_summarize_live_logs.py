import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("summ", os.path.join(ROOT, "scripts", "summarize_live_logs.py"))
summ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summ)

SHA = "0" * 64
LOG = f"""
===== Run started 2026-01-05 15:00 UTC =====
[ADAPTER] verified: r=8 | sha256={SHA} matches
[SETUP] Paper endpoint verified: True | order submission: ENABLED (paper)
LOOP #1 / 2 | Pending reflections: 0
[STEP 1] Equity $100,000.00 | Cash $100,000.00 | Positions: none
[STEP 7] ORDER BUY 1 AAPL -> id abc-123 status OrderStatus.FILLED
LOOP #2 / 2 | Pending reflections: 1
[STEP 1] Equity $99,990.00 | Cash $99,700.00 | Positions: AAPL x1
LOOP FINISHED | iterations 2 | orders sent 1 | dry-run 0 | rejected/errors 0
Model BUY/SELL proposals: 3 | guard overrides: 2 {{'duplicate_order': 1, 'order_cap': 1}} | trades sent: 1
Final equity $99,995.50 | cash $99,700.00
"""


def test_parse_and_summarize(tmp_path):
    p = tmp_path / "2026-01-05.log"
    p.write_text(LOG)
    out = summ.summarize([str(p)])
    s = out["sessions"]["2026-01-05"]
    assert s["mode"] == "paper" and s["iterations"] == 2 and s["orders_sent"] == 1
    assert s["guard_overrides_by_reason"] == {"duplicate_order": 1, "order_cap": 1}
    assert s["opening_equity"] == 100000.0 and s["final_equity"] == 99995.5
    assert s["order_status_at_log_time"] == {"filled": 1}
    assert out["paper_totals"]["change_usd"] == -4.5
    assert "abc-123" not in str(out)              # order ids are never copied


def test_dry_run_excluded_from_paper_totals(tmp_path):
    p = tmp_path / "2026-01-06.log"
    p.write_text(LOG.replace("ENABLED (paper)", "DISABLED (dry run)"))
    out = summ.summarize([str(p)])
    assert out["sessions"]["2026-01-06"]["mode"] == "dry_run"
    assert out["paper_totals"]["paper_sessions"] == []
