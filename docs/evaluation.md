# Evaluation

There are three different kinds of evidence here. They should not be mixed.

| Kind | Broker | Money | What it can show |
|---|---|---|---|
| Historical backtest | course simulator (daily closes, yfinance) | simulated $100,000 | how decisions would have played out on past dates |
| Live paper trading | Alpaca paper API (simulated broker) | paper $100,000, no real money | that the full loop runs end to end with real-time data and guards |
| Dry run | none | none | that the loop runs; decisions are logged, nothing is sent |

## 1. Task 4a: base-model backtest and labels

- Base Qwen2.5-1.5B-Instruct, no adapter, 60 trading days (Aug 14 – Nov 6 2026), one decision per day, $100,000 simulated start.
- Result: $99,778.65 (−0.22%), 46 simulated trades.
- 39 episodes were logged (the course collector drops days with no executable trade or no tool use).
- Labels: the course rule (whole-portfolio next-day P&L ≥ 0) gives 22 GOOD / 17 BAD; my decision-level rule gives 18 GOOD / 21 BAD. They disagree on 8 of 39 episodes. Example: on Sep 9 the agent bought 1 META; the portfolio gained $136.69 (course rule: GOOD), but the META purchase itself lost $9.30 by the next close (my rule: BAD).

**Why the change:** the portfolio P&L mostly reflects positions bought on earlier days, and a P&L of exactly 0 usually meant nothing executed. Labelling those as GOOD would teach the model to copy decisions that did not cause the gain.

**What it does not show:** a one-day move is a noisy label. A GOOD label can be luck.

## 2. Task 4b: fine-tuning

18 GOOD episodes → 18 examples. Training loss fell from 0.6288 to 0.2562 over 3 epochs. There was no held-out validation split in this run; the loss only shows the adapter fit the 18 examples.

## 3. Task 4c: base vs LoRA on the same dates

- 20 trading days, Oct 12 – Nov 6 2026, same starting state, same backtester. The base arm is the same model with the adapter disabled.
- Base: $99,805.43 (−0.19457%, 13 trades). LoRA: $99,958.03 (−0.04197%, 5 trades). Difference: +$152.60 for LoRA.
- **These dates are inside the 4a window that produced the training labels.** The comparison is in-sample. Both arms lost money. LoRA also traded less (5 vs 13), so part of the difference may simply be lower activity. This is not evidence that fine-tuning generalizes.

## 4. Live paper week (Nov 11–13 2026)

| Day | Loops | Proposals | Guard overrides | Orders sent | End equity |
|---|---|---|---|---|---|
| Nov 11 | 80 | 80 | 78 (contradictory_evidence 74, duplicate_order 4) | 2 | $100,004.19 |
| Nov 12 | 80 | 80 | 60 (order_cap 43, duplicate_order 10, contradictory_evidence 7) | 20 | $99,978.35 |
| Nov 13 | 80 | 83 | 63 (order_cap 48, duplicate_order 14, contradictory_evidence 1) | 20 | $99,968.08 |

- Opening reference $100,000.00; last snapshot $99,968.08 (−$31.92, −0.03192%).
- Every run started by verifying the LoRA adapter (SHA-256 `03870334…8615`), the paper endpoint, and the owner authorization window.
- "Orders sent" = submissions accepted by the paper API. The status logged about 2 s later was filled for 38, partially filled for 2, and new for 2. Final fills were not reconciled with an Alpaca account statement.
- On Nov 11 an earlier run stopped after 1 loop (the log shows the Task 2 tools were not loaded in that session; no orders were sent). The counted run was restarted 8 minutes later.

**Reading:** the loop ran unattended for 240 loops with auditable decisions, and the guards were active. The guards blocked most proposals, which shows how often the model's proposals were unsupported or repetitive. The tiny P&L is not a measure of skill.

## 5. Dry run (Nov 17 2026)

The authorization window (Nov 9–13) did not cover Nov 17, so the run was a dry run: 80 loops, 80 hypothetical decisions, 0 orders. Its reflections went to separate `*_DRYRUN` files. It is excluded from all paper-trading totals.

## 6. Improvement experiments

- **Improvement 3 (date-safe tools):** for an Oct 10 decision, the original history tool returned 5 bars dated Nov 2–6 (all after the decision day). The dated wrapper returned Oct 5–9 (none after). This removes one form of look-ahead in backtests; it does not by itself improve returns. `tests/test_date_safe.py` checks the same property on synthetic data.
- **Improvement 2 (prompt format, ungraded):** on 3 fixed dates the chat-template setting had fewer nudges (4 → 1) and parse failures (4 → 0) and more executable days (2 → 3) than the course prompt with sampling. Earlier local runs, before a prompt fix, showed the opposite. With n = 3 and a sampled baseline, this is inconclusive.

## What would make the evaluation stronger

A truly held-out date range for 4c, multiple seeds or sampled runs with confidence intervals, more training data, multi-day labels, and broker-side fill and equity reconciliation.
