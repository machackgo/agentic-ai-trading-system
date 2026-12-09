# Results provenance

Every number in the README and docs, with where it comes from. Sources:

- **NB** = the submitted, executed notebook (`Trading Agent Submission Package.ipynb`, not
  included). "cell N" uses 0-based cell indices as stored in the `.ipynb` file.
- **LOG yyyy-mm-dd** = the agent's daily log file `yyyy-mm-dd.log` (private, not included).
  Aggregates were extracted with `scripts/summarize_live_logs.py` into
  `results/live_week_summary.json`.
- **TL** = `lora_adapter/training_log.json` (copied as `results/adapter_training_log.json`).
- **AC** = `lora_adapter/adapter_config.json` (not included; values listed below).
- **REPORT** = the final written report submitted on Nov 19 2026 (not included).

All values were re-checked against these sources on 2026-12-09.

## Live paper trading (Alpaca paper account, no real money)

| Value | Source (line pattern) |
|---|---|
| 80 loops on Nov 11, 12, 13 (240 total) | LOG 2026-11-11/12/13: `LOOP FINISHED \| iterations 80 \| ...` (lines 4237, 4306, 4196) |
| Orders sent 2 / 20 / 20 (= 42) | same lines: `orders sent 2`, `orders sent 20`, `orders sent 20` |
| Rejected/errors 0 on each day | same lines: `rejected/errors 0` |
| Model BUY/SELL proposals 80 / 80 / 83 (= 243) | LOG: `Model BUY/SELL proposals: N \| guard overrides: ...` (lines 4238, 4307, 4197) |
| Guard overrides 78 {contradictory_evidence 74, duplicate_order 4} | LOG 2026-11-11 line 4238 |
| Guard overrides 60 {duplicate_order 10, contradictory_evidence 7, order_cap 43} | LOG 2026-11-12 line 4307 |
| Guard overrides 63 {duplicate_order 14, order_cap 48, contradictory_evidence 1} | LOG 2026-11-13 line 4197 |
| Guard overrides total 201 | sum of the three lines above (also REPORT live-week table) |
| Final equity $100,004.19 / $99,978.35 / $99,968.08 | LOG: `Final equity $X \| cash $Y` (lines 4240, 4309, 4199) |
| Opening reference $100,000.00 | LOG 2026-11-11 line 70: first `[STEP 1] Equity $100,000.00` of the completed run |
| Change −$31.92 / −0.03192% | computed: 99,968.08 − 100,000.00; also REPORT "Final balance" table |
| Order status logged ~2 s after submit: 38 filled, 2 partially_filled, 2 new | LOG: `[STEP 7] ORDER ... status OrderStatus.X` lines, counted by the script. Not a fill reconciliation. |
| Validation retries for sells of stocks not held: 9 / 10 / 50 loops (Nov 11/12/13) | LOG: count of lines containing `[Agent] validation retry:` with `you do not hold this stock` |
| All-HOLD fallbacks after unusable output: 2 / 0 / 1 loops | LOG: count of `[Agent] No valid decision — fallback (all HOLD).` lines |
| 42 stored reflections at the end of Nov 13 | LOG 2026-11-13 line 4167: `[STEP 5] Memory retrieval: 2 of 42 stored reflections` |
| Nov 11 had an earlier run that stopped after 1 loop with 0 orders | LOG 2026-11-11 lines 2–50: `===== Run started 2026-11-11 15:06 UTC =====`, one `LOOP #1`, `[STEP 3 ERROR] NameError: name 'get_extra_context' is not defined`; the counted run starts at line 51 (`15:14 UTC`) |
| Adapter SHA-256 `03870334fbfde838fd909e2788594103206f9c995752d69cc3149f33d57e8615` verified at the start of every run | LOG all days: `[ADAPTER] verified: ... sha256=... matches the weights in memory` (line 10; also line 59 on Nov 11). Matches `shasum -a 256 adapter_model.safetensors` of the submitted adapter. |
| Paper endpoint verified, orders authorized Nov 11–13 | LOG: `[GATE] owner authorization STAGE3 2026-11-09..2026-11-13 covers today ...` and `[SETUP] Paper endpoint verified: True \| order submission: ENABLED (paper)` (lines 11–12) |
| Limits in force (50 sh, $1,000, $5,000, 20/run, 20/day, −5%, 3 errors) | LOG 2026-11-11 line 13: `[SETUP] Limits: qty <= 50/order \| notional <= $1,000/order \| ...`; NB cell 9 and cell 65 |

## Dry run (no orders)

| Value | Source |
|---|---|
| Nov 17: 80 loops, 0 orders, 80 dry-run decisions | LOG 2026-11-17 line 4131: `LOOP FINISHED \| iterations 80 \| orders sent 0 \| dry-run 80` |
| Authorization did not cover Nov 17 | LOG 2026-11-17 line 11: `... does not cover today 2026-11-17 (ET) -> orders NOT authorized` |
| Final equity snapshot $99,911.90 | LOG 2026-11-17 line 4134 (positions from Nov 13 marked to market; not trading results) |

## Historical backtest, Task 4a (simulated)

| Value | Source |
|---|---|
| Period 2026-08-14 → 2026-11-06 | NB cell 52 output, `RESULTS` block: `Period:  2026-08-14  →  2026-11-06` |
| Initial $100,000.00, final $99,778.65, return −0.22% | NB cell 52 output, `Initial`, `Final`, `Return` lines |
| 46 simulated trades | NB cell 52 output, `Trades: 46` |
| 39 labelled episodes, 18 GOOD / 21 BAD | NB cell 52 output: `Labelled 39 episodes  →  18 good, 21 bad` |
| Portfolio-P&L rule 22 GOOD / 17 BAD | NB cell 52 output: `professor rule (portfolio PnL >= 0)  22  17` |
| Decision-level rule 18 GOOD / 21 BAD, 8 of 39 disagree | NB cell 52 output: `decision-level rule ...  18  21`, `episodes where the rules disagree: 8 of 39` |
| Example: Sep 9 buy 1 META, portfolio +$136.69 (GOOD) vs own trade −$9.30 (BAD) | NB cell 52 output, first `e.g.` line |
| `n_days=60` | NB cell 52 source |

## Paired backtest, Task 4c (simulated, in-sample)

| Value | Source |
|---|---|
| Period 2026-10-12 → 2026-11-06 for both arms | NB cell 60 output, both `RESULTS` blocks |
| Base: $99,805.43, 13 trades | NB cell 60 output, first `RESULTS` block |
| LoRA: $99,958.03, 5 trades | NB cell 60 output, second `RESULTS` block |
| −0.194570% vs −0.041970%; difference +$152.60 / +0.152600 pp | NB cell 61 output (unrounded) |
| In-sample (inside the 4a window) | NB cell 61 output `Caveat: these 20 days are inside the 4a training window`; cell 62 note; dates: 4a ended 2026-11-06 |
| Base arm = same model with the adapter disabled | NB cell 60 source: `with lora_model.disable_adapter(): run_backtest(...)` |

## Fine-tuning, Task 4b

| Value | Source |
|---|---|
| Base model Qwen/Qwen2.5-1.5B-Instruct | TL `base_model`; AC `base_model_name_or_path` |
| 18 training examples | TL `examples: 18`; NB cell 60 output `dataset size 18 = GOOD count 18` |
| All 18 prompts middle-truncated; sequence length 2048/2048/2048 | NB cell 60 output, `[SFT]` lines |
| GOOD mix: actions buy 17 / sell 5; primary symbol AAPL 9, SPY 3, MSFT 3, META 2, QQQ 1 | NB cell 60 output, `[SFT] GOOD mix` line |
| r=8, alpha=16, dropout 0.05, targets q_proj/v_proj | AC `r`, `lora_alpha`, `lora_dropout`, `target_modules`; NB cell 57 source |
| 3 epochs, lr 2e-4, batch 1 | TL `epochs`, `lr`, `batch_size` |
| max_length 2048 | NB cell 57 source (`max_length=2048`) and cell 60 output |
| 1,089,536 trainable params of 1,544,803,840 (0.0705%) | NB cell 60 output, `trainable params:` line |
| Epoch losses 0.6288 → 0.3626 → 0.2562 | NB cell 60 output `Epoch k/3 \| Avg Loss`; TL `epoch_losses` (0.62885, 0.36264, 0.25615) |
| Completion-only SFT used tools on 40% of validation days vs 100% for base (reason for tool-call supervision) | NB cell 58 note only. The underlying validation file it cites is not part of the submission, so this figure is **not independently verified** and is only mentioned qualitatively in the README. |

## Improvements (before/after)

| Value | Source |
|---|---|
| Improvement 3: Oct 10 2026 decision, original tool returned bars 2026-11-02..2026-11-06 (5 of 5 after the decision day); wrapper returned 2026-10-05..2026-10-09 (0 of 5) | NB cell 41 output, `BEFORE` / `AFTER` lines |
| Improvement 2 (3 dates): nudges 4 → 1, parse failures 4 → 0, executable days 2 → 3, tool days 3 → 3, fallbacks 0 → 0 | NB cell 39 output, summary lines |
| Earlier local runs went the other way | NB cell 40 note (not re-verifiable from saved outputs) |
| Exposure overshoot example $7,100 under v3.2 accounting | NB cell 65 note (unit test not included); reproduced in spirit by `tests/test_risk_guards.py::test_exposure_rechecked_per_buy_prevents_overshoot` with different numbers |

## Configuration values quoted in docs

| Value | Source |
|---|---|
| 120 s between loops, 80 loops per day | NB cell 9 `LOOP_SECONDS = 120`; LOG header `Iterations: 80`, `Interval: 120s` |
| Memory top-k 2, reflection delay 20 loops | NB cell 9 `MEMORY_TOP_K = 2`, `REFLECTION_DELAY_LOOPS = 20` |
| 5 focus symbols per loop | NB cell 9 `LIVE_FOCUS_SYMBOLS = 5` |
| Max 4 tool calls, 6 turns, greedy decoding, 512 new tokens | NB cell 27 source (`MAX_TOOL_CALLS = 4`, `max_turns: int = 6`, `GEN_SAMPLING = False` in cell 9, `max_new_tokens: int = 512`) |
| Alpha Vantage budget 20 calls/day | NB cell 9 `AV_DAILY_BUDGET = 20` |
