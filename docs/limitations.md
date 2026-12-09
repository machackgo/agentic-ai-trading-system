# Limitations

Plain list of what this project does **not** show, and where it was weak.

## Results

- **The agent lost money in every setting evaluated.** 4a backtest −0.22%;
  4c base −0.19457% and LoRA −0.04197%; live paper week −0.03192%.
- **Paper trading only.** Alpaca's paper API simulates fills. Real fills,
  slippage and fees would differ.
- **Fills not reconciled.** "Orders sent" (42) counts submissions. The status
  logged ~2 s after each submission was not final for 4 orders (2 partially
  filled, 2 new), and no Alpaca account statement was reconciled against the
  logs.
- **Three live days.** 240 loops over three sessions is far too little to
  estimate anything about returns.
- **In-sample model comparison.** The 4c dates are inside the 4a window whose
  outcomes produced the training labels. LoRA also traded much less (5 vs 13
  trades), which alone can change returns. There was a single run per arm.

## Model behaviour

- **High guard-override rate.** 201 guard overrides against 243 BUY/SELL
  proposals in the live week. On Nov 11, 74 of 78 overrides were the
  contradictory-evidence guard (reasons that misquoted indicators or argued the
  opposite direction). On Nov 12–13 most overrides were the 20-orders-per-run
  cap and repeated orders for the same symbol.
- **Small-model output failures.** In the live logs the agent needed a
  validation retry because the model proposed selling a stock it did not hold
  in 9 / 10 / 50 loops (Nov 11 / 12 / 13), and fell back to all-HOLD after
  unusable output in 2 / 0 / 1 loops. Before a prompt fix on Nov 6, reasons were
  sometimes copies of the tool calls (notebook cell 40 note). The agent relies on
  retries and guards to handle this.
- **Grounding check is keyword-based.** It catches misquoted RSI/MACD values and
  wrong directions, but it cannot judge whether a news-based argument is sound.
- **Repetitive proposals.** The model often proposed the same trade loop after
  loop (caught by the duplicate-order guard).

## Training data

- **18 training examples.** Only GOOD episodes from one 60-day backtest were
  used. The mix is skewed (9 of 18 primarily AAPL; 17 buys vs 5 sells).
- **All examples truncated.** Every conversation was longer than the 2,048-token
  limit and was cut in the middle; supervised tokens were kept.
- **Noisy labels.** A one-day price move decides GOOD/BAD. A profitable day can
  be luck, and a good decision can lose money over one day.
- **No validation split in the submitted run.** The reported losses are training
  losses.
- The reason for supervising tool-call turns (completion-only SFT reduced tool
  use) comes from an earlier local study that is not part of this repository.

## Data and tools

- Alpha Vantage's free tier (25 calls/day) limits live indicators; when the
  budget is used, values are computed locally from daily bars.
- News has no sentiment score; the model reads headlines and summaries itself.
- Backtests use daily closes; intraday timing of live decisions is not modelled.
- On Nov 11 the first run started without the Task 2 tools loaded and was
  restarted after one loop (no orders were sent in that run).

## Live reflections

- Reflections are written 20 loops (~40+ minutes) after a filled order, using
  that trade's own mark-to-market change. That is a very short horizon, and a
  written lesson is not a validated label. Live episodes were not relabelled
  or used for further training.

## Reproducibility

- The full agent needs the course framework notebook, which is not included.
- The LoRA weights, raw logs and news text are not included.
- Live results depend on market data on those specific days and cannot be
  re-run.
