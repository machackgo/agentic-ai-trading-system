# Agentic AI Trading System (LLM paper-trading agent)

A tool-using LLM agent that researches stocks, proposes trades as JSON, and passes every proposal through a deterministic risk layer before anything reaches a broker. It uses **Qwen2.5-1.5B-Instruct** with a small **LoRA adapter**, multi-turn tool calls for prices, indicators and news, and a **BM25 reflection memory** that stores short lessons from past trades. It was built for a graduate NLP course (WPI CS554, Fall 2026, Assignment 2) on top of a course-provided notebook framework, and it ran for three live market days against an Alpaca **paper** account.

> **Paper trading only. No real money was used at any point.**
> All "live" results come from Alpaca's paper-trading API, which simulates a broker. The historical numbers come from a simulated backtester. The agent lost money in every setting I evaluated, and nothing here is investment advice.

---

## Key results

| Setting | What it is | Result | Source |
|---|---|---|---|
| Live paper week, Nov 11–13 2026 | 3 market days × 80 loops, Alpaca **paper** account | $100,000.00 → **$99,968.08** (−$31.92, −0.03192%) | daily logs |
| Orders sent (paper) | 2 / 20 / 20 per day | **42 orders** sent; fills not reconciled with a broker statement | daily logs |
| Guard overrides | Proposals changed or blocked by the risk layer | **201** overrides vs 243 model BUY/SELL proposals | daily logs |
| Dry run, Nov 17 2026 | Owner authorization expired, so no orders | 80 loops, **0 orders** (not counted as paper trading) | daily log |
| Historical backtest (4a) | Base model, Aug 14 – Nov 6 2026, simulated | $100,000 → **$99,778.65** (−0.22%), 46 simulated trades | notebook cell 52 |
| Base vs LoRA (4c), **in-sample** | Same 20 dates, Oct 12 – Nov 6 2026, simulated | base **−0.19457%** (13 trades) vs LoRA **−0.04197%** (5 trades) | notebook cells 60–61 |
| Labelling rule (Improvement 1) | 39 backtest episodes | portfolio rule 22 GOOD / 17 BAD → decision-level rule 18 GOOD / 21 BAD; 8 disagree | notebook cell 52 |
| Date-safe tools (Improvement 3) | History requested for an Oct 10 decision | original tool: 5/5 bars from the future → wrapper: 0/5 | notebook cell 41 |

How to read these numbers:

- The 4c comparison uses dates **inside** the window that produced the training labels. LoRA lost less than the base model on those dates, but both lost money, and this says nothing about unseen dates.
- On the live days most model proposals were blocked. On Nov 11, 74 of the 78 overrides came from the contradictory-evidence guard (the stated reason misquoted the indicator values or cited only opposite-direction evidence). On Nov 12–13 most overrides came from the 20-orders-per-run cap (43 and 48) and duplicate-order checks (10 and 14).
- The −0.03% live result is one short paper session. It is not evidence of skill.

Every number above, with its exact source, is listed in [docs/RESULTS_PROVENANCE.md](docs/RESULTS_PROVENANCE.md).

---

## Architecture

```mermaid
flowchart TD
    A["Account state<br/>(Alpaca paper: cash, equity, positions)"] --> B["Market + news tools<br/>quotes, dated price history, RSI(14), MACD(12,26,9),<br/>Alpaca news, market-wide news"]
    B --> C["Reflection memory<br/>BM25 top-2 past lessons"]
    C --> D["Qwen2.5-1.5B-Instruct + LoRA<br/>multi-turn tool calls (max 4), Qwen chat template"]
    D -->|tool call| B
    D --> E["JSON decision<br/>[{action, symbol, qty, reason}]"]
    E --> F["Deterministic risk guards<br/>validation, grounding check, caps, duplicates, freshness"]
    F --> G{"Owner authorization gate<br/>+ paper-endpoint check<br/>+ kill switch"}
    G -->|authorized| H["Alpaca PAPER API<br/>market order"]
    G -->|not authorized| I["Dry run<br/>(nothing sent)"]
    H --> J["Logs + pending reflections"]
    I --> J
    J -->|after 20 loops, filled orders only| K["LLM reflection<br/>stored in memory"]
    K --> C
```

### Decision pipeline (one loop, every 120 s)

1. **State.** Read cash, equity, positions and the market clock from the paper account.
2. **Context.** Pick 5 focus symbols (held positions first, then the most-mentioned tradeable tickers in market news). Fetch cached Alpaca news and the Task 2 indicators for them.
3. **Reflections.** For trades placed 20+ loops ago, check with the broker that the order filled, then ask the model for a one-sentence lesson and store it.
4. **Memory.** Build a short situation string (symbols, holdings, RSI/MACD lines, headlines) and retrieve the 2 most similar past lessons with BM25.
5. **Agent.** The model must call at least one tool before deciding. It can make up to 4 tool calls, then must output a JSON array with a `reason` that quotes the tool values. Malformed output, non-executable trades and reasons that contradict the real indicator values each get **one** retry with a specific correction message.
6. **Guards.** Portfolio feasibility, the contradictory-evidence guard, then the per-order pre-flight checks below. Every change is logged as a `[GUARD]` line.
7. **Execution.** Only if the owner authorization covers today and the client is the paper endpoint. Otherwise the decision is logged as a dry run.

### Tools available to the model

| Tool | What it returns | Look-ahead protection |
|---|---|---|
| `get_news` | Alpaca news headlines + summaries for up to 10 tickers, cached by date | historical calls end at that day's 16:00 ET close |
| `get_price_history` | Daily OHLCV rows (5d/1mo/3mo...) | dated wrapper returns only bars ≤ decision date |
| `get_rsi` | RSI(14) + plain-text band ("NEUTRAL 40–60" etc.) | Alpha Vantage live; Wilder RSI from bars ≤ date in backtests |
| `get_macd` | MACD, signal, histogram, trend, fresh crossover | computed from bars ≤ date (Alpha Vantage MACD is premium-only) |
| `get_global_quote` | Last price, change, volume | Alpha Vantage live; last bar ≤ date in backtests |
| `search_market_news` | Most-mentioned tickers + headlines market-wide, keyword filter | same close-time cutoff as `get_news` |

The model cannot choose the date argument: the agent strips any date the model passes and pins the decision date itself. A one-line-per-symbol market snapshot (close, 1d/5d change, RSI band, MACD direction) is also placed in the first user message.

### Risk guards

| Guard | Limit / behaviour | Where it acts |
|---|---|---|
| Shares per order | ≤ 50 | pre-flight |
| Notional per order | ≤ $1,000 | pre-flight |
| Gross exposure | ≤ $5,000 (positions + unfilled BUY orders, re-read from the broker before every BUY) | pre-flight |
| Orders | ≤ 20 per run and ≤ 20 per day (account order history; unknown count → no orders) | per loop |
| Cash-only buys | BUY quantity clipped to 98% of cash; no margin | validation |
| Holdings-only sells | SELL of a symbol not held → HOLD; quantity clipped to holding; no shorts | validation + pre-flight |
| Daily loss halt | Stop orders for the run if equity < 95% of last close equity | per loop |
| Error halt | Stop orders after 3 consecutive submit errors; failed orders are never retried | execution |
| Duplicates / open orders | Same symbol and side within 3 loops, or any open order for the symbol → not sent | pre-flight |
| Stale or unknown price | Needs a price bar dated today | pre-flight |
| Market hours | Market closed → not sent | pre-flight |
| Contradictory evidence | Reason misquotes RSI/MACD or cites only opposite-direction evidence → HOLD | agent |
| Kill switch | A `KILL_SWITCH` file in the Drive cache folder stops the loop before the next order | start + every loop |
| Paper-endpoint check | Client base URL must be exactly the Alpaca paper URL, else dry run | start |
| Adapter check (fail closed) | LoRA weights in memory must match the saved adapter file (SHA-256 logged); no fallback to the base model | start |
| Owner authorization window | `STAGE2 <date>` / `STAGE3 <start> <end>` (≤ 7 days) in a Colab Secret; missing or outside window → dry run | start |

These guards stop invalid or unsafe orders. They do not make the model's decisions correct.

---

## Fine-tuning (Task 4b)

- **Data:** a 60-trading-day historical backtest with the base model (Aug 14 – Nov 6 2026) produced 39 labelled episodes. Only the **18 GOOD** episodes under my decision-level rule were used, one example each.
- **Labels (Improvement 1):** GOOD only if the next-day P&L of *that day's own trades* is positive **and** the reasons are grounded in the real indicator values. The course's original rule used the whole portfolio's next-day P&L, which mostly reflects positions bought on earlier days.
- **What is supervised:** the assistant's own tool-call turns **and** the final JSON decision. System, user and tool-result tokens are masked (−100). In an earlier local study (described in the notebook, not included here), supervising only the final JSON had taught the model to skip tool calls.
- **Setup:** Qwen/Qwen2.5-1.5B-Instruct, LoRA r=8, alpha=16, dropout 0.05, targets `q_proj`/`v_proj` (course settings), 3 epochs, lr 2e-4, batch 1, max length 2,048 tokens (long prompts cut in the middle, supervised tokens kept whole). 1,089,536 trainable parameters (0.0705%).
- **Training loss** (mean per epoch): 0.6288 → 0.3626 → 0.2562. This is training loss on 18 examples, not a validation metric.
- The adapter used in every live run had SHA-256 `03870334…8615`, checked and logged at the start of each run. The weights are not in this repository; they are on Hugging Face (with a model card): [MOHDMUBASHIR/qwen2.5-1.5b-trading-agent-lora](https://huggingface.co/MOHDMUBASHIR/qwen2.5-1.5b-trading-agent-lora).

## Evaluation methodology

| Kind | Broker | Dates | Purpose |
|---|---|---|---|
| Historical backtest (4a) | course simulator, daily closes | Aug 14 – Nov 6 2026 | collect and label training episodes |
| Paired backtest (4c) | course simulator | Oct 12 – Nov 6 2026 (in-sample) | base vs LoRA on identical dates and state |
| Live paper trading | Alpaca **paper** API | Nov 11, 12, 13 2026 | run the full loop with real-time data |
| Dry run | none (no orders) | Nov 17 2026 | loop ran; authorization window had ended |

Details, including why each result is weak evidence, are in [docs/evaluation.md](docs/evaluation.md).

---

## What I built vs. what the course provided

The course provided a Colab notebook framework: model loading, the Alpaca wrapper, the tool registry and dispatcher, JSON helpers, the backtester, the data-collector skeleton, the 100-stock universe, the original prompts, and TODO stubs. I wrote:

- the multi-turn agent loop (`llm_agent_decide`): Qwen chat-template prompting with native tool schemas, robust tool-call and decision parsing, argument repair and date pinning, the evidence-based answer schema, one-shot retries, the grounding check and the contradictory-evidence guard;
- all Task 2 tools with an as-of-date path (Wilder RSI, MACD, dated history and quotes), an Alpha Vantage budget/cache with key redaction, market-wide news (Optional C), and the market snapshot;
- Alpaca news retrieval with a per-request cache and a close-time cutoff;
- the decision-level labelling rule and its comparison with the original rule;
- the BM25 memory retrieval (tokenizer and IDF fallback) and the reflection prompt;
- SFT dataset construction with tool-call supervision, the LoRA training loop, and the exact 4c comparison;
- the whole live loop and safety layer: owner authorization gate, paper-endpoint check, kill switch, adapter verification, per-order guards, exposure accounting, halts, filled-only reflections, and dry-run isolation.

The full cell-by-cell map is in [docs/attribution.md](docs/attribution.md).

## Repository layout

```
.
├── README.md
├── trading_agent/          portable re-implementation (tested here)
│   ├── risk_guards.py      pre-flight guards, halts, authorization, exposure, evidence guard
│   ├── labeling.py         decision-level vs portfolio-P&L labels
│   ├── date_safe.py        as-of-date bars, RSI(14), MACD(12,26,9)
│   └── memory.py           BM25 reflection memory
├── tests/                  pytest suite (62 tests, no network, no GPU)
├── notebook_code/          student code extracted from the notebook (not runnable alone)
├── scripts/
│   └── summarize_live_logs.py
├── results/                aggregate JSON (live week, backtests, adapter training log)
└── docs/                   architecture, evaluation, attribution, provenance, limitations
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

No API keys are needed for the package or the tests. `.env.example` lists the keys the original notebook used (Alpaca paper keys and Alpha Vantage).

## Reproduction: what you can and cannot run

- **Runnable here:** the `trading_agent` package and its tests (guards, labelling, look-ahead-free indicators, BM25 memory), and `scripts/summarize_live_logs.py` on any log in the notebook's format.
- **Not runnable here:** the full agent. It depends on the course framework notebook, which is course material and is not included, plus a GPU, an Alpaca paper account and the LoRA weights (not committed). The code in `notebook_code/` is the exact student code that ran, kept for reading.
- **Not included:** raw trading logs, news text, order IDs, or the notebook. `results/live_week_summary.json` was generated from the private logs by the script above and contains only aggregate counts and equity snapshots.

## Limitations

The short version: high guard-override rate, frequent JSON and reasoning failures from a 1.5B model, only 18 training examples (all truncated to 2,048 tokens), an in-sample base-vs-LoRA comparison, noisy one-day labels, unreconciled fills, and three days of live data. See [docs/limitations.md](docs/limitations.md).

## Attribution

- **Course:** WPI CS554 (NLP), Fall 2026, Assignment 2. The notebook framework, prompts, universe and infrastructure are by the course staff and are not redistributed here.
- **Model:** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0).
- **Libraries and data:** Hugging Face Transformers and PEFT, `rank_bm25`, `yfinance`, the Alpaca paper-trading and market-data APIs (alpaca-py), and Alpha Vantage. News articles are third-party content and are not included.

See [docs/attribution.md](docs/attribution.md) for details.

## AI assistance

This project was developed with substantial help from an AI coding assistant (Claude Code, Anthropic). That covers both the original assignment implementation and this portfolio repository: the extraction, the portable re-implementation, the tests and the documentation. I directed the design, decided all safety settings, authorized every paper-trading stage and ran the live week. All results come from the actual notebook runs and logs, as traced in `docs/RESULTS_PROVENANCE.md`.

## License

MIT (see [LICENSE](LICENSE)), covering only the student-authored code and documentation in this repository. It does not cover the course framework, the model weights or third-party content.
