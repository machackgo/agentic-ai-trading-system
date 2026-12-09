# Attribution: course framework vs. student work vs. third parties

This project was built for WPI CS554 (Natural Language Processing), Fall 2026,
Assignment 2. The assignment came as a Colab notebook framework written by the
course staff. Students filled in TODO functions and could extend the design.
Course material is **not** redistributed in this repository. Only code I wrote
is included, and where my code sat inside a course-written function signature,
only my function body is reproduced, with a short docstring of my own.

## Cell map of the submitted notebook

Cell numbers are 0-based indices in the `.ipynb` file.

| Cell(s) | Content | Author | In this repo |
|---|---|---|---|
| 0–2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 35, 37, 43, 44, 46, 48, 50, 51, 54, 56, 59, 63, 66, 68, 70 | Assignment text, task descriptions, grading criteria | course | no |
| 3, 5, 7 | Installs, imports, Drive mount | course (minor student edits to installs) | no |
| 9 | Configuration, API keys, 100-stock universe | course; student block of safety/agent options (`[Student]`, `[v3.2]` lines) | student block only → `notebook_code/trading_loop_guards.py` |
| 11 | JSON extraction utilities ("DO NOT MODIFY") | course | no |
| 13, 15 | Model loading ("DO NOT MODIFY") and model test | course | no |
| 17 | Alpaca trading infrastructure ("DO NOT MODIFY") | course | no |
| 19 | News retrieval | course docstring/TODO and cache-path helper; **student** function body and `_session_close_utc` | `notebook_code/news_retrieval.py` |
| 21 | News tests | course | no |
| 23 | Tool registry and dispatcher | course | no |
| 25 | Optional `find_whitelist` stub | course (left as stub) | no |
| 27 | Agent decision engine | course TODO docstring, course system prompt and stub message; **student** helpers, improved prompt and loop | `notebook_code/agent_decision_engine.py` (course prompt omitted) |
| 29 | Training data collector | course class; **student** additions to `log()` and `auto_label()` | `notebook_code/labeling.py` (additions only) |
| 31 | Backtester (`SimulatedPortfolio`, `run_backtest`) | course | no |
| 33, 38, 49 | Smoke tests / task tests | course | no |
| 36 | Task 2 tools | course docstrings, original `get_price_history`, Optional C template, registrations; **student** shared helpers, dated wrapper, tool bodies, `search_market_news` body, `get_market_snapshot`, `get_extra_context` body | `notebook_code/market_tools.py` |
| 39, 40 | Improvement 2 experiment and note | **student** | `notebook_code/agent_decision_engine.py` (`_improvement2_demo`) |
| 41, 42 | Improvement 3 demo and note | **student** | `notebook_code/market_tools.py` (`_improvement3_demo`) |
| 45 | `TradingMemory` | course skeleton, docstrings, `_save()`; **student** method bodies | `notebook_code/memory_and_reflection.py` |
| 47 | `reflect_on_trade` | course signature/docstring; **student** body | `notebook_code/memory_and_reflection.py` |
| 52, 55 | 4a run cell, SFT data inspection | course | no |
| 53 | Improvement 1 note | **student** | described in docs |
| 57 | `prepare_sft_dataset`, `get_lora_model`, `train_sft` | course signatures/docstrings/hyper-parameters; **student** bodies | `notebook_code/sft_training.py` |
| 58, 62 | 4b/4c notes | **student** | described in docs |
| 60 | 4c pipeline cell | course | no |
| 61 | Exact 4c comparison | **student** | `notebook_code/sft_training.py` (`_exact_4c_comparison`) |
| 64 | Task 5 trading loop | course signature, docstring and step TODO comments; **student** helpers and loop body | `notebook_code/trading_loop_guards.py` (course TODO comments replaced by my step labels) |
| 65 | Safeguards note | **student** | described in docs |
| 67 | Run cell (adapter loading, log tee) | mixed; not clearly marked | no |
| 69 | Memory inspection | course | no |

### Judgment calls

- Unmarked helpers at the top of cell 64 (`_market_open`, `_open_order_symbols`,
  `_pick_symbols`, `_kill_switch_on`, `_orders_today`) and unmarked helpers in
  cell 27 (`_iter_json_values`, `_extract_decisions`, `_normalize_tool_args`, ...)
  are treated as student code: both cells were TODO cells, and the submitted
  report lists them as my changes.
- The course system prompt in cell 27 was kept in the notebook for the
  "legacy" comparison setting. It is not reproduced here.
- Cell 67 (run cell) contains student edits but no markers; it is left out.

## What `trading_agent/` is

`trading_agent/` is a new, small re-implementation of my own logic (guards,
labelling rule, as-of-date indicators, BM25 memory) written for this
repository so it can be tested without the course framework. It contains no
course code. The baseline labelling rule in `labeling.portfolio_pnl_label` is a
one-line restatement of the course rule so the two can be compared.

## Third-party components

| Component | Use | License / terms |
|---|---|---|
| Qwen2.5-1.5B-Instruct (Alibaba Qwen team) | base LLM | Apache-2.0 |
| Hugging Face Transformers, PEFT, Accelerate, TRL, Datasets | model loading, LoRA, training utilities | Apache-2.0 |
| PyTorch | training/inference | BSD-style |
| rank_bm25 | BM25 retrieval | Apache-2.0 |
| yfinance | historical daily bars | Apache-2.0; data subject to Yahoo terms |
| alpaca-py, Alpaca paper trading and market-data APIs | paper broker, news, IEX bars | Alpaca terms of service |
| Alpha Vantage API | live RSI and quotes (free tier) | Alpha Vantage terms of service |
| News articles (via Alpaca, e.g. Benzinga) | model context | third-party content, **not included** |

The adapter weights are not committed. No raw news text, logs, order IDs or
account identifiers are included.

## Interface lines and verification

The assignment fixed the names and signatures of the functions students had to implement (for example
`llm_agent_decide(...)`, `TradingMemory.get_memories(...)`, `run_trading_loop(...)`), so those signature lines, and a few
one-line hints from the TODO text, appear in `notebook_code/` as the course wrote them. A line-by-line comparison with the
original course notebook found about 30 such short lines and no course function bodies, prompts or infrastructure.
Helpers without a `[Student]` marker (`_market_open`, `_open_order_symbols`, `_pick_symbols`, `_kill_switch_on`,
`_orders_today`, `_iter_json_values`, `_canonical_completion`, ...) do not exist in the original course notebook.

## AI assistance

The original implementation and this repository were developed with substantial help from Claude Code (Anthropic). The author reviewed the work and ran every experiment.
