# Architecture

This describes the agent as it ran in the notebook (Google Colab). File references point to
`notebook_code/` (the code that ran) and `trading_agent/` (the tested
re-implementation).

## Components

| Component | Notebook cell | Code in this repo |
|---|---|---|
| Configuration and safety switches | 9 (student block) | `notebook_code/trading_loop_guards.py` (top) |
| News retrieval + cache | 19 | `notebook_code/news_retrieval.py` |
| Agent decision loop | 27 | `notebook_code/agent_decision_engine.py` |
| Labelling additions | 29 | `notebook_code/labeling.py`, `trading_agent/labeling.py` |
| Market tools (as-of-date) | 36 | `notebook_code/market_tools.py`, `trading_agent/date_safe.py` |
| BM25 memory + reflections | 45, 47 | `notebook_code/memory_and_reflection.py`, `trading_agent/memory.py` |
| SFT dataset + LoRA training | 57 | `notebook_code/sft_training.py` |
| Live loop + guards | 64 | `notebook_code/trading_loop_guards.py`, `trading_agent/risk_guards.py` |

## The agent loop (`llm_agent_decide`)

1. **Prompt.** With `PROMPT_FORMAT="chatml"` (the configured default), the system prompt and messages are rendered with Qwen's chat template
   and the registered tools are passed as native JSON tool schemas; tool results
   use the `tool` role. The first user message holds the decision date, a compact
   account state, the universe, a one-line-per-symbol market snapshot, extra tool
   context and up to 2 retrieved reflections. (`"legacy"` reproduces the course
   prompt for the Improvement 2 comparison.)
2. **Generation.** Greedy decoding (`repetition_penalty=1.05`), up to 512 new
   tokens, stopping at `</tool_call>`. At most 6 turns and 4 tool calls.
3. **Tool calls.** Parsed with the course parser first, then a tolerant parser
   (missing closing tag, fenced JSON, bare `{"name", "arguments"}`). Arguments are
   repaired (`ticker`→`symbol`, list→first symbol, unknown keys dropped), any
   model-supplied date is removed and the decision date is pinned. Repeated
   identical calls return the cached result with a note.
4. **Decision.** The final answer must be a JSON array of
   `{action, symbol, qty, reason}`. One retry each is allowed for: no tool used,
   missing/tool-copy reasons, non-executable trades (with the holdings listed),
   and reasons that contradict the indicator values (with the real RSI/MACD).
5. **Guards inside the agent.** Portfolio feasibility (one decision per symbol,
   sells limited to holdings, buys limited to cash), then the grounding check
   and contradictory-evidence guard. Every change is recorded as a guard event.

## Grounding check

For each BUY/SELL reason the agent recomputes RSI(14) and MACD(12,26,9) from
bars dated on or before the decision date and flags:

- "overbought" when RSI < 70, "oversold" when RSI > 30 (after removing hedged
  phrases such as "approaching overbought, not overbought");
- a quoted RSI more than 3 points off; quoted MACD/signal/histogram values off by
  more than max(0.02, 2%), or with the wrong sign;
- "MACD bullish" with a negative histogram (and the reverse);
- a BUY whose reason only cites bearish words, or a SELL that only cites
  bullish words.

After the one correction retry, a still-flagged BUY/SELL becomes HOLD with
reason `contradictory_evidence`. The labelling rule also uses these flags.

## Live loop (`run_trading_loop`)

Start of run: adapter verification (fail closed), kill-switch check,
paper-endpoint check, owner authorization window. If orders are not enabled,
the run is a dry run and its reflections go to separate `*_DRYRUN` files so
hypothetical outcomes never enter the real memory.

Each loop (120 s apart, 80 loops per day): account state and market clock →
news → Task 2 tool context → due reflections (only for orders the broker
reports as filled; the outcome is computed from that trade's own price change)
→ BM25 retrieval of 2 lessons → agent decision → episode logging → pre-flight
guards and paper market orders. The run ends with counts of proposals, guard
overrides by reason, and orders sent.

## Memory

Each memory entry is `{situation, reflection, timestamp}`. The situation string
is built from the focus symbols, current holdings, RSI/MACD lines and headlines.
Reflections start with a fixed factual prefix (e.g. `BUY 5 AAPL -> GAINED
$150.00 (+0.15%).`) followed by a one-sentence lesson from the model, capped at
300 characters. Retrieval is BM25 over the situation text with a token-overlap
fallback when BM25 IDF is not positive (small or repetitive memories).
