"""BM25 reflection memory and trade reflections (Task 3).

Student-authored code extracted from the CS554 Assignment 2 notebook
(cells: 45, 47).

NOT RUNNABLE STANDALONE. This code ran inside the course-provided notebook
framework, which is not included in this repository (model loading, the Alpaca
wrapper, the tool registry/dispatcher, JSON utilities, the backtester and the
data collector are course material). Names such as `CACHE_DIR`, `WHITELIST`,
`dispatch_tool`, `register_tool`, `get_state`, `submit_order`, `run_backtest`,
`_parse_tool_call`, `_validate_decisions`, `extract_json_array`,
`_build_tools_prompt` and `SimulatedPortfolio` refer to that framework.
Course-written docstrings, TODO text, prompts and stub code were removed; short
docstrings marked "(docstring rewritten)" are mine. Lines removed on purpose are
marked with "[omitted]" comments.

The course class skeleton, its docstrings and the `_save()` helper are omitted.
"""

class TradingMemory:
    """Situation -> reflection store with BM25 retrieval. (docstring rewritten)"""

    def __init__(self, memory_file: str = "trading_memory.json"):
        if memory_file is None:
            memory_file = os.path.join(CACHE_DIR, "trading_memory.json")

        self.memory_file = memory_file
        self.memories = []
#
        if os.path.exists(self.memory_file):
            try:
                with open(self.memory_file, "r", encoding="utf-8") as f:
                    self.memories = json.load(f)
                print(f"Loaded {len(self.memories)} trading memories")
            except Exception as e:
                print(f"Memory file corrupted, starting fresh: {e}")
                self.memories = []

    # [omitted] _save(): course-provided JSON writer.

    def add_memory(self, situation: str, reflection: str):
        self.memories.append({
            "situation": situation,
            "reflection": reflection,
            "timestamp": int(time.time())
        })

        self._save()

    def get_memories(self, query: str, n_matches: int = 2) -> list:
        """Top-n reflections by BM25 score, with a token-overlap fallback. (docstring rewritten)"""
        # [Student implementation]
        # Tokenizer: lower-case, split on punctuation ("AAPL," -> "aapl"),
        # drop a few stop words. BM25Okapi gives non-positive IDF when a term
        # appears in most documents (always true for a 1-2 entry memory, or when
        # every situation has the same template), so token overlap is the
        # documented fallback when no document scores > 0.
        if not self.memories or n_matches <= 0:
            return []
        import re as _re_mem
        stop = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "at",
                "is", "was", "with", "by", "it", "as", "be", "this", "that"}

        def _tok(text):
            return [t for t in _re_mem.findall(r"[a-z0-9]+", str(text).lower())
                    if t not in stop]

        corpus = [m.get("situation", "") for m in self.memories]
        tokenized_corpus = [_tok(doc) for doc in corpus]
        tokenized_query = _tok(query)
        if not tokenized_query:
            return []
        safe_corpus = [d if d else ["_empty_"] for d in tokenized_corpus]
        scores = BM25Okapi(safe_corpus).get_scores(tokenized_query)
        q = set(tokenized_query)
        overlap = [len(q & set(d)) for d in tokenized_corpus]
        order = sorted(range(len(scores)), key=lambda i: (scores[i], overlap[i]), reverse=True)
        # If no document gets a positive BM25 score (all situations share the
        # same words, so IDF is <= 0), rank by token overlap instead.
        any_positive = any(sc > 0 for sc in scores)
        if not any_positive:
            order = sorted(range(len(scores)), key=lambda i: overlap[i], reverse=True)
        results = []
        for i in order:
            relevant = scores[i] > 0 or (not any_positive and overlap[i] > 0)
            if relevant:
                results.append(self.memories[i]["reflection"])
            if len(results) >= n_matches:
                break
        return results


def reflect_on_trade(tok, model, situation: str, decision: dict,
                     prev_equity: float, curr_equity: float) -> str:
    """Factual outcome prefix + a one-sentence LLM lesson, max 300 chars. (docstring rewritten)"""
    # [Student implementation]
    # The reflection always starts with a fixed, factual prefix (stock, action,
    # quantity, gained/lost, P&L) so it is correct even if the small model's
    # lesson is vague; the LLM adds a one-sentence lesson after it.
    try:
        pnl = curr_equity - prev_equity
        pnl_pct = (pnl / prev_equity) * 100 if prev_equity else 0.0
        action = str(decision.get("action", "hold")).upper()
        symbol = str(decision.get("symbol", "?")).upper()
        qty = decision.get("qty")
        outcome = "GAINED" if pnl > 0 else ("LOST" if pnl < 0 else "BROKE EVEN")
        prefix = (f"{action} {qty if qty else ''} {symbol}".replace("  ", " ")
                  + f" -> {outcome} ${abs(pnl):,.2f} ({pnl_pct:+.2f}%).")

        system = ("You are a trading reflection assistant. Write ONE short sentence (max 25 words) "
                  "with a concrete lesson for future trades of this stock. Do not repeat the numbers.")
        user = (f"Decision: {json.dumps({k: decision.get(k) for k in ('action', 'symbol', 'qty', 'reason')})}\n"
                f"Outcome: the portfolio {outcome.lower()} ${abs(pnl):,.2f} ({pnl_pct:+.2f}%) afterwards.\n"
                f"Situation when deciding: {str(situation)[:600]}\n"
                "Lesson:")
        if getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n"
        inputs = tok(prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=100, do_sample=False,
                                 eos_token_id=tok.eos_token_id,
                                 pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        lesson = tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        lesson = lesson.split("<|")[0].replace("\n", " ").strip()
        if lesson.lower().startswith("lesson:"):
            lesson = lesson[7:].strip()
        if not lesson:
            lesson = "Review the evidence used before repeating this trade."
        return f"{prefix} Lesson: {lesson}"[:300]
    except Exception as e:
        print(f"  [Reflection] failed: {type(e).__name__}: {e}")
        return "No reflection generated."
