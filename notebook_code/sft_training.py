"""Task 4b SFT dataset construction and LoRA training; 4c exact comparison.

Student-authored code extracted from the CS554 Assignment 2 notebook
(cells: 57, 61).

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

Hyper-parameters (r=8, alpha=16, q_proj/v_proj, dropout 0.05, 3 epochs, lr 2e-4,
batch 1, max_length 2048) were set by the course template; the dataset
construction, tool-call supervision and training loop details are mine.
"""

def prepare_sft_dataset(collector, tok, max_length=2048,
                        supervise_tool_calls=True):
    """GOOD episodes -> {input_ids, attention_mask, labels}; supervises tool-call turns
    and the final JSON, masks everything else with -100. (docstring rewritten)"""
    # [Student implementation]
    # Differences from the TODO recipe (explained in the report):
    #  - ids = prompt_ids + completion_ids + EOS, tokenised separately, so the
    #    prompt/completion boundary is exact and the model learns to stop.
    #  - prompts longer than the budget are truncated in the MIDDLE (keep the
    #    system prompt head and the latest tool results), never the completion.
    #    With padding="max_length" + right truncation, a 3k-token conversation
    #    would lose its whole completion -> every label -100 -> NaN/zero loss.
    #  - no padding here (batch_size=1); train_sft pads per batch if needed.
    #  - [Post-test engineering revision, owner decision 2026-11-04]
    #    supervise_tool_calls=True also trains on the assistant's own tool-call
    #    turns (<tool_call>...</tool_call>) inside the conversation, not only on
    #    the final JSON. Tool outputs, system and user turns stay masked (-100).
    #    Reason: completion-only SFT taught the model to answer without calling
    #    tools (validation: tools used on 40% of days); supervising the tool
    #    calls keeps the research behaviour. Conversations are Qwen chat-template
    #    renderings with native tool_call / tool messages (tok.apply_chat_template).
    good = collector.get_labeled("good")
    if not good:
        raise ValueError("No 'good' labeled data found")
    eos = tok.eos_token_id

    # [Student] report the GOOD mix (no balancing: dataset size = GOOD count)
    def _mix(entries):
        acts, syms = {}, {}
        for e in entries:
            for d in json.loads(e["completion"]):
                if d.get("action") in ("buy", "sell"):
                    acts[d["action"]] = acts.get(d["action"], 0) + 1
            first = next((d["symbol"] for d in json.loads(e["completion"])
                          if d.get("action") in ("buy", "sell")), "none")
            syms[first] = syms.get(first, 0) + 1
        return acts, dict(sorted(syms.items(), key=lambda kv: -kv[1]))
    acts, syms = _mix(good)
    print(f"  [SFT] GOOD mix: actions {acts} | primary symbol {syms}")
    n_good_total = len(good)

    data = {"input_ids": [], "attention_mask": [], "labels": []}
    seen, n_trunc, n_drop, p_lens, c_lens, n_tc = set(), 0, 0, [], [], []
    for entry in good:
        key = (entry["prompt"], entry["completion"])
        if key in seen:
            n_drop += 1
            continue
        seen.add(key)
        prompt = entry["prompt"]
        if entry.get("messages") and getattr(tok, "chat_template", None):
            # re-render from the saved native message trace (same text the model saw)
            rendered = tok.apply_chat_template(entry["messages"], tools=entry.get("tools") or None,
                                               tokenize=False, add_generation_prompt=True)
            if rendered != prompt:
                print("  [SFT] note: re-rendered conversation differs from the logged prompt; using the logged prompt")
        spans = []
        if supervise_tool_calls:
            START, END = "<|im_start|>assistant\n", "<|im_end|>"
            k = 0
            while True:
                a0 = prompt.find(START, k)
                if a0 == -1:
                    break
                b0 = prompt.find(END, a0)
                if b0 == -1:
                    break
                turn = prompt[a0 + len(START):b0]
                ok_call = turn.startswith("<tool_call>") and turn.rstrip().endswith("</tool_call>")
                if ok_call:
                    try:
                        json.loads(turn.strip()[len("<tool_call>"):-len("</tool_call>")])
                    except ValueError:
                        ok_call = False             # malformed call that was answered with a nudge
                if ok_call:
                    # canonical tool-call turns only; nudged/invalid answers stay masked
                    spans.append((a0 + len(START), b0 + len(END)))
                k = b0
        try:
            enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=bool(spans))
        except Exception:                               # slow tokenizer: completion-only fallback
            enc, spans = tok(prompt, add_special_tokens=False), []
        p_ids = enc["input_ids"]
        if spans:
            p_lab = [t if any(a <= o[0] < b for a, b in spans) else -100
                     for t, o in zip(p_ids, enc["offset_mapping"])]
        else:
            p_lab = [-100] * len(p_ids)
        c_ids = tok(entry["completion"], add_special_tokens=False)["input_ids"] + [eos]
        if len(c_ids) >= max_length // 2:
            n_drop += 1
            print(f"  [SFT] dropped one example: completion has {len(c_ids)} tokens")
            continue
        budget = max_length - len(c_ids)
        if len(p_ids) > budget:
            n_trunc += 1
            head = budget // 4
            p_ids = p_ids[:head] + p_ids[-(budget - head):]
            p_lab = p_lab[:head] + p_lab[-(budget - head):]
        ids = p_ids + c_ids
        data["input_ids"].append(ids)
        data["attention_mask"].append([1] * len(ids))
        data["labels"].append(p_lab + c_ids)
        assert sum(1 for x in data["labels"][-1] if x != -100) >= 1 and ids[-1] == eos
        n_tc.append(sum(1 for x in p_lab if x != -100))
        p_lens.append(len(p_ids)); c_lens.append(len(c_ids))
    if not data["input_ids"]:
        raise ValueError("No usable 'good' examples after filtering")
    n_ds = len(data["input_ids"])
    if n_ds == n_good_total:
        print(f"  [SFT] dataset size {n_ds} = GOOD count {n_good_total} "
              f"({n_trunc} long prompts middle-truncated, completions kept whole)")
    else:
        print(f"  [SFT] dataset {n_ds} vs GOOD {n_good_total} because: {n_drop} duplicate/too-long "
              f"completion dropped ({n_trunc} long prompts middle-truncated)")
    full = sorted(len(x) for x in data["input_ids"])
    print(f"  [SFT] sequence length min/median/max = {full[0]}/{full[len(full)//2]}/{full[-1]} "
          f"tokens (max_length={max_length})")
    print(f"  [SFT] prompt tokens avg {sum(p_lens)/len(p_lens):.0f} | "
          f"trainable completion tokens avg {sum(c_lens)/len(c_lens):.0f} | "
          f"trainable tool-call tokens avg {sum(n_tc)/max(1, len(n_tc)):.0f} "
          f"({'tool calls supervised' if supervise_tool_calls else 'completion only'})")
    return Dataset.from_dict(data)


def get_lora_model(base_model):
    """Attach a LoRA adapter (course hyper-parameters). (docstring rewritten)"""
    # [Student implementation]
    if hasattr(base_model, "peft_config"):
        # 4c re-run in the same session: remove the old adapter first
        print("  [LoRA] model already has an adapter; unloading it before re-training")
        base_model = base_model.unload()
    config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(base_model, config)
    peft_model.print_trainable_parameters()
    return peft_model


def train_sft(peft_model, dataset, tok, epochs=3, lr=2e-4, batch_size=1):
    """Seeded AdamW loop with grad clipping, non-finite-loss skip, gradient
    checkpointing; saves the adapter and training_log.json. (docstring rewritten)"""
    # [Student implementation]
    import math, random
    device = peft_model.device
    torch.manual_seed(0)
    rng = random.Random(0)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Memory: gradient checkpointing for long conversations (KV cache off while training)
    use_cache = getattr(peft_model.config, "use_cache", True)
    try:
        peft_model.config.use_cache = False
        peft_model.gradient_checkpointing_enable()
        peft_model.enable_input_require_grads()
    except Exception as e:
        print(f"  [SFT] gradient checkpointing not enabled: {e}")

    peft_model.train()
    order = list(range(len(dataset)))
    history = []
    for epoch in range(epochs):
        rng.shuffle(order)
        total_loss, n_steps, n_skipped = 0.0, 0, 0
        for i in range(0, len(order), batch_size):
            rows = [dataset[j] for j in order[i:i + batch_size]]
            L = max(len(r["input_ids"]) for r in rows)
            ids = [r["input_ids"] + [pad_id] * (L - len(r["input_ids"])) for r in rows]
            att = [r["attention_mask"] + [0] * (L - len(r["attention_mask"])) for r in rows]
            lab = [r["labels"] + [-100] * (L - len(r["labels"])) for r in rows]
            input_ids = torch.tensor(ids).to(device)
            attention_mask = torch.tensor(att).to(device)
            labels = torch.tensor(lab).to(device)

            outputs = peft_model(input_ids=input_ids,
                                 attention_mask=attention_mask,
                                 labels=labels)
            loss = outputs.loss
            if not torch.isfinite(loss):
                n_skipped += 1
                optimizer.zero_grad()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            n_steps += 1
            del outputs, loss
            if str(device).startswith("mps"):
                torch.mps.empty_cache()

        avg_loss = total_loss / max(1, n_steps)
        history.append(avg_loss)
        extra = f" | skipped {n_skipped} non-finite steps" if n_skipped else ""
        print(f"Epoch {epoch+1}/{epochs} | Avg Loss: {avg_loss:.4f}{extra}")
        if n_steps == 0 or not math.isfinite(avg_loss):
            print("  [SFT] WARNING: no valid training step in this epoch")

    try:
        peft_model.gradient_checkpointing_disable()
    except Exception:
        pass
    peft_model.config.use_cache = use_cache

    save_dir = os.path.join(CACHE_DIR, "lora_adapter")
    peft_model.save_pretrained(save_dir)
    try:
        with open(os.path.join(save_dir, "training_log.json"), "w") as f:
            json.dump({"examples": len(dataset), "epochs": epochs, "lr": lr,
                       "batch_size": batch_size, "epoch_losses": history,
                       "base_model": MODEL_NAME, "saved_unix": int(time.time())}, f, indent=2)
    except Exception:
        pass
    print(f"LoRA adapter saved to {save_dir}")

    peft_model.eval()
    return history


# ---------------------------------------------------------------------------
# Cell 61 (student cell): unrounded base-vs-LoRA comparison for Task 4c.
# ---------------------------------------------------------------------------
def _exact_4c_comparison(base_results, ft_results):
    try:
        _b, _f = base_results, ft_results
        _d_eq = _f["final_equity"] - _b["final_equity"]
        print(f"Base final equity:        ${_b['final_equity']:,.2f}  (return {_b['total_return']:+.6f}%)")
        print(f"Fine-tuned final equity:  ${_f['final_equity']:,.2f}  (return {_f['total_return']:+.6f}%)")
        print(f"Difference (FT - base):   ${_d_eq:+,.2f}  ({_f['total_return'] - _b['total_return']:+.6f} percentage points)")
        print(f"Trades: base {len(_b['trades'])} | fine-tuned {len(_f['trades'])}")
        if abs(_d_eq) < 100:
            print("Reading: the difference is below $100 on $100,000 (< 0.1%); we treat it as NO meaningful "
                  "difference. (The provided message above uses a strict diff > 0 test.)")
        else:
            print("Reading: a difference above $100, but on 20 in-sample days (see the note below) it is not "
                  "evidence that fine-tuning generalises.")
        print("Caveat: these 20 days are inside the 4a training window (in-sample).")
    except NameError:
        print("4c comparison not available (4c was skipped in this session).")
