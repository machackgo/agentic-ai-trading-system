"""BM25 reflection memory.

Re-implementation of the retrieval logic in the notebook's
``TradingMemory.get_memories`` (cell 45). The notebook version is what ran in
the live loop (Step 5 retrieved the top 2 reflections each loop).

Design points carried over from the notebook:

* tokenizer: lower-case, split on non-alphanumerics ("AAPL," -> "aapl"),
  drop a short stop-word list;
* rank by BM25 score (ties broken by token overlap) and keep only results
  with score > 0;
* BM25Okapi gives non-positive IDF when a term appears in most documents
  (always true for a 1-2 entry memory, or when every situation follows the
  same template). If no document scores > 0, rank by token overlap instead
  and keep documents with overlap > 0.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import List, Optional

from rank_bm25 import BM25Okapi

STOP_WORDS = frozenset({"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "at",
                        "is", "was", "with", "by", "it", "as", "be", "this", "that"})


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if t not in STOP_WORDS]


class ReflectionMemory:
    """Situation -> reflection store with BM25 retrieval and optional JSON file."""

    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.memories: List[dict] = []
        if path and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                self.memories = loaded if isinstance(loaded, list) else []
            except (OSError, ValueError):
                self.memories = []

    def __len__(self) -> int:
        return len(self.memories)

    def add(self, situation: str, reflection: str, timestamp: Optional[int] = None) -> None:
        self.memories.append({"situation": situation, "reflection": reflection,
                              "timestamp": int(time.time()) if timestamp is None else int(timestamp)})
        self.save()

    def save(self) -> None:
        if not self.path:
            return
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.memories, f, ensure_ascii=False, indent=2)

    def retrieve(self, query: str, k: int = 2) -> List[str]:
        """Return up to ``k`` reflections whose situations best match ``query``."""
        if not self.memories or k <= 0:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        docs = [tokenize(m.get("situation", "")) for m in self.memories]
        safe_docs = [d if d else ["_empty_"] for d in docs]
        scores = BM25Okapi(safe_docs).get_scores(q_tokens)
        q = set(q_tokens)
        overlap = [len(q & set(d)) for d in docs]
        any_positive = any(s > 0 for s in scores)
        if any_positive:
            order = sorted(range(len(scores)), key=lambda i: (scores[i], overlap[i]), reverse=True)
        else:
            order = sorted(range(len(scores)), key=lambda i: overlap[i], reverse=True)
        out: List[str] = []
        for i in order:
            relevant = scores[i] > 0 or (not any_positive and overlap[i] > 0)
            if relevant:
                out.append(self.memories[i]["reflection"])
            if len(out) >= k:
                break
        return out
