"""Extractive context packing. Only the evaluator sees reference facts."""

from functools import lru_cache
import os
from pathlib import Path

import tiktoken


def _tokenizer():
    # tiktoken verifies the bundled vocabulary against its built-in SHA-256.
    cache = "TIKTOKEN_CACHE_DIR"
    previous = os.environ.get(cache)
    os.environ[cache] = str(Path(__file__).resolve().parents[1] / "index/tiktoken")
    try:
        return tiktoken.get_encoding("cl100k_base")
    finally:
        if previous is None:
            del os.environ[cache]
        else:
            os.environ[cache] = previous


_ENC = _tokenizer()


@lru_cache(maxsize=4096)
def _line_tokens(text):
    return len(_ENC.encode_ordinary(text + "\n"))


class Packer:
    def __init__(self, docs, texts, pids):
        self.docs, self.texts, self.pids = docs, texts, pids
        self.headers = [
            f"[d{i} {d['source']} {d['published_at'][:10]}]" for i, d in enumerate(docs)
        ]

    @staticmethod
    def tokens(context: str) -> int:
        return len(_ENC.encode_ordinary(context))

    def full(self, order) -> str:
        return "".join(
            f"{self.headers[i]}\n{self.docs[i]['body']}\n" for i in dict.fromkeys(order)
        )

    def pack(self, order, selected, depth=1, budget=None) -> str:
        """Allocate whole sentences round-robin, then restore their order within each source."""
        if depth < 0 or (budget is not None and budget < 0):
            raise ValueError("depth and budget must be non-negative")
        blocks = {int(i): [] for i in order}
        for rank in range(min(depth, selected.shape[1])):
            for article, ids in blocks.items():
                pid = int(selected[article, rank])
                if pid == -1 or pid in ids:
                    continue
                if pid < 0 or self.pids[pid] != article:
                    raise ValueError(
                        f"Passage {pid} does not belong to article {article}"
                    )
                if budget is not None:
                    # Lines start with a non-space and end with LF. In cl100k_base
                    # this puts a pre-token boundary between any two packed lines.
                    cost = _line_tokens(self.texts[pid])
                    if not ids:
                        cost += _line_tokens(self.headers[article])
                    if cost > budget:
                        continue
                    budget -= cost
                ids.append(pid)
        return "".join(
            self.headers[article]
            + "\n"
            + "".join(self.texts[i] + "\n" for i in sorted(ids))
            for article, ids in blocks.items()
            if ids
        )


def fact_hits(context: str, facts: list[str]) -> list[bool]:
    """Same literal substring rule as MultiHop-RAG's retrieval_evaluate.py."""
    normalized = context.replace(" ", "").replace("\n", "")
    return [fact.replace(" ", "").replace("\n", "") in normalized for fact in facts]
