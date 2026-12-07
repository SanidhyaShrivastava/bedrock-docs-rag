"""Retrieve, then answer only from the retrieved passages, with numbered citations mapped back to file and page."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from docsrag.index import Hit, Index

NOT_FOUND = "I couldn't find this in the documents."

SYSTEM = f"""You answer questions using only the numbered passages provided.
Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After each sentence that states a fact, cite the passage numbers it came from, like [1] or [2][3].
- If the passages don't contain the answer, reply exactly: {NOT_FOUND}
- Be concise: two to four sentences unless the question asks for a list."""

# USD per 1M tokens, AWS on-demand list prices in us-east-1 (estimates; check the Bedrock pricing page)
PRICES = {
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": (1.10, 5.50),
    "us.amazon.nova-lite-v1:0": (0.06, 0.24),
    "amazon.titan-embed-text-v2:0": (0.02, 0.0),
}


@dataclass
class Citation:
    number: int
    source: str
    page: int
    text: str


@dataclass
class Answer:
    text: str
    searched: int = 0                                          # passages retrieved above the relevance floor
    citations: list[Citation] = field(default_factory=list)   # only passages the answer actually cites
    found: bool = True
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    embed_tokens: int = 0
    cost_usd: float = 0.0


def format_passages(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] ({h.chunk.source}, page {h.chunk.page})\n{h.chunk.text}" for i, h in enumerate(hits, 1))


def cost(model_id: str, tin: int, tout: int) -> float:
    pin, pout = PRICES.get(model_id, (0.0, 0.0))
    return tin / 1e6 * pin + tout / 1e6 * pout


def answer(question: str, index: Index, embedder, llm, k: int = 5, min_score: float = 0.0) -> Answer:
    """`min_score` only drops clearly unrelated passages (cosine below 0). Whether the answer is present is decided by
    the model, which must reply with NOT_FOUND when it isn't: an absolute similarity cutoff is brittle, because a
    relevant passage that also covers other topics can score low."""
    t0 = time.perf_counter()
    before = getattr(embedder, "tokens", 0)
    hits = [h for h in index.search(embedder.embed(question), k) if h.score >= min_score]
    embed_tokens = getattr(embedder, "tokens", 0) - before
    embed_cost = cost(getattr(embedder, "model_id", ""), embed_tokens, 0)
    if not hits:                                      # nothing relevant enough: don't ask the model to guess
        return Answer(NOT_FOUND, searched=0, found=False, latency_ms=(time.perf_counter() - t0) * 1000,
                      embed_tokens=embed_tokens, cost_usd=embed_cost)
    r = llm.complete(f"Passages:\n\n{format_passages(hits)}\n\nQuestion: {question}", system=SYSTEM)
    text = r.text.strip()
    found = NOT_FOUND.lower().rstrip(".") not in text.lower()
    if not found:
        text = NOT_FOUND            # output contract: a refusal is exactly the not-found message, no commentary
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
    citations = [Citation(n, hits[n - 1].chunk.source, hits[n - 1].chunk.page, hits[n - 1].chunk.text) for n in cited]
    return Answer(text, len(hits), citations if found else [], found, (time.perf_counter() - t0) * 1000,
                  r.input_tokens, r.output_tokens, embed_tokens,
                  embed_cost + cost(r.model_id, r.input_tokens, r.output_tokens))
