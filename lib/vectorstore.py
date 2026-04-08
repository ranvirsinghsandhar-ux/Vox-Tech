"""
In-memory vector store with TF-IDF retrieval.
Drop-in replacement for Pinecone/Weaviate for the MVP.
"""
from __future__ import annotations
import math
import re
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    source_type: str  # support_ticket | review | interview | behavioral | crm
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore:
    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._inverted: defaultdict[str, list[str]] = defaultdict(list)
        self._df: Counter[str] = Counter()

    def upsert(self, chunk: Chunk) -> None:
        self._chunks[chunk.id] = chunk
        tokens = set(_tokenize(chunk.text))
        for tok in tokens:
            if chunk.id not in self._inverted[tok]:
                self._inverted[tok].append(chunk.id)
                self._df[tok] += 1

    def search(self, query: str, top_k: int = 8, source_type: str | None = None) -> list[Chunk]:
        n = len(self._chunks)
        if n == 0:
            return []
        q_tokens = _tokenize(query)
        scores: Counter[str] = Counter()
        for tok in q_tokens:
            idf = math.log((n + 1) / (self._df.get(tok, 0) + 1))
            for cid in self._inverted.get(tok, []):
                chunk_toks = _tokenize(self._chunks[cid].text)
                tf = chunk_toks.count(tok) / (len(chunk_toks) or 1)
                scores[cid] += tf * idf
        if source_type:
            scores = Counter({
                cid: s for cid, s in scores.items()
                if self._chunks[cid].source_type == source_type
            })
        ranked = [self._chunks[cid] for cid, _ in scores.most_common(top_k)]
        return ranked

    def all_chunks(self) -> list[Chunk]:
        return list(self._chunks.values())

    def stats(self) -> dict[str, Any]:
        by_type: Counter[str] = Counter(c.source_type for c in self._chunks.values())
        return {"total": len(self._chunks), "by_type": dict(by_type)}


# Singleton
store = VectorStore()
