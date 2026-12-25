"""TF-IDF cosine-similarity RAG retrieval engine (zero heavy ML dependencies)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Any

TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1]


def chunk_markdown(text: str, source: str = "knowledge_base.md", max_chars: int = 380) -> list[dict[str, str]]:
    """Split Markdown by headings/paragraphs into compact retrieval chunks."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n+", text) if b.strip()]
    chunks: list[dict[str, str]] = []
    idx = 1
    for block in blocks:
        if len(block) <= max_chars:
            chunks.append({"id": f"{source}#{idx}", "source": source, "text": block})
            idx += 1
        else:
            for start in range(0, len(block), max_chars):
                part = block[start : start + max_chars].strip()
                if part:
                    chunks.append({"id": f"{source}#{idx}", "source": source, "text": part})
                    idx += 1
    return chunks


@dataclass
class Hit:
    id: str
    source: str
    text: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RagIndex:
    def __init__(self) -> None:
        self.docs: list[dict[str, str]] = []

    def add_document(self, text: str, source: str = "custom") -> int:
        new_chunks = chunk_markdown(text, source=source)
        self.docs.extend(new_chunks)
        return len(new_chunks)

    def _tfidf_vectors(self, query_tokens: list[str]) -> tuple[dict[str, float], list[dict[str, float]]]:
        doc_tokens = [tokenize(d["text"]) for d in self.docs]
        n = len(doc_tokens)
        df: Counter[str] = Counter()
        for toks in doc_tokens:
            for term in set(toks):
                df[term] += 1

        def idf(term: str) -> float:
            return math.log((n + 1) / (df.get(term, 0) + 1)) + 1.0

        def vec(toks: list[str]) -> dict[str, float]:
            tf = Counter(toks)
            total = max(1, len(toks))
            return {t: (c / total) * idf(t) for t, c in tf.items()}

        return vec(query_tokens), [vec(toks) for toks in doc_tokens]

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        common = set(a) & set(b)
        num = sum(a[t] * b[t] for t in common)
        da = math.sqrt(sum(v * v for v in a.values()))
        db = math.sqrt(sum(v * v for v in b.values()))
        return num / (da * db) if da and db else 0.0

    def search(self, query: str, top_k: int = 3) -> list[Hit]:
        if not self.docs:
            return []
        q_vec, d_vecs = self._tfidf_vectors(tokenize(query))
        scored = [
            Hit(
                id=doc["id"],
                source=doc["source"],
                text=doc["text"],
                score=round(self._cosine(q_vec, dv), 4),
            )
            for doc, dv in zip(self.docs, d_vecs)
        ]
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]
