"""Tests for TF-IDF RAG index."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import RagIndex


def test_rag_ranks_relevant_chunk_first() -> None:
    idx = RagIndex()
    idx.add_document("Лендинг стоит 30 000 рублей.\n\nTelegram-боты на aiogram 3.", source="kb.md")
    hits = idx.search("Сколько стоит лендинг?", top_k=2)
    assert hits[0].score > 0
    assert "Лендинг" in hits[0].text
