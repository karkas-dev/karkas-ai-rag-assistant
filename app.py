"""Karkas AI RAG Assistant — minimal FastAPI knowledge-base Q&A service."""

from __future__ import annotations

import os
import re
from collections import Counter
from typing import Any

import httpx
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Karkas AI RAG Assistant", version="1.0.0")

DOCS: list[dict[str, str]] = [
    {"id": "1", "text": "Karkas делает сайты и лендинги под ключ от 30 000 рублей за 5 дней."},
    {"id": "2", "text": "Telegram-боты для заявок, магазинов и автоматизации стоят от 20 000 рублей."},
    {"id": "3", "text": "Веб-приложения, личные кабинеты и CRM разрабатываются на React и FastAPI от 60 000 рублей."},
    {"id": "4", "text": "AI-ассистенты и RAG по базе знаний компании запускаются от 30 000 рублей."},
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zа-яё0-9]+", text.lower())


def retrieve_top_k(query: str, k: int = 2) -> list[dict[str, Any]]:
    q_tokens = Counter(_tokenize(query))
    scored = []
    for doc in DOCS:
        d_tokens = Counter(_tokenize(doc["text"]))
        score = sum(q_tokens[w] * d_tokens[w] for w in q_tokens)
        scored.append({"id": doc["id"], "text": doc["text"], "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


class AskRequest(BaseModel):
    question: str
    top_k: int = 2


class DocRequest(BaseModel):
    id: str
    text: str


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "documents": len(DOCS)}


@app.post("/documents")
def add_document(doc: DocRequest) -> dict[str, Any]:
    DOCS.append({"id": doc.id, "text": doc.text})
    return {"ok": True, "documents": len(DOCS)}


@app.post("/ask")
async def ask(req: AskRequest) -> dict[str, Any]:
    hits = retrieve_top_k(req.question, k=req.top_k)
    context = "\n".join(f"- {h['text']}" for h in hits if h["score"] > 0) or DOCS[0]["text"]

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    if not api_key:
        return {
            "mode": "local_retrieval",
            "answer": context,
            "sources": hits,
            "note": "Укажите OPENAI_API_KEY для генерации развёрнутого ответа через LLM.",
        }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": f"Отвечай строго по контексту:\n{context}"},
                    {"role": "user", "content": req.question},
                ],
            },
        )
        resp.raise_for_status()
        answer = resp.json()["choices"][0]["message"]["content"]
    return {"mode": "llm_rag", "model": model, "answer": answer, "sources": hits}
