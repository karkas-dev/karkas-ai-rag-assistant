"""Karkas AI RAG Assistant — FastAPI backend + interactive Obsidian Web Chat UI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from rag import RagIndex

BASE_DIR = Path(__file__).resolve().parent
STATIC_HTML = BASE_DIR / "static" / "index.html"
KB_FILE = BASE_DIR / "data" / "knowledge_base.md"

app = FastAPI(title="Karkas AI RAG Assistant", version="2.0.0")
index = RagIndex()
if KB_FILE.exists():
    index.add_document(KB_FILE.read_text(encoding="utf-8"), source="knowledge_base.md")


class AskRequest(BaseModel):
    question: str
    top_k: int = 3


class DocRequest(BaseModel):
    source: str = "uploaded.md"
    text: str


@app.get("/", response_class=HTMLResponse)
def ui() -> str:
    return STATIC_HTML.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "chunks": len(index.docs),
        "llm_configured": bool(os.getenv("OPENAI_API_KEY")),
    }


@app.get("/documents")
def list_documents() -> list[dict[str, str]]:
    return index.docs


@app.post("/documents")
def add_document(doc: DocRequest) -> dict[str, Any]:
    added = index.add_document(doc.text, source=doc.source)
    return {"ok": True, "added_chunks": added, "total_chunks": len(index.docs)}


@app.post("/ask")
async def ask(req: AskRequest) -> dict[str, Any]:
    hits = index.search(req.question, top_k=req.top_k)
    relevant = [h for h in hits if h.score > 0]
    context = "\n\n".join(f"[{h.id}] {h.text}" for h in (relevant or hits[:1]))

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    if not api_key:
        best = relevant[0].text if relevant else "По вашему запросу точных совпадений не найдено."
        return {
            "mode": "local_rag",
            "answer": best,
            "sources": [h.to_dict() for h in hits],
        }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": f"Отвечай кратко и точно, опираясь на контекст:\n{context}",
                    },
                    {"role": "user", "content": req.question},
                ],
            },
        )
        resp.raise_for_status()
        answer = resp.json()["choices"][0]["message"]["content"]

    return {
        "mode": "llm_rag",
        "model": model,
        "answer": answer,
        "sources": [h.to_dict() for h in hits],
    }
