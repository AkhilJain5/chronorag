"""HTTP API (FastAPI). Install with: pip install -e ".[server]"

    POST /ask        {"question": "...", "as_of": "2024-06-01"?, "k": 6?}
    GET  /timeline/{doc_id}/{section}
    GET  /sections
    GET  /health
"""
from __future__ import annotations

from datetime import date

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .pipeline import ChronoRAG


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    as_of: date | None = None
    today: date | None = None
    k: int = Field(6, ge=1, le=20)


def create_app(rag: ChronoRAG) -> FastAPI:
    app = FastAPI(title="ChronoRAG", version="0.1.0",
                  description="Time-aware, contradiction-aware RAG over versioned documents.")

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": len(rag.chunks), "embedder": rag.index.embedder_name,
                "generator": rag.generator.name}

    @app.post("/ask")
    def ask(req: AskRequest):
        return rag.ask(req.question, k=req.k, today=req.today, as_of=req.as_of).to_dict()

    @app.get("/sections")
    def sections():
        return sorted(rag.timeline.by_key)

    @app.get("/timeline/{doc_id}/{section}")
    def timeline(doc_id: str, section: str):
        key = f"{doc_id}#{section}"
        hist = rag.timeline.history(key)
        if not hist:
            raise HTTPException(404, f"unknown section {key}")
        return {
            "key": key,
            "versions": [{"version": c.version, "in_force": c.validity_label(),
                          "heading": c.heading, "text": c.text} for c in hist],
            "amendments": [{"title": a.doc_title, "in_force": a.validity_label(), "text": a.text}
                           for a in rag.timeline.amendments_for(key)],
        }

    return app
