"""
Vox — AI-powered customer voice platform
FastAPI backend + static SPA frontend
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from lib.ingestion import ingest, seed_store
from lib.vectorstore import store

print("Modules loaded, seeding store...")
seed_store()
print("Store seeded OK")

app = FastAPI(title="Vox", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Data layer ────────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    text: str
    source: str
    source_type: str  # support_ticket | review | interview | behavioral | crm
    metadata: dict | None = None


@app.post("/api/ingest")
def api_ingest(req: IngestRequest):
    valid_types = {"support_ticket", "review", "interview", "behavioral", "crm"}
    if req.source_type not in valid_types:
        raise HTTPException(400, f"source_type must be one of {valid_types}")
    ids = ingest(req.text, req.source, req.source_type, req.metadata)
    return {"chunk_ids": ids, "count": len(ids)}


@app.get("/api/store/stats")
def api_stats():
    return store.stats()


# ── AI layer ──────────────────────────────────────────────────────────────────

@app.post("/api/personas/synthesize")
def api_synthesize():
    from lib.persona_synthesis import synthesize_personas
    if store.stats()["total"] == 0:
        raise HTTPException(400, "No data in the store. Ingest data first.")
    personas = synthesize_personas()
    return {"personas": personas, "count": len(personas)}


@app.get("/api/personas")
def api_get_personas():
    from lib.persona_synthesis import get_personas
    return {"personas": get_personas()}


class ChatRequest(BaseModel):
    question: str
    persona_id: str | None = None


@app.post("/api/chat")
def api_chat(req: ChatRequest):
    from lib.rag import stream_answer
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")
    if store.stats()["total"] == 0:
        raise HTTPException(400, "No data ingested yet.")
    try:
        answer = "".join(stream_answer(req.question, req.persona_id))
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(500, detail=str(e))


# ── Insights ──────────────────────────────────────────────────────────────────

@app.get("/api/insights")
def api_insights():
    stats = store.stats()
    chunks = store.all_chunks()

    # Tag frequency
    from collections import Counter
    tag_counts: Counter[str] = Counter()
    for c in chunks:
        for tag in c.tags:
            tag_counts[tag] += 1

    # Source type breakdown
    source_types = stats.get("by_type", {})

    # Top signals (most-tagged chunks)
    top_chunks = sorted(chunks, key=lambda c: len(c.tags), reverse=True)[:5]
    top_signals = [
        {"text": c.text[:200], "source": c.source, "source_type": c.source_type, "tags": c.tags}
        for c in top_chunks
    ]

    return {
        "total_chunks": stats["total"],
        "source_breakdown": source_types,
        "tag_frequencies": dict(tag_counts.most_common(10)),
        "top_signals": top_signals,
        "persona_count": len(__import__('lib.persona_synthesis', fromlist=['get_personas']).get_personas()),
    }


# ── Serve frontend ─────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index():
    html_path = Path(__file__).parent / "static" / "index.html"
    return HTMLResponse(html_path.read_text())


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
