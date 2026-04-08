"""
Ingestion pipeline: chunk → tag → index.
Mirrors the architecture diagram's 'chunk, embed, tag, index' step.
"""
from __future__ import annotations
import re
import uuid
from typing import Any

from .vectorstore import Chunk, store

CHUNK_SIZE = 400   # characters
CHUNK_OVERLAP = 80


def _split_chunks(text: str) -> list[str]:
    text = text.strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        segment = text[start:end]
        if end < len(text):
            last_period = max(segment.rfind("."), segment.rfind("!"), segment.rfind("?"))
            if last_period > CHUNK_SIZE // 2:
                end = start + last_period + 1
                segment = text[start:end]
        chunks.append(segment.strip())
        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
    return [c for c in chunks if c]


_AUTO_TAGS: dict[str, list[str]] = {
    "pain": ["frustrat", "annoying", "broken", "bug", "problem", "issue", "terrible", "hate", "worst"],
    "praise": ["love", "great", "amazing", "excellent", "perfect", "awesome", "best", "helpful"],
    "onboarding": ["signup", "sign up", "onboard", "get started", "first time", "setup", "install"],
    "pricing": ["price", "expensive", "cheap", "cost", "billing", "subscription", "plan", "tier"],
    "feature_request": ["wish", "would be nice", "please add", "feature request", "missing", "need"],
    "churn_risk": ["cancel", "cancell", "leaving", "switch", "competitor", "unsubscribe", "refund"],
    "delight": ["wow", "mind-blown", "surprised", "unexpected", "exceed", "impressed"],
}


def _auto_tag(text: str) -> list[str]:
    lower = text.lower()
    tags: list[str] = []
    for tag, keywords in _AUTO_TAGS.items():
        if any(kw in lower for kw in keywords):
            tags.append(tag)
    return tags


def ingest(
    text: str,
    source: str,
    source_type: str,
    metadata: dict[str, Any] | None = None,
) -> list[str]:
    """
    Chunk, tag, and index `text`.
    Returns list of chunk IDs added.
    """
    chunks = _split_chunks(text)
    ids: list[str] = []
    for i, chunk_text in enumerate(chunks):
        cid = str(uuid.uuid4())
        tags = _auto_tag(chunk_text)
        chunk = Chunk(
            id=cid,
            text=chunk_text,
            source=source,
            source_type=source_type,
            tags=tags,
            metadata={**(metadata or {}), "chunk_index": i},
        )
        store.upsert(chunk)
        ids.append(cid)
    return ids


# Seed data so the app is useful without manual uploads
SEED_DATA = [
    (
        "support_ticket",
        "Acme Corp - Sarah",
        """We're really struggling with the onboarding flow. New team members keep getting stuck at the
        SSO setup step. Three people gave up and went back to our old solution last week. This is a critical
        blocker for us expanding usage. We love the core product but this friction is killing adoption internally.""",
    ),
    (
        "review",
        "G2 Review - 3 stars",
        """The analytics are genuinely impressive and the persona insights have changed how our PM team
        thinks about roadmap. But the pricing feels steep for smaller teams. I wish there was a startup
        plan. The customer support is excellent though - always responsive within an hour.""",
    ),
    (
        "review",
        "G2 Review - 5 stars",
        """Best tool we've ever used for understanding our users. We went from gut-feel roadmaps to
        data-backed decisions in two weeks. The chat interface is mind-blowing - asking 'what do power
        users hate most?' and getting a sourced answer instantly is incredible.""",
    ),
    (
        "interview",
        "Founder Interview - TechFlow CEO",
        """We need to understand our enterprise customers better. The problem is each enterprise has
        100-500 users and their feedback gets lost. Right now our CSMs are reading every support ticket
        manually - that's not scalable. We'd pay serious money for something that synthesises all that
        signal into clear customer archetypes we can actually act on.""",
    ),
    (
        "interview",
        "Founder Interview - DataStack CPO",
        """Our biggest pain is the gap between what our sales team promises and what engineering
        actually builds. We have tons of user feedback but no structured way to share it with the
        roadmap process. We've tried spreadsheets, Notion docs, weekly standups - nothing sticks.
        I want a single source of truth for customer voice that every team can query.""",
    ),
    (
        "behavioral",
        "Product Analytics - Q4",
        """Power users (top 20% by session time) return 5.2x per week on average. They primarily
        use the persona explorer and insights dashboard. Churn is concentrated in users who never
        successfully complete their first data ingestion - 72% of churned accounts never got past
        the setup wizard. Mobile usage is 8% and growing. API usage correlates strongly with
        retention - API-connected accounts have 94% 6-month retention vs 61% for non-API.""",
    ),
    (
        "support_ticket",
        "Startup Inc - Marcus",
        """Love the product but we're a 5-person startup and $500/mo is too much. Is there any
        startup pricing? We're happy to be a reference customer and provide testimonials.
        We've already recommended you to 3 other companies in our cohort.""",
    ),
    (
        "crm",
        "Salesforce - Enterprise Pipeline",
        """Q1 enterprise pipeline: 12 deals in discovery, avg deal size $24K ARR. Common objections:
        data privacy (6 deals), integration complexity (4 deals), pricing vs competitors (8 deals).
        Win rate against Dovetail is 68%. Win rate against manual processes is 91%.
        Key buyer persona: VP Product or CPO at Series B+ companies, 50-500 employees.""",
    ),
]


def seed_store() -> None:
    if store.stats()["total"] > 0:
        return
    for source_type, source, text in SEED_DATA:
        ingest(text, source, source_type)
