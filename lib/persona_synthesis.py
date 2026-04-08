"""
Persona synthesis engine: clusters signals from the vector store into
grounded AI personas with behavioural fingerprints, powered by Claude.
"""
from __future__ import annotations
import json
from typing import Any

import anthropic

from .vectorstore import store

_client = None

def _get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client

# In-memory persona registry (in production, persisted to DB)
_personas: list[dict[str, Any]] = []


def get_personas() -> list[dict[str, Any]]:
    return _personas


def synthesize_personas() -> list[dict[str, Any]]:
    """
    Read all chunks from the store and ask Claude to cluster them into
    distinct customer personas with behavioral fingerprints.
    """
    global _personas
    chunks = store.all_chunks()
    if not chunks:
        return []

    # Sample up to 60 chunks to stay within context limits
    sample = chunks[:60]
    corpus = "\n\n---\n\n".join(
        f"[{c.source_type.upper()} | {c.source}]\n{c.text}" for c in sample
    )

    prompt = f"""You are a world-class UX researcher and product strategist.

Below is a corpus of customer signals (support tickets, reviews, interview transcripts,
behavioral data, CRM notes) from a B2B SaaS product called Vox.

Your task: synthesise this data into 3–5 distinct customer personas. Each persona should be:
- Grounded in specific evidence from the corpus
- Named with a memorable archetype title
- Described with a behavioural fingerprint (how they use the product, what they care about)
- Annotated with their top pain points, motivations, and risk level (low/medium/high churn risk)

Return a JSON array of persona objects. Each object must have exactly these keys:
- "id": slug like "the-power-analyst"
- "name": archetype name like "The Power Analyst"
- "tagline": one punchy sentence
- "description": 2–3 sentences describing who this person is
- "behavioral_fingerprint": object with keys "usage_pattern", "primary_features", "session_frequency"
- "pain_points": array of 3 strings
- "motivations": array of 3 strings
- "churn_risk": "low" | "medium" | "high"
- "evidence_quotes": array of 2–3 verbatim short quotes from the corpus
- "segment": "enterprise" | "mid-market" | "startup"
- "color": one of "teal" | "purple" | "orange" | "blue" | "pink"

Return ONLY the JSON array, no markdown, no preamble.

CORPUS:
{corpus}"""

    message = _get_client().messages.create(
        model="claude-opus-4-6",
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = message.content[0].text.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = "\n".join(raw.split("\n")[1:])
        if raw.endswith("```"):
            raw = raw[: raw.rfind("```")]

    _personas = json.loads(raw)
    return _personas
