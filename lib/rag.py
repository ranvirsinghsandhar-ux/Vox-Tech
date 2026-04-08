"""
Query engine + RAG layer.
Routes questions to relevant personas, retrieves grounding evidence,
and streams a grounded answer via Claude.
"""
from __future__ import annotations
from collections.abc import Iterator

import anthropic

from .vectorstore import store
from .persona_synthesis import get_personas

_client = None

def _get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def _format_evidence(chunks) -> str:
    if not chunks:
        return "(No matching evidence found in the corpus.)"
    lines: list[str] = []
    for i, c in enumerate(chunks, 1):
        lines.append(f"[{i}] [{c.source_type.upper()} | {c.source}]\n{c.text}")
    return "\n\n".join(lines)


def stream_answer(question: str, persona_id: str | None = None) -> Iterator[str]:
    """
    Retrieve relevant chunks, optionally filtered to a persona's segment,
    then stream a Claude-generated answer grounded in the evidence.
    """
    personas = get_personas()
    active_persona: dict | None = None
    if persona_id and personas:
        active_persona = next((p for p in personas if p["id"] == persona_id), None)

    # Retrieve relevant evidence
    source_filter = None
    if active_persona:
        # Bias retrieval toward the most relevant source types for this persona
        # (simple heuristic: use the persona's segment to weight certain sources)
        pass  # Use unfiltered search for now; future: segment-aware retrieval

    chunks = store.search(question, top_k=6, source_type=source_filter)
    evidence = _format_evidence(chunks)

    if active_persona:
        persona_context = f"""You are speaking AS the customer persona "{active_persona['name']}".
Persona description: {active_persona['description']}
Behavioral fingerprint: {active_persona['behavioral_fingerprint']}
Top pain points: {', '.join(active_persona['pain_points'])}
Motivations: {', '.join(active_persona['motivations'])}

Answer from this persona's perspective, in first person, grounded in the evidence below.
Be specific and opinionated. Reference actual evidence when making claims."""
    else:
        persona_context = """You are Vox, an AI that synthesises customer signals to answer
product questions. Answer as a sharp, evidence-grounded analyst.
Cite specific evidence [1], [2], etc. when making claims.
Be concise, direct, and actionable."""

    system = f"""{persona_context}

RETRIEVED EVIDENCE:
{evidence}

Rules:
- Stay grounded in the evidence. Do not hallucinate.
- If evidence is insufficient, say so clearly.
- Be concise (3–5 sentences max unless detail is needed).
- Format key insights as bullet points where appropriate."""

    with _get_client().messages.stream(
        model="claude-opus-4-6",
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": question}],
    ) as stream:
        for text in stream.text_stream:
            yield text
