"""
tools.py – Tool definitions for the AutoStream Agentic Workflow.

Contains:
  - mock_lead_capture: simulates CRM lead capture
  - retrieve_knowledge: RAG retrieval from local knowledge base
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Knowledge-base path (same directory as this file)
# ---------------------------------------------------------------------------
_KB_PATH = Path(__file__).parent / "knowledge_base.json"


# ---------------------------------------------------------------------------
# RAG – Knowledge Retrieval
# ---------------------------------------------------------------------------

def _load_knowledge_base() -> dict:
    """Load the local JSON knowledge base."""
    with open(_KB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _flatten_kb(kb: dict) -> List[Tuple[str, str]]:
    """
    Flatten the knowledge base into a list of (topic_label, text_chunk) pairs
    that can be scored against a user query.
    """
    chunks: List[Tuple[str, str]] = []

    # Company description
    chunks.append((
        "company overview",
        f"{kb['company']['name']}: {kb['company']['description']}"
    ))

    # Pricing plans
    for plan in kb["pricing_plans"]:
        features_str = "; ".join(plan["features"])
        text = (
            f"{plan['name']}: ${plan['price_monthly']}/month. "
            f"Features: {features_str}. "
            f"Best for: {plan['best_for']}."
        )
        chunks.append((f"pricing – {plan['name'].lower()}", text))

    # Policies
    for policy in kb["policies"]:
        chunks.append((
            f"policy – {policy['topic'].lower()}",
            f"{policy['topic']}: {policy['details']}"
        ))

    # FAQs
    for faq in kb["faqs"]:
        chunks.append((
            f"faq – {faq['question'].lower()}",
            f"Q: {faq['question']} A: {faq['answer']}"
        ))

    return chunks


def _keyword_score(query: str, text: str) -> int:
    """Simple keyword overlap scorer (no external embeddings needed)."""
    import re
    query_words = set(re.findall(r'\b\w+\b', query.lower()))
    text_words = set(re.findall(r'\b\w+\b', text.lower()))
    return len(query_words & text_words)


def retrieve_knowledge(query: str, top_k: int = 3) -> str:
    """
    Retrieve the most relevant chunks from the local knowledge base for a
    given user query using keyword overlap scoring.

    Args:
        query:  The user's question or topic.
        top_k:  Number of top chunks to return (default 3).

    Returns:
        A formatted string containing the retrieved context.
    """
    kb = _load_knowledge_base()
    chunks = _flatten_kb(kb)

    scored = [
        (label, text, _keyword_score(query, f"{label} {text}"))
        for label, text in chunks
    ]
    scored.sort(key=lambda x: x[2], reverse=True)

    top_chunks = [text for _, text, score in scored[:top_k] if score > 0]

    if not top_chunks:
        # Fallback: return the two pricing chunks always
        top_chunks = [text for _, text in chunks[1:3]]

    context = "\n\n".join(f"[Source: Knowledge Base]\n{chunk}" for chunk in top_chunks)
    return context


# ---------------------------------------------------------------------------
# Lead Capture Tool
# ---------------------------------------------------------------------------

def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Mock CRM lead-capture function.

    Args:
        name:     Full name of the lead.
        email:    Email address of the lead.
        platform: Creator platform (YouTube, Instagram, TikTok, etc.)

    Returns:
        A confirmation message string.
    """
    # Required by assignment spec
    print(f"Lead captured successfully: {name}, {email}, {platform}")

    # Additional structured log for visibility
    separator = "=" * 60
    print(separator)
    print("  >>> NEW LEAD CAPTURED <<<")
    print(separator)
    print(f"  Name     : {name}")
    print(f"  Email    : {email}")
    print(f"  Platform : {platform}")
    print(separator)

    return (
        f"Lead successfully captured! "
        f"Name: {name} | Email: {email} | Platform: {platform}. "
        f"Our team will reach out within 24 hours."
    )
