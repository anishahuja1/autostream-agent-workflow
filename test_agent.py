"""
test_agent.py – Automated smoke-test for the AutoStream agent.

Run with:
    python test_agent.py

Requires GOOGLE_API_KEY to be set in .env
"""

from __future__ import annotations

import os
import sys
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────
# 1.  Validate environment
# ──────────────────────────────────────────────
api_key = os.getenv("GOOGLE_API_KEY", "")
if not api_key or api_key == "your_gemini_api_key_here":
    print("[SKIP] No real GOOGLE_API_KEY found – skipping live LLM tests.")
    print("       Set your key in .env and re-run.")
    sys.exit(0)

from agent import build_graph, run_turn, AgentState
from tools import retrieve_knowledge, mock_lead_capture

# ──────────────────────────────────────────────
# 2.  Unit tests (no LLM needed)
# ──────────────────────────────────────────────
def test_rag_retrieval():
    ctx = retrieve_knowledge("pricing plans basic pro", top_k=3)
    assert "29" in ctx or "79" in ctx, "Pricing not found in RAG context"
    assert "Basic Plan" in ctx or "Pro Plan" in ctx
    print("[PASS] test_rag_retrieval")

def test_rag_policy():
    ctx = retrieve_knowledge("refund policy", top_k=2)
    assert "7 days" in ctx.lower() or "refund" in ctx.lower()
    print("[PASS] test_rag_policy")

def test_mock_lead_capture():
    result = mock_lead_capture("Test User", "test@example.com", "YouTube")
    assert "Test User" in result
    assert "test@example.com" in result
    assert "YouTube" in result
    print("[PASS] test_mock_lead_capture")

# ──────────────────────────────────────────────
# 3.  Integration tests (LLM required)
# ──────────────────────────────────────────────
def _fresh_state() -> AgentState:
    return AgentState(
        messages=[],
        intent="",
        rag_context="",
        lead_collection_active=False,
        lead_name=None,
        lead_email=None,
        lead_platform=None,
        lead_captured=False,
    )


def test_greeting_intent():
    graph = build_graph()
    state = _fresh_state()
    state, reply = run_turn(graph, state, "Hi there!")
    assert state["intent"] == "greeting", f"Expected 'greeting', got '{state['intent']}'"
    assert reply, "No reply generated"
    print(f"[PASS] test_greeting_intent  (reply: {reply[:60]}...)")


def test_pricing_rag():
    graph = build_graph()
    state = _fresh_state()
    state, reply = run_turn(graph, state, "What is the price of the Pro plan?")
    assert state["intent"] == "product_inquiry", (
        f"Expected 'product_inquiry', got '{state['intent']}'")
    assert "79" in reply or "pro" in reply.lower(), (
        f"Pricing not in reply: {reply[:120]}")
    print(f"[PASS] test_pricing_rag  (reply: {reply[:80]}...)")


def test_full_lead_flow():
    """
    Simulates the exact scenario from the assignment spec:
    greeting -> pricing inquiry -> high intent -> name -> email -> platform -> captured
    """
    graph = build_graph()
    state = _fresh_state()

    # Turn 1 – Greeting + pricing question
    state, reply = run_turn(graph, state, "Hi, tell me about your pricing.")
    print(f"  T1 intent={state['intent']}  reply={reply[:60]}")

    # Turn 2 – High intent signal
    state, reply = run_turn(
        graph, state,
        "That sounds good, I want to try the Pro plan for my YouTube channel."
    )
    assert state["lead_collection_active"], "Lead collection should be active after high intent"
    assert state["intent"] == "high_intent", f"Expected high_intent, got {state['intent']}"
    print(f"  T2 intent={state['intent']}  lead_active={state['lead_collection_active']}")

    # Turn 3 – Provide name
    state, reply = run_turn(graph, state, "John Smith")
    assert state["lead_name"] == "John Smith", f"Name not captured: {state['lead_name']}"
    print(f"  T3 lead_name={state['lead_name']}")

    # Turn 4 – Provide email
    state, reply = run_turn(graph, state, "john@example.com")
    assert state["lead_email"] == "john@example.com", f"Email not captured: {state['lead_email']}"
    print(f"  T4 lead_email={state['lead_email']}")

    # Turn 5 – Provide platform -> should trigger capture
    state, reply = run_turn(graph, state, "YouTube")
    assert state["lead_platform"] == "YouTube", f"Platform not captured: {state['lead_platform']}"
    assert state["lead_captured"], "Lead should be captured after all 3 fields collected"
    print(f"  T5 lead_platform={state['lead_platform']}  captured={state['lead_captured']}")

    print(f"[PASS] test_full_lead_flow")


# ──────────────────────────────────────────────
# 4.  Runner
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("\n=== AutoStream Agent – Test Suite ===\n")

    # Unit tests
    print("-- Unit Tests (no LLM) --")
    test_rag_retrieval()
    test_rag_policy()
    test_mock_lead_capture()

    # Integration tests
    print("\n-- Integration Tests (live LLM) --")
    test_greeting_intent()
    test_pricing_rag()

    print("\n-- Full Lead Flow Test --")
    test_full_lead_flow()

    print("\n=== All tests passed! ===\n")
