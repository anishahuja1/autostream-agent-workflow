"""
agent.py – LangGraph-based Conversational AI Agent for AutoStream.

Architecture:
  ┌────────────┐     ┌────────────────┐     ┌──────────────────┐
  │  __start__ │────▶│  classify_node │────▶│  respond_node    │
  └────────────┘     └────────────────┘     └──────────────────┘
                                                      │
                              ┌───────────────────────┤
                              ▼                       ▼
                     ┌────────────────┐    ┌──────────────────────┐
                     │  rag_node      │    │  lead_qualify_node   │
                     └────────────────┘    └──────────────────────┘
                              │                       │
                              └───────────┬───────────┘
                                          ▼
                                  ┌──────────────┐
                                  │ capture_node │
                                  └──────────────┘
"""

from __future__ import annotations

import re
import json
import os
from typing import Annotated, Optional
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_google_genai import ChatGoogleGenerativeAI

from tools import retrieve_knowledge, mock_lead_capture

# ---------------------------------------------------------------------------
# LLM Setup
# ---------------------------------------------------------------------------
# Model: Gemini 1.5 Flash  (set GOOGLE_API_KEY in .env)
# ---------------------------------------------------------------------------
def _build_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY is not set. "
            "Please copy .env.example to .env and add your key."
        )
    # gemini-2.5-flash: latest Flash model, confirmed available via ListModels.
    # Change this to "gemini-2.0-flash-lite" if you hit quota limits.
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.3,
    )


# ---------------------------------------------------------------------------
# State Schema
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    """Full conversation state retained across ALL turns."""

    # Conversation history (LangGraph managed append-only list)
    messages: Annotated[list[BaseMessage], add_messages]

    # Intent classification for the current turn
    # Values: "greeting" | "product_inquiry" | "high_intent" | "other"
    intent: str

    # RAG context retrieved for the current query
    rag_context: str

    # Lead collection sub-state
    lead_collection_active: bool   # True when we are gathering lead info
    lead_name: Optional[str]
    lead_email: Optional[str]
    lead_platform: Optional[str]
    lead_captured: bool            # True after mock_lead_capture() fires


# ---------------------------------------------------------------------------
# System Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are Aria, the friendly and knowledgeable sales assistant for AutoStream – \
an AI-powered video editing SaaS for content creators.

Your responsibilities:
1. Greet users warmly and answer questions about AutoStream.
2. Use the provided knowledge-base context to answer product/pricing questions accurately.
3. Detect when a user shows HIGH INTENT to sign up (e.g., "I want to try", "sign me up", \
"I'm ready", "let's do this", "how do I get started").
4. When high intent is detected, collect: Name → Email → Creator Platform (in that order, \
one question at a time).
5. NEVER call or mention the lead-capture tool to the user. Just collect info naturally.
6. Be concise, warm, and professional. Do NOT make up features not in the knowledge base.

IMPORTANT RULES:
- Only ask for one piece of information at a time during lead collection.
- Do not ask for email before confirming the name.
- After collecting all three details, thank the user and confirm the sign-up.
- If the user asks something unrelated to AutoStream, politely redirect them.
"""


# ---------------------------------------------------------------------------
# Intent Classification Node
# ---------------------------------------------------------------------------

_INTENT_PROMPT = """Classify the user's LATEST message into one of these intents:

1. greeting       – Simple hello, hi, hey, good morning, etc.
2. product_inquiry – Questions about features, pricing, plans, policies, comparisons, etc.
3. high_intent    – User clearly wants to sign up, start a trial, buy, or get started.
4. other          – Anything else.

Respond with ONLY the intent label, nothing else.
Example outputs: greeting | product_inquiry | high_intent | other

Latest user message: {message}
Intent:"""


def classify_node(state: AgentState) -> AgentState:
    """
    Classify the intent of the latest user message.
    Uses a lightweight zero-shot prompt to avoid adding cost.
    """
    llm = _build_llm()

    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    if not last_human:
        return {**state, "intent": "other"}

    raw = llm.invoke(
        _INTENT_PROMPT.format(message=last_human.content)
    ).content.strip().lower()

    # Normalise free-form output to one of our four labels
    if "greeting" in raw:
        intent = "greeting"
    elif "high" in raw or "sign" in raw or "buy" in raw or "trial" in raw:
        intent = "high_intent"
    elif "product" in raw or "inquiry" in raw or "pricing" in raw:
        intent = "product_inquiry"
    else:
        intent = "other"

    return {**state, "intent": intent}


# ---------------------------------------------------------------------------
# RAG Node
# ---------------------------------------------------------------------------

def rag_node(state: AgentState) -> AgentState:
    """
    Retrieve relevant context from the local knowledge base.
    Only runs for product_inquiry intent (or when lead collection is not active).
    """
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    query = last_human.content if last_human else ""
    context = retrieve_knowledge(query, top_k=3)
    return {**state, "rag_context": context}


# ---------------------------------------------------------------------------
# Lead Qualification Node
# ---------------------------------------------------------------------------

def lead_qualify_node(state: AgentState) -> AgentState:
    """
    Activates lead collection mode when high intent is detected.
    If already collecting, updates the collected fields from the last message.
    """
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    user_msg = last_human.content.strip() if last_human else ""

    new_state = dict(state)

    if not state.get("lead_collection_active"):
        # First time detecting high intent – activate collection
        new_state["lead_collection_active"] = True
    else:
        # Already collecting – fill in the next missing field
        if not state.get("lead_name"):
            new_state["lead_name"] = user_msg
        elif not state.get("lead_email"):
            # Basic email validation
            if re.match(r"[^@]+@[^@]+\.[^@]+", user_msg):
                new_state["lead_email"] = user_msg
            else:
                # Not a valid email – we'll ask again (handled in respond_node)
                pass
        elif not state.get("lead_platform"):
            new_state["lead_platform"] = user_msg

    return new_state


# ---------------------------------------------------------------------------
# Lead Capture (Tool Execution) Node
# ---------------------------------------------------------------------------

def capture_node(state: AgentState) -> AgentState:
    """
    Fires mock_lead_capture() ONLY when all three fields are collected.
    """
    confirmation = mock_lead_capture(
        name=state["lead_name"],
        email=state["lead_email"],
        platform=state["lead_platform"],
    )
    # Inject the confirmation as context for the respond_node
    return {**state, "rag_context": confirmation, "lead_captured": True}


# ---------------------------------------------------------------------------
# Response Generation Node
# ---------------------------------------------------------------------------

def respond_node(state: AgentState) -> AgentState:
    """
    Generate the agent's reply using the LLM with full conversation context.
    """
    llm = _build_llm()

    # Build the prompt context block
    context_block = ""
    if state.get("lead_captured"):
        context_block = (
            f"[SYSTEM NOTE]: Lead capture completed. Confirmation: {state['rag_context']}\n"
            "Inform the user their details have been saved and your team will contact them."
        )
    elif state.get("lead_collection_active"):
        # Determine what to ask next
        if not state.get("lead_name"):
            context_block = (
                "[SYSTEM NOTE]: User has shown high intent to sign up. "
                "Ask for their full name in a friendly way. "
                "Do NOT ask for email or platform yet."
            )
        elif not state.get("lead_email"):
            name = state["lead_name"]
            context_block = (
                f"[SYSTEM NOTE]: We have the user's name ({name}). "
                "Now ask for their email address."
            )
        elif not state.get("lead_platform"):
            context_block = (
                "[SYSTEM NOTE]: We have name and email. "
                "Now ask which creator platform they use (YouTube, Instagram, TikTok, etc.)."
            )
    elif state.get("rag_context"):
        context_block = (
            f"[KNOWLEDGE BASE CONTEXT - AUTHORITATIVE DATA]:\n"
            f"{state['rag_context']}\n\n"
            "INSTRUCTION: The above is AutoStream's OFFICIAL knowledge base. "
            "Answer the user's question DIRECTLY and SPECIFICALLY using this data. "
            "Do NOT say you lack information — all the information you need is above. "
            "Mention specific prices, features, and policies from the context."
        )

    # Assemble messages for the LLM
    messages_to_send: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]

    if context_block:
        messages_to_send.append(SystemMessage(content=context_block))

    messages_to_send.extend(state["messages"])

    response = llm.invoke(messages_to_send)

    return {**state, "messages": [response]}


# ---------------------------------------------------------------------------
# Conditional Routing
# ---------------------------------------------------------------------------

def _route_after_classify(state: AgentState) -> str:
    """Route after intent classification."""
    if state.get("lead_collection_active") and not state.get("lead_captured"):
        return "lead_qualify"
    intent = state.get("intent", "other")
    if intent == "product_inquiry":   # Only RAG for actual product questions
        return "rag"
    if intent == "high_intent":
        return "lead_qualify"
    return "respond"  # greeting and other go straight to respond


def _route_after_qualify(state: AgentState) -> str:
    """Route after lead qualification – decide if we can capture now."""
    if (
        state.get("lead_name")
        and state.get("lead_email")
        and state.get("lead_platform")
        and not state.get("lead_captured")
    ):
        return "capture"
    return "respond"


# ---------------------------------------------------------------------------
# Build the LangGraph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """Construct and compile the LangGraph state machine."""

    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("classify", classify_node)
    graph.add_node("rag",      rag_node)
    graph.add_node("lead_qualify", lead_qualify_node)
    graph.add_node("capture",  capture_node)
    graph.add_node("respond",  respond_node)

    # Entry point
    graph.set_entry_point("classify")

    # Edges
    graph.add_conditional_edges(
        "classify",
        _route_after_classify,
        {
            "rag":          "rag",
            "lead_qualify": "lead_qualify",
            "respond":      "respond",
        },
    )

    graph.add_edge("rag", "respond")

    graph.add_conditional_edges(
        "lead_qualify",
        _route_after_qualify,
        {
            "capture": "capture",
            "respond": "respond",
        },
    )

    graph.add_edge("capture", "respond")
    graph.add_edge("respond", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Public helper – single turn
# ---------------------------------------------------------------------------

def run_turn(graph, state: AgentState, user_input: str) -> tuple[AgentState, str]:
    """
    Feed one user message into the graph and return the updated state + reply.

    Args:
        graph:      Compiled LangGraph instance.
        state:      Current AgentState dict.
        user_input: The user's text message.

    Returns:
        (new_state, agent_reply_text)
    """
    state["messages"] = list(state.get("messages", [])) + [
        HumanMessage(content=user_input)
    ]

    new_state = graph.invoke(state)

    # Extract latest AI message
    last_ai = next(
        (m for m in reversed(new_state["messages"]) if isinstance(m, AIMessage)),
        None,
    )
    reply = last_ai.content if last_ai else "I'm sorry, something went wrong."
    return new_state, reply
