# AutoStream – Social-to-Lead Agentic Workflow

> **ML Intern Assignment · ServiceHive · Inflx Platform**

A production-grade Conversational AI Agent that converts social media conversations into qualified business leads using **LangGraph**, **Gemini 1.5 Flash**, and a local RAG knowledge base.

<img width="558" height="421" alt="image" src="https://github.com/user-attachments/assets/96177960-cde9-40ed-adaf-29f08e1fdd1c" />

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [How to Run Locally](#how-to-run-locally)
3. [Architecture Explanation](#architecture-explanation)
4. [Agent Capabilities](#agent-capabilities)
5. [WhatsApp Deployment via Webhooks](#whatsapp-deployment-via-webhooks)
6. [Demo Conversation](#demo-conversation)

---

## Project Structure

```
autostream-agent/
├── main.py              # CLI entry point – interactive conversation loop
├── agent.py             # LangGraph graph, nodes, routing logic
├── tools.py             # RAG retrieval + mock_lead_capture tool
├── knowledge_base.json  # Local RAG knowledge base (pricing, policies, FAQs)
├── requirements.txt     # Pinned Python dependencies
├── .env.example         # Environment variable template
├── .gitignore
└── README.md
```

---

## How to Run Locally

### Prerequisites

- Python 3.9 or higher
- A free [Google AI Studio](https://aistudio.google.com/) API key for Gemini 1.5 Flash

### Step 1 – Clone the repository

```bash
git clone https://github.com/<your-username>/autostream-agent.git
cd autostream-agent
```

### Step 2 – Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 – Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 – Configure environment variables

```bash
# Copy the template
cp .env.example .env

# Open .env and paste your Gemini API key
# GOOGLE_API_KEY=AIza...
```

> Get a free key at: https://aistudio.google.com/app/apikey

### Step 5 – Run the agent

```bash
python main.py
```

You will see an interactive terminal chat interface. Type your message and press **Enter**.

---

## Architecture Explanation

### Why LangGraph?

LangGraph was chosen over AutoGen because this project requires a **deterministic, multi-step conversation flow** with strict conditional routing — not open-ended multi-agent collaboration. LangGraph models the workflow as a compiled **directed acyclic graph (DAG)** of nodes, giving us:

- **Explicit state transitions**: Every routing decision (intent → RAG vs. lead collection) is auditable code, not an LLM free-form choice.
- **Typed state**: The `AgentState` TypedDict schema enforces what data exists at every node, preventing silent field corruption across turns.
- **Compiled graph**: `graph.compile()` validates the entire topology before the first user message, catching wiring errors at startup rather than mid-conversation.

### How State is Managed

A single `AgentState` dictionary is threaded through every node and passed back to `main.py` after each turn. It persists:

| Field | Purpose |
|---|---|
| `messages` | Full conversation history (append-only via `add_messages`) |
| `intent` | Current-turn classification result |
| `rag_context` | Knowledge-base chunks retrieved for the query |
| `lead_collection_active` | Whether we are in lead-gathering mode |
| `lead_name / email / platform` | Incrementally collected lead fields |
| `lead_captured` | Flag set after `mock_lead_capture()` fires |

This design means the agent **never forgets context** across 5–6 turns. The `messages` list carries the full dialogue, and the explicit lead fields prevent the LLM from skipping ahead or firing the capture tool prematurely.

### Graph Flow

```
__start__
    │
    ▼
classify_node          ← Zero-shot intent classification (Gemini)
    │
    ├─ product_inquiry / greeting ──▶ rag_node ──▶ respond_node
    │
    ├─ high_intent ──────────────────▶ lead_qualify_node
    │                                       │
    │   (if lead_collection_active)         ├─ all 3 fields? ──▶ capture_node ──▶ respond_node
    │                                       └─ else ──────────────────────────▶ respond_node
    │
    └─ other ────────────────────────────────────────────────▶ respond_node
```

---

## Agent Capabilities

### 3.1 Intent Identification

The `classify_node` uses a zero-shot Gemini prompt to classify intent into:

| Label | Example Trigger |
|---|---|
| `greeting` | "Hi!", "Hey there" |
| `product_inquiry` | "What's the difference between Basic and Pro?" |
| `high_intent` | "I want to try the Pro plan for my YouTube channel" |
| `other` | Off-topic messages |

### 3.2 RAG-Powered Knowledge Retrieval

`retrieve_knowledge()` in `tools.py`:
1. Loads `knowledge_base.json` (pricing, features, policies, FAQs).
2. Flattens the JSON into text chunks (one chunk per plan / policy / FAQ).
3. Scores each chunk using **keyword overlap** against the user query.
4. Returns the top-3 chunks as formatted context injected into the LLM system prompt.

No external vector database is needed — the KB is small enough for in-process scoring, keeping the project dependency-free and runnable offline.

### 3.3 Tool Execution – Lead Capture

The `mock_lead_capture(name, email, platform)` function is called **only** inside `capture_node`, which is only reached when all three fields are non-null in the state. The routing logic in `_route_after_qualify()` enforces this constraint at the graph level — the LLM cannot trigger the tool directly.

```python
def mock_lead_capture(name: str, email: str, platform: str) -> str:
    print(f"Lead captured successfully: {name}, {email}, {platform}")
    ...
```

---

## WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp, the following architecture would be used:

### Overview

```
WhatsApp User
     │
     │  (sends message)
     ▼
WhatsApp Business API (Meta Cloud API)
     │
     │  POST /webhook  (JSON payload with message body)
     ▼
FastAPI / Flask Webhook Server (your VPS / cloud)
     │
     │  1. Verify webhook signature (X-Hub-Signature-256)
     │  2. Extract sender phone number + message text
     │  3. Look up or create AgentState for this phone number
     │  4. Call run_turn(graph, state, user_message)
     │  5. Persist new state to Redis / DB keyed by phone number
     │  6. POST reply back to WhatsApp via Graph API
     ▼
WhatsApp User receives AI reply
```

### Key Implementation Steps

1. **Register a Meta App** at [developers.facebook.com](https://developers.facebook.com/) and enable the WhatsApp Business API product.

2. **Create a webhook endpoint** (e.g., `/webhook`) on a public HTTPS URL (use Ngrok for local testing):

```python
from fastapi import FastAPI, Request
import httpx, json, redis

app = FastAPI()
r = redis.Redis()          # State store
GRAPH = build_graph()      # Compiled once at startup

@app.post("/webhook")
async def whatsapp_webhook(request: Request):
    body = await request.json()
    entry   = body["entry"][0]["changes"][0]["value"]
    message = entry["messages"][0]
    phone   = message["from"]
    text    = message["text"]["body"]

    # Load persisted state (or create fresh)
    raw   = r.get(phone)
    state = json.loads(raw) if raw else _initial_state()

    # Run one agent turn
    state, reply = run_turn(GRAPH, state, text)

    # Persist updated state
    r.set(phone, json.dumps(state, default=str))

    # Send reply back to the user
    await _send_whatsapp_message(phone, reply)
    return {"status": "ok"}
```

3. **State persistence**: Replace the in-memory dict with Redis (`r.get` / `r.set`) so state survives server restarts and supports concurrent users.

4. **Signature verification**: Validate `X-Hub-Signature-256` on every incoming webhook to prevent spoofed requests.

5. **Session timeout**: Set a Redis TTL (e.g., 24 hours) on each state key so abandoned conversations auto-reset.

6. **Phone-number keying**: Each unique phone number maps to its own `AgentState`, enabling true multi-user support with no state bleed between conversations.

---

## Demo Conversation

```
You:  Hi, tell me about your pricing.
Aria: Hey there! 👋 AutoStream has two plans:
      • Basic – $29/month: 10 videos/month, 720p export, email support.
      • Pro   – $79/month: Unlimited videos, 4K, AI captions, 24/7 support.
      Which one sounds right for you?

You:  That sounds good, I want to try the Pro plan for my YouTube channel.
Aria: Awesome! I'd love to get you set up on the Pro plan. 🎉
      Could I start with your full name?

You:  John Smith
Aria: Great to meet you, John! What's your email address?

You:  john@example.com
Aria: Perfect! And which platform do you primarily create on —
      YouTube, Instagram, TikTok, or another?

You:  YouTube
Aria: Fantastic! You're all set, John. I've saved your details and
      our team will reach out to john@example.com shortly. Welcome aboard! 🚀

[console] Lead captured successfully: John Smith, john@example.com, YouTube
```

---

## License

MIT – built for the ServiceHive / Inflx ML Intern Assignment.
