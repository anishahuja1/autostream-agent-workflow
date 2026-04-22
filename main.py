"""
main.py – Entry point for the AutoStream Social-to-Lead Agentic Workflow.

Usage:
    python main.py

Environment variables (set in .env):
    GOOGLE_API_KEY=<your Gemini API key>
"""

from __future__ import annotations

import os
import sys
from dotenv import load_dotenv

# Load .env before importing agent (which reads GOOGLE_API_KEY)
load_dotenv()

from agent import build_graph, run_turn, AgentState

# ---------------------------------------------------------------------------
# ANSI colour helpers (gracefully disabled on Windows if colours not supported)
# ---------------------------------------------------------------------------

def _supports_color() -> bool:
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


RESET  = "\033[0m"   if _supports_color() else ""
BOLD   = "\033[1m"   if _supports_color() else ""
CYAN   = "\033[96m"  if _supports_color() else ""
GREEN  = "\033[92m"  if _supports_color() else ""
YELLOW = "\033[93m"  if _supports_color() else ""
MAGENTA= "\033[95m"  if _supports_color() else ""
RED    = "\033[91m"  if _supports_color() else ""


def print_banner() -> None:
    banner = f"""
{CYAN}{BOLD}+==============================================================+
|       AutoStream - Social-to-Lead Agentic Workflow           |
|          Powered by LangGraph + Gemini 1.5 Flash             |
+==============================================================+{RESET}

{YELLOW}Type your message and press Enter.  Type 'quit' or 'exit' to stop.{RESET}
"""
    print(banner)


def print_user(text: str) -> None:
    print(f"\n{GREEN}{BOLD}You  >{RESET}  {text}")


def print_agent(text: str) -> None:
    print(f"\n{MAGENTA}{BOLD}Aria >{RESET} {text}\n")


def print_status(label: str, value: str) -> None:
    print(f"  {CYAN}[{label}]{RESET} {value}")


def print_divider() -> None:
    print(f"{CYAN}{'-' * 66}{RESET}")


# ---------------------------------------------------------------------------
# Initial agent state factory
# ---------------------------------------------------------------------------

def _initial_state() -> AgentState:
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


# ---------------------------------------------------------------------------
# Main conversation loop
# ---------------------------------------------------------------------------

def main() -> None:
    print_banner()

    # Build the LangGraph once and reuse across turns
    try:
        graph = build_graph()
    except EnvironmentError as exc:
        print(f"{RED}Error:{RESET} {exc}")
        sys.exit(1)

    state = _initial_state()
    turn_number = 0

    while True:
        # ------------------------------------------------------------------
        # Read user input
        # ------------------------------------------------------------------
        try:
            user_input = input(f"{GREEN}You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{YELLOW}Session ended. Goodbye!{RESET}")
            break

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit", "bye", "q"}:
            print(f"\n{MAGENTA}Aria:{RESET} It was great chatting with you! "
                  "Feel free to come back any time. Goodbye!\n")
            break

        turn_number += 1
        print_divider()

        # ------------------------------------------------------------------
        # Run one graph turn
        # ------------------------------------------------------------------
        try:
            state, reply = run_turn(graph, state, user_input)
        except Exception as exc:
            print(f"{RED}Agent error:{RESET} {exc}")
            # Reset to last good state (state unchanged)
            continue

        # ------------------------------------------------------------------
        # Print reply and debug metadata
        # ------------------------------------------------------------------
        print_agent(reply)

        # Show a compact state summary for transparency / grading
        print_status("Turn",    str(turn_number))
        print_status("Intent",  state.get("intent", "--"))
        print_status("Lead?",   "[CAPTURED]" if state.get("lead_captured")
                                else ("[collecting]" if state.get("lead_collection_active")
                                else "--"))
        if state.get("lead_collection_active") and not state.get("lead_captured"):
            collected = []
            if state.get("lead_name"):     collected.append(f"name={state['lead_name']}")
            if state.get("lead_email"):    collected.append(f"email={state['lead_email']}")
            if state.get("lead_platform"): collected.append(f"platform={state['lead_platform']}")
            if collected:
                print_status("Collected", ", ".join(collected))
        print_divider()


if __name__ == "__main__":
    main()
