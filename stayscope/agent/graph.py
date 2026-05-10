"""
LangGraph assembly.

Topology:

    START ─▶ [guard]
              │
        ┌─────┴─────┐
       ok          kill
        │           │
        ▼           ▼
    [planner]   [kill_switch] ─▶ END
        │
        ▼
    [dispatch]
        │
   ┌────┴────────┐
  FINISH         continue
   │              │
   ▼              ▼
[synthesizer]  back to [guard]
   │
   ▼
  END

[guard] is checked on EVERY iteration of the loop — that's the FinOps
invariant from the proposal: "must never depend on model cooperation."
"""
from __future__ import annotations
from typing import Any
from langgraph.graph import StateGraph, START, END

from .state import AgentState
from .planner import planner_node
from .dispatch import dispatch_node
from .synthesizer import synthesizer_node
from .guardrails import check_guardrails


def guard_node(state: AgentState) -> dict[str, Any]:
    """No-op pass-through; routing happens in the conditional edge below."""
    return {}


def guard_router(state: AgentState) -> str:
    return "ok" if check_guardrails(state) == "ok" else "kill"


def post_dispatch_router(state: AgentState) -> str:
    steps = state.get("steps", [])
    if steps:
        last = steps[-1]
        action = last.get("action") or {}
        if action.get("tool") == "FINISH":
            return "synthesize"
    return "loop"


def kill_switch_node(state: AgentState) -> dict[str, Any]:
    outcome = check_guardrails(state)
    reasons = {
        "kill_switch_iter": "Reached the maximum of 6 iterations without converging.",
        "kill_switch_tokens": "Reached the maximum token budget for one run.",
        "kill_switch_cost": "Reached the maximum cost budget ($0.50) for one run.",
    }
    msg = reasons.get(outcome, "Stopped by an unspecified guardrail.")
    return {
        "outcome": outcome,
        "final_answer": (
            f"I couldn't complete this diagnosis within the run budget. {msg} "
            f"Try a more specific question or a different listing."
        ),
    }


def build_graph():
    g = StateGraph(AgentState)

    g.add_node("guard", guard_node)
    g.add_node("planner", planner_node)
    g.add_node("dispatch", dispatch_node)
    g.add_node("synthesizer", synthesizer_node)
    g.add_node("kill_switch", kill_switch_node)

    # Every loop entry passes through guard
    g.add_edge(START, "guard")
    g.add_conditional_edges(
        "guard",
        guard_router,
        {"ok": "planner", "kill": "kill_switch"},
    )
    g.add_edge("planner", "dispatch")
    g.add_conditional_edges(
        "dispatch",
        post_dispatch_router,
        {"loop": "guard", "synthesize": "synthesizer"},
    )
    g.add_edge("synthesizer", END)
    g.add_edge("kill_switch", END)

    return g.compile()
