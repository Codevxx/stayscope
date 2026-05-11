"""
Agent state.

State is the TypedDict that LangGraph passes between nodes. Every node
reads from it and returns a partial dict that gets merged into the next
state by LangGraph's reducer.

We deliberately keep state JSON-serializable so traces can be dumped
straight to disk for the eval pipeline.
"""
from __future__ import annotations
from typing import TypedDict, Annotated, Any
import operator


def _merge_steps(left: list, right: list) -> list:
    """Reducer: append new steps onto existing ones."""
    return left + right


class AgentState(TypedDict, total=False):
    # --- Input ---
    user_prompt: str
    listing_id: int | None

    # --- ReAct trace, built up across iterations ---
    steps: Annotated[list[dict[str, Any]], _merge_steps]

    # --- Final output ---
    final_answer: str

    # --- Control plane: iteration & cost tracking ---
    iteration: int
    tokens_in_total: int
    tokens_out_total: int
    cost_usd_total: float

    # --- Routing decision from planner ---
    next_action: dict[str, Any] | None  # {"tool": ..., "args": {...}} or {"tool": "FINISH"}

    # --- Carry the planner's thought from planner_node to dispatch_node ---
    # Declared in the schema so LangGraph doesn't drop it during reduction.
    _pending_thought: str

    # --- Termination cause ---
    outcome: str  # success | kill_switch_* | tool_failure | refused
    error_message: str | None
