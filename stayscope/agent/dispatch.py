"""
Dispatch node.

Reads `next_action` from state, looks the tool up in the registry, runs it,
and appends a complete step (thought, action, observation) to the trace.
"""
from __future__ import annotations
from typing import Any
import time

from .state import AgentState
from .tool_registry import dispatch_tool


def dispatch_node(state: AgentState) -> dict[str, Any]:
    """Execute the planner's chosen tool. Returns a partial state update."""
    next_action = state.get("next_action")
    pending_thought = state.get("_pending_thought", "")

    if not next_action or not isinstance(next_action, dict):
        return {
            "steps": [{
                "thought": pending_thought,
                "action": None,
                "observation": {"error": "no_next_action_in_state"},
                "latency_ms": 0,
            }],
            "_pending_thought": None,
        }

    tool = next_action.get("tool")
    args = next_action.get("args", {}) or {}

    if tool == "FINISH":
        # Planner is signalling termination; record the step but do nothing else
        return {
            "steps": [{
                "thought": pending_thought,
                "action": {"tool": "FINISH", "args": {}},
                "observation": {"info": "planner_requested_finish"},
                "latency_ms": 0,
            }],
            "_pending_thought": None,
        }

    t0 = time.perf_counter()
    observation = dispatch_tool(tool, args)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    return {
        "steps": [{
            "thought": pending_thought,
            "action": {"tool": tool, "args": args},
            "observation": observation,
            "latency_ms": latency_ms,
        }],
        "_pending_thought": None,
    }


if __name__ == "__main__":
    import json
    test_state: AgentState = {
        "user_prompt": "test",
        "listing_id": 8490,
        "steps": [],
        "next_action": {"tool": "get_listing_snapshot", "args": {"listing_id": 8490}},
        "_pending_thought": "Ground first with a snapshot.",
    }
    out = dispatch_node(test_state)
    print(json.dumps(out, indent=2, default=str))
