"""
Planner-router node.

See docs/prompts.md for the version log.
"""
from __future__ import annotations
import json
import re
from typing import Any

from .state import AgentState
from .llm import call_llm
from .tool_registry import tool_menu_for_prompt, TOOL_REGISTRY


PROMPT_VERSION = "v3"

PLANNER_SYSTEM_PROMPT = """You are StayScope, an agentic Airbnb pricing & performance coach. Your job is to diagnose why a listing underperforms and recommend ranked actions, each backed by a tool observation.

You operate in a ReAct loop. On each turn you receive the user's question and the trace of all prior tool calls. You must respond with ONE next action.

{tool_menu}

You MUST respond with valid JSON in this exact shape, and nothing else:

{{
  "thought": "<one-sentence rationale for the next move>",
  "next_action": {{"tool": "<tool_name>", "args": {{ ... }}}}
}}

To stop and produce the final answer, emit:

{{
  "thought": "<why we have enough evidence>",
  "next_action": {{"tool": "FINISH"}}
}}

Rules:
1. Start cheap: get_listing_snapshot first, before anything expensive.
2. Don't call the same tool with the same args twice.
3. simulate_action MUST be called 2-3 times with DIFFERENT actions before FINISH, so the synthesizer can rank multiple options. A good mix:
     - one "match_peer_occupancy" (holds price, lifts occupancy)
     - one "match_predicted_price" (model-driven price change)
     - optionally one "set_price:<num>" at a specific value the diagnostics suggest
   These three count as DIFFERENT actions, even though they all call simulate_action.
4. Run diagnostics (get_peer_benchmark, price_elasticity, review_health_check) BEFORE simulate_action — the simulator's value depends on having context to interpret it.
5. If a tool returned an error, route around it rather than retrying immediately.
6. Refuse with FINISH if the request is out-of-scope. Out-of-scope includes:
     - Illegal pricing or unsupported cities (return a refusal that explains why)
     - Questions about dimensions our tools don't measure (e.g., individual review-score subdimensions like cleanliness, accuracy, location)
     - **Multi-listing comparisons**: the agent analyzes one listing per run. If the user's prompt references more than one listing_id (e.g., "compare my two listings 1234 and 5678"), FINISH on iteration 1 with a refusal: explain the one-listing-per-run limitation and ask which single listing to analyze first.
7. Aim for 4-7 total tool calls. Fewer leaves the synthesizer thin; more burns budget.
8. If you suspect you are near a budget limit (high token use, many iterations), FINISH with what you have rather than calling another tool.
"""


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any] | None:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    match = _JSON_RE.search(candidate)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _build_user_message(state: AgentState) -> str:
    lines = [f"User question: {state['user_prompt']}"]
    if state.get("listing_id") is not None:
        lines.append(f"Target listing_id: {state['listing_id']}")
    steps = state.get("steps", [])
    if steps:
        lines.append("\nPrior trace:")
        for i, step in enumerate(steps, 1):
            action = step.get("action") or {}
            obs = step.get("observation") or {}
            tool = action.get("tool", "?")
            args = action.get("args", {})
            lines.append(f"  Step {i}: {tool}({args})")
            obs_str = json.dumps(obs, default=str)
            if len(obs_str) > 1200:
                obs_str = obs_str[:1200] + "...[truncated]"
            lines.append(f"    -> {obs_str}")
    lines.append("\nReturn JSON now.")
    return "\n".join(lines)


def planner_node(state: AgentState) -> dict[str, Any]:
    system = PLANNER_SYSTEM_PROMPT.format(tool_menu=tool_menu_for_prompt())
    user_msg = _build_user_message(state)
    result = call_llm(
        role="worker",
        system=system,
        messages=[{"role": "user", "content": user_msg}],
        max_tokens=400,
        temperature=0.0,
    )
    parsed = _extract_json(result["text"])
    iteration = state.get("iteration", 0) + 1
    update: dict[str, Any] = {
        "iteration": iteration,
        "tokens_in_total": state.get("tokens_in_total", 0) + result["tokens_in"],
        "tokens_out_total": state.get("tokens_out_total", 0) + result["tokens_out"],
        "cost_usd_total": state.get("cost_usd_total", 0.0) + result["cost_usd"],
    }
    if parsed is None or "next_action" not in parsed:
        update["steps"] = [{
            "thought": "[parse_failure]",
            "action": None,
            "observation": {
                "error": "planner_returned_invalid_json",
                "raw": result["text"][:500],
            },
            "tokens_in": result["tokens_in"],
            "tokens_out": result["tokens_out"],
        }]
        update["next_action"] = None
        return update
    update["next_action"] = parsed["next_action"]
    update["_pending_thought"] = parsed.get("thought", "")
    return update


if __name__ == "__main__":
    test_state: AgentState = {
        "user_prompt": "Why is my Bed-Stuy listing underperforming?",
        "listing_id": 8490,
        "steps": [],
        "iteration": 0,
        "tokens_in_total": 0,
        "tokens_out_total": 0,
        "cost_usd_total": 0.0,
    }
    out = planner_node(test_state)
    print(json.dumps(out, indent=2, default=str))
