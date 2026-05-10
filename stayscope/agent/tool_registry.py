"""
Tool registry.

Maps the names the LLM may emit to the actual Python callables. The agent's
dispatch node looks tools up here, validates args, and calls them.

This is the only place that knows the mapping; the planner sees only the
descriptions, and the synthesizer sees only the structured outputs.
"""
from __future__ import annotations
from typing import Any, Callable

from stayscope.tools import (
    get_listing_snapshot,
    get_peer_benchmark,
    price_elasticity,
    review_health_check,
    simulate_action,
)


# Each entry: {name: {"fn": callable, "args_schema": {arg_name: type_hint_str}, "description": str}}
# Keep descriptions tight — they go into the planner's system prompt as the
# tool menu, so token count matters.
TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "get_listing_snapshot": {
        "fn": get_listing_snapshot,
        "args_schema": {"listing_id": "int"},
        "description": (
            "Fetch a single listing's facts: price, occupancy_365, reviews, "
            "neighborhood, room_type. Cheapest tool — call first to ground."
        ),
    },
    "get_peer_benchmark": {
        "fn": get_peer_benchmark,
        "args_schema": {"listing_id": "int"},
        "description": (
            "Build a peer cohort (same neighbourhood + room_type) and return "
            "p25/p50/p75 for price, occupancy, reviews_per_month, plus the "
            "target's gaps vs. cohort medians."
        ),
    },
    "price_elasticity": {
        "fn": price_elasticity,
        "args_schema": {"listing_id": "int"},
        "description": (
            "Cross-sectional hedonic OLS: log(price) ~ log(reviews) + neighbourhood + room_type. "
            "Returns predicted price, residual, and a 1-SE price band. Use this when "
            "you need to know if the listing is over- or under-priced vs. model."
        ),
    },
    "review_health_check": {
        "fn": review_health_check,
        "args_schema": {"listing_id": "int"},
        "description": (
            "Three review-side diagnostics: velocity z-test vs. cohort, "
            "momentum (LTM vs. lifetime rate), and dormancy days. Use this "
            "when reviews/demand might be the driver."
        ),
    },
    "simulate_action": {
        "fn": simulate_action,
        "args_schema": {"action": "str", "listing_id": "int"},
        "description": (
            "Counterfactual 90-day Δ-RevPAN with bootstrap 95% CI. Actions: "
            "'match_peer_occupancy', 'match_predicted_price', 'set_price:<num>'. "
            "Call this LAST, after diagnostics, to quantify recommended actions."
        ),
    },
}


def tool_menu_for_prompt() -> str:
    """Render the registry as a compact menu for the planner system prompt."""
    lines = ["Available tools (call by name with structured args):"]
    for name, meta in TOOL_REGISTRY.items():
        args_str = ", ".join(f"{k}: {v}" for k, v in meta["args_schema"].items())
        lines.append(f"  - {name}({args_str}): {meta['description']}")
    return "\n".join(lines)


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Look up and call a tool with validated args. Returns the tool's output dict
    or a structured error dict.
    """
    if name not in TOOL_REGISTRY:
        return {"error": "unknown_tool", "tool": name, "available": list(TOOL_REGISTRY)}

    entry = TOOL_REGISTRY[name]
    fn: Callable = entry["fn"]
    schema = entry["args_schema"]

    # Validate that required args are present and coerce types where useful
    cleaned: dict[str, Any] = {}
    for arg_name, type_hint in schema.items():
        if arg_name not in args:
            return {
                "error": "missing_argument",
                "tool": name,
                "missing": arg_name,
                "expected_args": list(schema),
            }
        value = args[arg_name]
        if type_hint == "int":
            try:
                cleaned[arg_name] = int(value)
            except (TypeError, ValueError):
                return {
                    "error": "bad_argument_type",
                    "tool": name,
                    "arg": arg_name,
                    "expected": type_hint,
                    "got": repr(value),
                }
        else:
            cleaned[arg_name] = value

    try:
        return fn(**cleaned)
    except Exception as e:
        return {"error": "tool_execution_failed", "tool": name, "message": str(e)}


if __name__ == "__main__":
    print(tool_menu_for_prompt())
    print()
    print("=== dispatch_tool smoke test ===")
    print(dispatch_tool("get_listing_snapshot", {"listing_id": 8490}))
    print()
    print("=== unknown tool ===")
    print(dispatch_tool("rm_minus_rf", {"path": "/"}))
    print()
    print("=== missing arg ===")
    print(dispatch_tool("get_listing_snapshot", {}))
