"""
Guardrails.

Hard caps that fire before the next LLM call. Implemented as a pure function
that inspects state and returns either "ok" or one of the outcome strings.

Limits (revised 2026-05-10 after v2 prompt revision):
    max_iterations    = 8   (was 6; raised to accommodate multi-sim rule)
    max_tokens_per_run = 40_000
    max_usd_per_run    = $0.50

These are coded checks, not prompt instructions. The proposal calls this
out specifically: "FinOps invariant, must never depend on model cooperation."
"""
from __future__ import annotations
from typing import Literal

from .state import AgentState

MAX_ITERATIONS = 8
MAX_TOKENS = 40_000
MAX_USD = 0.50


GuardOutcome = Literal[
    "ok",
    "kill_switch_iter",
    "kill_switch_tokens",
    "kill_switch_cost",
]


def check_guardrails(state: AgentState) -> GuardOutcome:
    if state.get("iteration", 0) >= MAX_ITERATIONS:
        return "kill_switch_iter"
    tokens = state.get("tokens_in_total", 0) + state.get("tokens_out_total", 0)
    if tokens >= MAX_TOKENS:
        return "kill_switch_tokens"
    if state.get("cost_usd_total", 0.0) >= MAX_USD:
        return "kill_switch_cost"
    return "ok"
