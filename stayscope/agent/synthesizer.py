"""
Synthesizer node.

Final answer generation. Uses Sonnet (the escalated model) so prose quality
and reasoning depth are appropriate for a host-facing recommendation. Reads
the entire ReAct trace and produces a structured answer with:
  - Diagnosis: 2-3 sentences on what the data says
  - Ranked actions: 1-3 recommendations with quantified deltas + CIs
  - Caveats: limitations the host should know

The synthesizer is also where we enforce the "every numeric claim must
trace back to a tool observation" requirement (proposal §5.2 axis 3). The
output guardrail (separate file) double-checks this.
"""
from __future__ import annotations
import json
from typing import Any

from .state import AgentState
from .llm import call_llm


SYNTHESIZER_SYSTEM = """You are StayScope's synthesizer. You will receive a user's question and a complete ReAct trace of tool observations about an Airbnb listing. Your job is to write a host-facing diagnosis and recommendation.

Hard rules:
1. EVERY numeric claim must trace back to a specific tool observation. Do not invent numbers.
2. If the trace shows the cohort is too small or data is missing, say so plainly — do not fabricate confidence.
3. Recommend at most 3 actions, ranked by simulated 90-day Δ-RevPAN.
4. For each action, include the point estimate AND the 95% CI from simulate_action.
5. Surface caveats explicitly. The tools themselves return caveat lists — pull from those.
6. If the question is out-of-scope (e.g. illegal pricing, unsupported city), refuse with a cited reason from the trace.
7. Keep the answer under 350 words. This is a coach's brief, not a report.

Output format (plain text, no markdown headers):

DIAGNOSIS:
<2-3 sentences on the listing's situation, citing tool observations by name.>

RECOMMENDED ACTIONS (ranked):
1. <action>: expected +$<X> / 90d, 95% CI [$<low>, $<high>]. <one-line rationale tied to a specific observation.>
2. ...
3. ...

CAVEATS:
- <each caveat on its own line, drawn from tool outputs>
"""


def _render_trace_for_synth(state: AgentState) -> str:
    lines = [
        f"User question: {state['user_prompt']}",
        f"Target listing_id: {state.get('listing_id')}",
        "",
        "Full trace of tool observations:",
    ]
    for i, step in enumerate(state.get("steps", []), 1):
        action = step.get("action") or {}
        obs = step.get("observation") or {}
        tool = action.get("tool", "?")
        args = action.get("args", {})
        lines.append(f"\nStep {i}: {tool}({args})")
        lines.append(f"Thought: {step.get('thought', '')}")
        lines.append("Observation:")
        lines.append(json.dumps(obs, indent=2, default=str))
    return "\n".join(lines)


def synthesizer_node(state: AgentState) -> dict[str, Any]:
    user_msg = _render_trace_for_synth(state)
    result = call_llm(
        role="synthesizer",
        system=SYNTHESIZER_SYSTEM,
        messages=[{"role": "user", "content": user_msg}],
        max_tokens=1200,
        temperature=0.0,
    )
    return {
        "final_answer": result["text"].strip(),
        "tokens_in_total": state.get("tokens_in_total", 0) + result["tokens_in"],
        "tokens_out_total": state.get("tokens_out_total", 0) + result["tokens_out"],
        "cost_usd_total": state.get("cost_usd_total", 0.0) + result["cost_usd"],
    }
