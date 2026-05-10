"""
End-to-end CLI runner.

Usage:
    python -m stayscope.agent.run <listing_id> "<user prompt>"
"""
from __future__ import annotations
import sys
import json
from pathlib import Path
from datetime import datetime, timezone

from .graph import build_graph
from .state import AgentState
from .planner import PROMPT_VERSION


RUNS_DIR = Path(__file__).resolve().parent.parent.parent / "runs"


def run_agent(listing_id: int, prompt: str) -> AgentState:
    graph = build_graph()
    initial: AgentState = {
        "user_prompt": prompt,
        "listing_id": listing_id,
        "steps": [],
        "iteration": 0,
        "tokens_in_total": 0,
        "tokens_out_total": 0,
        "cost_usd_total": 0.0,
    }
    # Loop budget: 6 max iters × ~4 nodes per iter (guard → planner → dispatch → guard...) = 24.
    # Plus synthesizer at end. 50 gives generous buffer.
    final = graph.invoke(initial, config={"recursion_limit": 50})
    return final


def save_trace(final: AgentState) -> Path:
    RUNS_DIR.mkdir(exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RUNS_DIR / f"{ts}_{final.get('listing_id')}_{PROMPT_VERSION}.json"
    payload = {k: v for k, v in final.items() if not k.startswith("_")}
    payload["prompt_version"] = PROMPT_VERSION
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def main() -> None:
    if len(sys.argv) < 3:
        print('Usage: python -m stayscope.agent.run <listing_id> "<prompt>"')
        sys.exit(2)
    listing_id = int(sys.argv[1])
    prompt = sys.argv[2]
    print(f"Running agent on listing {listing_id} (prompt {PROMPT_VERSION})...")
    print(f"Prompt: {prompt}\n")
    final = run_agent(listing_id, prompt)
    print("=" * 60)
    print(f"OUTCOME: {final.get('outcome', 'success')}")
    print(f"Iterations: {final.get('iteration')}")
    print(f"Tokens: in={final.get('tokens_in_total')}, out={final.get('tokens_out_total')}")
    print(f"Cost: ${final.get('cost_usd_total', 0):.4f}")
    print("=" * 60)
    print()
    print("FINAL ANSWER:")
    print(final.get("final_answer", "(no answer produced)"))
    print()
    path = save_trace(final)
    print(f"Full trace saved to: {path}")


if __name__ == "__main__":
    main()
