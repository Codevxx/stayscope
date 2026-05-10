"""
Trace schema. THIS IS THE CONTRACT between the agent (your side) and the
evaluation pipeline (your partner's side). Lock this before either of you
writes anything against the format.

Design notes:
  - One AgentRun per user prompt (one full diagnosis)
  - steps[] is the ReAct trace; each step has thought, action, observation
  - final_answer is the host-facing string
  - metadata carries everything FinOps and the judge need
  - outcome is one of: success | kill_switch_iter | kill_switch_tokens |
    kill_switch_cost | tool_failure | refused
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Literal
import json
import uuid
from datetime import datetime, timezone


Outcome = Literal[
    "success",
    "kill_switch_iter",
    "kill_switch_tokens",
    "kill_switch_cost",
    "tool_failure",
    "refused",
]


@dataclass
class ToolCall:
    tool: str                       # e.g. "get_listing_snapshot"
    args: dict[str, Any]            # validated args


@dataclass
class Step:
    thought: str                    # planner's reasoning for this step
    action: ToolCall | None         # None on terminal/synthesis step
    observation: dict[str, Any]     # tool's structured return
    latency_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass
class RunMetadata:
    model_worker: str               # e.g. "claude-haiku-4-5"
    model_synthesizer: str          # e.g. "claude-sonnet-4-5"
    model_judge: str = "gpt-4.1"
    iterations: int = 0
    tokens_in_total: int = 0
    tokens_out_total: int = 0
    cost_usd: float = 0.0
    duration_ms: int = 0
    outcome: Outcome = "success"
    error_message: str | None = None


@dataclass
class AgentRun:
    user_prompt: str
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    metadata: RunMetadata = field(default_factory=lambda: RunMetadata("", ""))
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(asdict(self), indent=indent, default=str)

    @classmethod
    def from_json(cls, s: str) -> "AgentRun":
        d = json.loads(s)
        steps = [
            Step(
                thought=st["thought"],
                action=ToolCall(**st["action"]) if st.get("action") else None,
                observation=st["observation"],
                latency_ms=st.get("latency_ms", 0),
                tokens_in=st.get("tokens_in", 0),
                tokens_out=st.get("tokens_out", 0),
            )
            for st in d["steps"]
        ]
        meta = RunMetadata(**d["metadata"])
        return cls(
            user_prompt=d["user_prompt"],
            steps=steps,
            final_answer=d["final_answer"],
            metadata=meta,
            run_id=d["run_id"],
            created_at=d["created_at"],
        )
