"""
Unit tests for the pure-Python parts of the agent.

These tests need no API key, no DuckDB file and no network. They cover:

  - stayscope.agent.guardrails.check_guardrails  (the coded kill-switches)
  - stayscope.agent.state._merge_steps            (the trace reducer)
  - stayscope.schema                              (the trace contract)

Everything else in stayscope.agent imports langgraph, anthropic or duckdb at
module load, so it is deliberately not exercised here.

Run with either:
    python -m pytest tests -v
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import unittest
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import get_args

# Make `stayscope` importable no matter which runner or working directory is used.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stayscope.agent.guardrails import (  # noqa: E402
    MAX_ITERATIONS,
    MAX_TOKENS,
    MAX_USD,
    GuardOutcome,
    check_guardrails,
)
from stayscope.agent.state import _merge_steps  # noqa: E402
from stayscope.schema import (  # noqa: E402
    AgentRun,
    Outcome,
    RunMetadata,
    Step,
    ToolCall,
)


def _state(iteration=0, tokens_in=0, tokens_out=0, cost=0.0) -> dict:
    """Build the minimal control-plane slice of AgentState the guard reads."""
    return {
        "iteration": iteration,
        "tokens_in_total": tokens_in,
        "tokens_out_total": tokens_out,
        "cost_usd_total": cost,
    }


class TestGuardrailCaps(unittest.TestCase):
    """The caps are documented in README.md, docs/adrs.md and docs/report.md.

    If someone changes the constants, this test fails and the docs must be
    updated in the same commit.
    """

    def test_documented_cap_values(self):
        self.assertEqual(MAX_ITERATIONS, 8)
        self.assertEqual(MAX_TOKENS, 40_000)
        self.assertEqual(MAX_USD, 0.50)


class TestCheckGuardrails(unittest.TestCase):

    def test_empty_state_is_ok(self):
        # Every field the guard reads has a default, so a bare dict passes.
        self.assertEqual(check_guardrails({}), "ok")

    def test_fresh_run_is_ok(self):
        self.assertEqual(check_guardrails(_state()), "ok")

    # --- iterations ---

    def test_one_below_iteration_cap_is_ok(self):
        self.assertEqual(check_guardrails(_state(iteration=MAX_ITERATIONS - 1)), "ok")

    def test_iteration_cap_is_inclusive(self):
        self.assertEqual(
            check_guardrails(_state(iteration=MAX_ITERATIONS)), "kill_switch_iter"
        )

    def test_above_iteration_cap(self):
        self.assertEqual(
            check_guardrails(_state(iteration=MAX_ITERATIONS + 5)), "kill_switch_iter"
        )

    # --- tokens ---

    def test_one_below_token_cap_is_ok(self):
        self.assertEqual(check_guardrails(_state(tokens_in=MAX_TOKENS - 1)), "ok")

    def test_token_cap_is_inclusive(self):
        self.assertEqual(
            check_guardrails(_state(tokens_in=MAX_TOKENS)), "kill_switch_tokens"
        )

    def test_token_cap_sums_input_and_output(self):
        # Neither side alone reaches the cap; the sum does.
        half = MAX_TOKENS // 2
        self.assertEqual(check_guardrails(_state(tokens_in=half - 1, tokens_out=half - 1)), "ok")
        self.assertEqual(
            check_guardrails(_state(tokens_in=half, tokens_out=half)), "kill_switch_tokens"
        )

    # --- cost ---

    def test_just_below_cost_cap_is_ok(self):
        self.assertEqual(check_guardrails(_state(cost=MAX_USD - 0.01)), "ok")

    def test_cost_cap_is_inclusive(self):
        self.assertEqual(check_guardrails(_state(cost=MAX_USD)), "kill_switch_cost")

    # --- precedence when several caps are hit at once ---

    def test_iteration_cap_takes_precedence(self):
        s = _state(iteration=MAX_ITERATIONS, tokens_in=MAX_TOKENS, cost=MAX_USD)
        self.assertEqual(check_guardrails(s), "kill_switch_iter")

    def test_token_cap_beats_cost_cap(self):
        s = _state(iteration=0, tokens_in=MAX_TOKENS, cost=MAX_USD)
        self.assertEqual(check_guardrails(s), "kill_switch_tokens")

    # --- the envelope real runs live in ---

    def test_typical_successful_run_stays_under_every_cap(self):
        # Figures from a saved v3 trace (runs/20260524T140917Z_8490_v3.json):
        # 7 iterations, 15,200 in / 1,756 out tokens, $0.0351. Hardcoded here
        # so the test does not depend on the runs/ directory.
        s = _state(iteration=7, tokens_in=15_200, tokens_out=1_756, cost=0.035146)
        self.assertEqual(check_guardrails(s), "ok")

    def test_run_that_used_all_iterations_is_stopped_on_next_loop(self):
        # A v2 trace hit the cap at iteration 8 with budget to spare
        # (runs/20260511T014818Z_2595_v2.json): the guard must fire on the
        # iteration count alone, not wait for the token or cost cap.
        s = _state(iteration=8, tokens_in=13_199, tokens_out=1_086, cost=0.018629)
        self.assertEqual(check_guardrails(s), "kill_switch_iter")


class TestGuardOutcomesMatchSchema(unittest.TestCase):

    def test_every_kill_switch_outcome_is_a_valid_run_outcome(self):
        # The guard's non-ok results are written straight into the trace's
        # metadata.outcome, so they must be members of schema.Outcome.
        guard_values = set(get_args(GuardOutcome)) - {"ok"}
        run_values = set(get_args(Outcome))
        self.assertTrue(guard_values, "GuardOutcome should have kill-switch values")
        self.assertTrue(guard_values <= run_values, guard_values - run_values)


class TestStateReducer(unittest.TestCase):

    def test_merge_steps_appends_in_order(self):
        left = [{"thought": "a"}, {"thought": "b"}]
        right = [{"thought": "c"}]
        self.assertEqual(_merge_steps(left, right), [{"thought": "a"}, {"thought": "b"}, {"thought": "c"}])

    def test_merge_steps_does_not_mutate_inputs(self):
        left = [{"thought": "a"}]
        right = [{"thought": "b"}]
        _merge_steps(left, right)
        self.assertEqual(left, [{"thought": "a"}])
        self.assertEqual(right, [{"thought": "b"}])

    def test_merge_steps_with_empty_sides(self):
        self.assertEqual(_merge_steps([], []), [])
        self.assertEqual(_merge_steps([], [{"thought": "x"}]), [{"thought": "x"}])
        self.assertEqual(_merge_steps([{"thought": "x"}], []), [{"thought": "x"}])


class TestSchemaOutcome(unittest.TestCase):

    def test_outcome_values_match_docstring(self):
        self.assertEqual(
            set(get_args(Outcome)),
            {
                "success",
                "kill_switch_iter",
                "kill_switch_tokens",
                "kill_switch_cost",
                "tool_failure",
                "refused",
            },
        )


class TestSchemaDefaults(unittest.TestCase):

    def test_run_metadata_defaults(self):
        m = RunMetadata(model_worker="w", model_synthesizer="s")
        self.assertEqual(m.model_judge, "gpt-4.1")
        self.assertEqual(m.iterations, 0)
        self.assertEqual(m.tokens_in_total, 0)
        self.assertEqual(m.tokens_out_total, 0)
        self.assertEqual(m.cost_usd, 0.0)
        self.assertEqual(m.duration_ms, 0)
        self.assertEqual(m.outcome, "success")
        self.assertIsNone(m.error_message)

    def test_agent_run_generates_uuid_and_utc_timestamp(self):
        run = AgentRun(user_prompt="hello")
        uuid.UUID(run.run_id)  # raises if not a valid UUID
        ts = datetime.fromisoformat(run.created_at)
        self.assertIsNotNone(ts.tzinfo, "created_at should be timezone-aware")
        self.assertEqual(ts.utcoffset().total_seconds(), 0)

    def test_two_runs_get_distinct_ids(self):
        self.assertNotEqual(AgentRun(user_prompt="a").run_id, AgentRun(user_prompt="b").run_id)

    def test_step_defaults(self):
        st = Step(thought="t", action=None, observation={})
        self.assertEqual((st.latency_ms, st.tokens_in, st.tokens_out), (0, 0, 0))


class TestSchemaRoundTrip(unittest.TestCase):

    def _sample_run(self) -> AgentRun:
        steps = [
            Step(
                thought="Ground first with a snapshot.",
                action=ToolCall(tool="get_listing_snapshot", args={"listing_id": 8490}),
                observation={"id": 8490, "price": 127.0, "occupancy_365": 0.211},
                latency_ms=12,
                tokens_in=900,
                tokens_out=60,
            ),
            Step(
                thought="Enough evidence.",
                action=ToolCall(tool="FINISH", args={}),
                observation={"info": "planner_requested_finish"},
            ),
            Step(thought="", action=None, observation={"error": "no_next_action_in_state"}),
        ]
        meta = RunMetadata(
            model_worker="claude-haiku-4-5",
            model_synthesizer="claude-sonnet-4-5",
            iterations=3,
            tokens_in_total=1_000,
            tokens_out_total=80,
            cost_usd=0.0013,
            duration_ms=4_200,
            outcome="success",
        )
        return AgentRun(
            user_prompt="Why is my Bed-Stuy listing underperforming?",
            steps=steps,
            final_answer="DIAGNOSIS:\n...",
            metadata=meta,
        )

    def test_to_json_is_valid_json(self):
        run = self._sample_run()
        parsed = json.loads(run.to_json())
        self.assertEqual(parsed["user_prompt"], run.user_prompt)
        self.assertEqual(len(parsed["steps"]), 3)
        self.assertEqual(parsed["metadata"]["outcome"], "success")

    def test_to_json_indent_none_is_single_line(self):
        self.assertNotIn("\n", AgentRun(user_prompt="x").to_json(indent=None))

    def test_round_trip_preserves_everything(self):
        run = self._sample_run()
        back = AgentRun.from_json(run.to_json())
        self.assertEqual(back, run)

    def test_terminal_step_action_none_survives_round_trip(self):
        run = self._sample_run()
        back = AgentRun.from_json(run.to_json())
        self.assertIsNone(back.steps[2].action)
        self.assertIsInstance(back.steps[0].action, ToolCall)
        self.assertEqual(back.steps[0].action.tool, "get_listing_snapshot")

    def test_from_json_tolerates_missing_optional_step_fields(self):
        payload = {
            "user_prompt": "p",
            "steps": [
                {"thought": "t", "action": None, "observation": {"k": 1}},
                {
                    "thought": "t2",
                    "action": {"tool": "get_peer_benchmark", "args": {"listing_id": 1}},
                    "observation": {},
                },
            ],
            "final_answer": "",
            "metadata": {"model_worker": "w", "model_synthesizer": "s"},
            "run_id": str(uuid.uuid4()),
            "created_at": "2026-05-24T14:06:23+00:00",
        }
        run = AgentRun.from_json(json.dumps(payload))
        self.assertEqual(run.steps[0].latency_ms, 0)
        self.assertEqual(run.steps[1].tokens_in, 0)
        self.assertEqual(run.steps[1].action.tool, "get_peer_benchmark")
        self.assertEqual(run.metadata.model_judge, "gpt-4.1")

    def test_non_json_native_observation_values_are_stringified(self):
        # Tools may leave a datetime.date in an observation; to_json uses
        # default=str so the dump never raises and the value survives as text.
        run = AgentRun(
            user_prompt="p",
            steps=[Step(thought="t", action=None, observation={"last_review": date(2023, 1, 22)})],
        )
        parsed = json.loads(run.to_json())
        self.assertEqual(parsed["steps"][0]["observation"]["last_review"], "2023-01-22")


if __name__ == "__main__":
    unittest.main()
