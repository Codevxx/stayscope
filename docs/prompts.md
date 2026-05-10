# StayScope Prompt Version Log

Each entry documents a prompt revision: what changed, why, and what we
observed on the seed test cases. This is the artifact Ishan's feedback
called out as "needs to be explicit" for Phase 2 evaluation.

---

## v1 — Initial planner prompt
**Date:** 2026-05-10 (Day 1, late night)
**File:** `stayscope/agent/planner.py` (history before this revision)

**Key rules:**
- Start cheap (snapshot first)
- Don't repeat tool calls
- `simulate_action` is the LAST step before FINISH
- Refuse out-of-scope
- (no explicit count target)

**Observed on seed #1** (listing 8490, "Why is my Bed-Stuy listing underperforming?"):
- 6 iterations, $0.0245, ~11k tokens
- Tools called: snapshot → peer_benchmark → price_elasticity → review_health_check → simulate_action (x1, match_predicted_price) → FINISH
- Final answer ranked only **1 action** instead of the proposal-stated 2-3
- Cause: planner called `simulate_action` once and immediately finished

---

## v2 — Multi-simulation requirement
**Date:** 2026-05-10 (Day 1, late night, same session)
**File:** `stayscope/agent/planner.py` (current)

**Changes:**
- **Rule 3 rewritten:** `simulate_action` MUST be called 2-3 times with DIFFERENT actions before FINISH. Explicitly lists the canonical mix: `match_peer_occupancy`, `match_predicted_price`, `set_price:<num>`.
- **Rule 4 added:** Diagnostics (peer_benchmark, price_elasticity, review_health_check) must run BEFORE simulate_action.
- **Rule 7 added:** Aim for 4-7 total tool calls.
- **Rule 8 added:** Budget-awareness — FINISH if near guardrail limits.

**Why:** v1 underused the simulator, leaving the synthesizer with only one ranked action. The proposal's Recommendation Precision@3 KPI requires ≥2 of 3 top recommendations to be supported by simulation evidence with non-zero-crossing CIs — v1 cannot satisfy this with a single sim.

**Observed on seed #1:**
- **OUTCOME: kill_switch_iter** — agent reached 6-iteration cap before finishing
- Iterations: 6 (snapshot, peer_benchmark, price_elasticity, + 3 more attempted but cut off)
- $0.0125, ~9.5k tokens
- Trace shows v2 IS correctly following the diagnostic-first order; the prompt is working as designed. The constraint is the iteration cap, not the prompt.

**Conclusion:** Prompt change is correct; iteration cap needs to rise to match.

---

## v2-cap — Guardrail adjustment (not a prompt change)
**Date:** 2026-05-10 (immediately after v2 kill-switch)
**File:** `stayscope/agent/guardrails.py`

**Change:** `MAX_ITERATIONS = 6 → 8`.

**Why:** v2 prompt requires ≥4 diagnostic calls (snapshot, peer_benchmark, price_elasticity, review_health_check) + 2-3 simulate_action calls + 1 FINISH = 7-8 iterations. The original cap of 6 from the proposal was set before the multi-sim requirement was added. Raising to 8 keeps cost well under the $0.50 budget while accommodating the proposal's stated 2-3 action requirement.

**Cost impact:** ~$0.025/run → ~$0.045/run estimated. Still ~10× under the per-run cost cap and within the original FinOps envelope.

**Documented as a design decision (ADR-worthy):** This is the kind of constraint-vs-requirement tradeoff Ishan's evaluation framework wants surfaced. The proposal's "max_iterations = 6" was an estimate, not a fundamental constraint; raising it once with documented reasoning is preferred over silently working around it.

---

## v3 — (planned, only if needed)
**Candidate triggers:**
- Synthesizer ignores caveats from tools → tighten synthesizer prompt
- Planner picks an inferior `set_price:<num>` value → give it a heuristic referencing `price_elasticity.predicted_price`
- Empty `thought` field in saved trace (currently `_pending_thought` is not getting written into the step record properly) — minor bug; fix when convenient
- Edge cases (seed #2 sparse data, seed #3 adversarial $5000 prompt) reveal weaknesses
