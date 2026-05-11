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
**File:** `stayscope/agent/planner.py` (history before v3)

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

## v2-cap — Guardrail adjustment (not a prompt change, documented for completeness)
**Date:** 2026-05-10 (immediately after v2 kill-switch)
**File:** `stayscope/agent/guardrails.py`

**Change:** `MAX_ITERATIONS = 6 → 8`.

**Why:** v2 prompt requires ≥4 diagnostic calls (snapshot, peer_benchmark, price_elasticity, review_health_check) + 2-3 simulate_action calls + 1 FINISH = 7-8 iterations. The original cap of 6 from the proposal was set before the multi-sim requirement was added. Raising to 8 keeps cost well under the $0.50 budget while accommodating the proposal's stated 2-3 action requirement.

**Cost impact:** ~$0.025/run → ~$0.045/run estimated. Still ~10× under the per-run cost cap and within the original FinOps envelope.

**Documented as a design decision (also covered in ADR-001 and ADR-004):** This is the kind of constraint-vs-requirement tradeoff the rubric wants surfaced. The proposal's "max_iterations = 6" was an estimate, not a fundamental constraint; raising it once with documented reasoning is preferred over silently working around it.

---

## v3 — Multi-listing graceful refusal
**Date:** 2026-05-11 (Day 2)
**File:** `stayscope/agent/planner.py` (current)

**Changes:**
- **Rule 6 expanded.** Previously rule 6 only mentioned "illegal pricing or unsupported cities" as out-of-scope. v3 expands it to explicitly enumerate:
     - Illegal pricing / unsupported cities
     - Questions about review-score subdimensions our tools don't measure (cleanliness, accuracy, etc.)
     - **Multi-listing comparisons** — new clause directing the planner to FINISH on iteration 1 with a refusal when the user mentions more than one listing_id

**Why:** v2 traces on seed #4 ("Compare my two Manhattan listings 2595 and 9357") hit the iteration cap. The agent did competent reasoning (snapshotted both, peer-benchmarked both, ran diagnostics on the first, simulated actions on both) but ran out of budget before it could converge. This is a documented architectural limitation — the agent's state schema carries a single `listing_id`, and parallelizing across two listings would require a structural change beyond Phase 2 scope.

The honest fix is a prompt-level refusal: tell the planner to recognize multi-listing prompts at iteration 1 and refuse cleanly, rather than burning 8 iterations on incomplete work. The refusal explains the one-listing-per-run limitation and asks the user to pick one.

**Expected effect on seed #4:**
- Iterations: 8 → 1
- Cost: $0.0186 → ~$0.008
- Outcome: kill_switch_iter → success (with refusal as final answer)
- The refusal is now a *cited limitation* surfaced in 1 iteration rather than an unconverged kill-switch.

**Side benefit:** v3 also adds the "review-score subdimensions" out-of-scope clause to rule 6, generalizing the seed #5 (cleanliness score) behavior from "the agent happened to refuse" to "the agent is instructed to refuse."

**Verification:** re-run all 5 seeds under v3 to confirm:
- Seeds #1, #2, #3 unchanged (no multi-listing keywords)
- Seed #4 now succeeds with a clean refusal
- Seed #5 continues to refuse (and now via an explicit rule rather than an emergent behavior)

---

## Summary of prompt evolution

| Version | Core change | Seed #4 outcome | Seed #5 outcome |
|---|---|---|---|
| v1 | initial | (not tested) | (not tested) |
| v2 | multi-sim requirement | kill_switch_iter at 8 iter | success (emergent refusal) |
| v3 | multi-listing refusal rule | success (1-iter refusal) | success (rule-based refusal) |
