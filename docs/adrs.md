# Architecture Decision Records (ADRs)

Each ADR documents one significant design choice: the context that
forced the decision, what we decided, what we accepted in consequence,
and what we considered and rejected.

ADRs are short by convention. The rubric criteria they address are
listed in each title.

---

## ADR-001: Model Selection — Haiku 4.5 for routing, Sonnet 4.5 for synthesis
*Addresses rubric: Documentation & Justification → Model Selection*

### Context

The agent needs an LLM in two distinct places:
1. **Worker (planner/router):** decides which tool to call next, parses
   JSON output, runs on every iteration of the loop.
2. **Synthesizer:** produces the final host-facing answer, runs once per
   agent run.

These two roles have very different requirements. The worker needs
structured-output discipline, low latency, and low cost-per-call because
it fires up to 7 times in a single run. The synthesizer needs prose
quality, the ability to fuse evidence across multiple tool observations,
and the discipline to refuse to invent numbers — all higher-reasoning
behaviors.

### Decision

- **Worker = Claude Haiku 4.5** ($1.00/MTok in, $5.00/MTok out)
- **Synthesizer = Claude Sonnet 4.5** ($3.00/MTok in, $15.00/MTok out)
- **Judge (evaluation, separate from production agent) = GPT-4.1** —
  cross-family choice to mitigate self-preference bias documented in
  Zheng et al. 2023

### Consequences

- Average cost per successful run ≈ $0.04. Across 8 iterations a typical
  trace uses 6-7 Haiku calls (~$0.025) and 1 Sonnet call (~$0.015).
- Worker latency is fast enough that the user-perceived wait time is
  dominated by tool execution, not LLM round-trips.
- Sonnet's better instruction-following is visible in synthesizer output:
  seed test traces show the synthesizer correctly hedging against the
  simulator's $5K/night absurdity (seed #3) — a behavior we did not
  consistently see when prototyping with Haiku as synthesizer.

### Alternatives Considered

- **All-Sonnet:** would roughly triple cost ($0.04 → $0.12 per run) with
  marginal quality gain on the routing task. Rejected.
- **All-Haiku:** synthesizer output during a brief prototype was thinner
  and less reliable at refusing to invent numbers. Rejected.
- **GPT-4o for synthesis:** considered for diversity but rejected because
  it complicates billing (two providers), and Sonnet 4.5 is sufficient.

---

## ADR-002: AI vs. Rule-Based — LLM only where rules demonstrably fail
*Addresses rubric: Documentation & Justification → AI vs. Rule-Based*

### Context

The proposal claimed LLM use only where rules demonstrably fail. In
practice this means most of the analytical stack is deterministic Python,
and the LLM is reserved for tasks that require natural-language
understanding or open-ended reasoning over heterogeneous inputs.

### Decision

Components and their implementation type:

| Component | Implementation | Why |
|---|---|---|
| Intent parsing / slot filling | LLM (Haiku 4.5) | User phrasing is open-ended ("I'm losing money", "help me"); regex fails. |
| Tool-path selection (router) | LLM + structured JSON output | Ambiguity resolution between 5 tools; output constrained to a fixed action schema. |
| Peer cohort construction | Rule (SQL: `same neighborhood + room_type`) | Defined by domain. Determinism gives reproducibility for the eval pipeline. |
| Price model fit | Rule (statsmodels OLS) | Pure numerical task; LLM would hallucinate coefficients. |
| Bootstrap CI on simulator | Rule (NumPy resampling, 1,000 draws) | Statistical, deterministic, auditable. |
| Review velocity z-test | Rule (one-sample z, scipy) | Statistical; same reasoning. |
| Action ranking and prose synthesis | LLM (Sonnet 4.5) | Multi-tool-output fusion plus natural-language explanation with citations to specific tool observations. |
| Refusal on out-of-scope requests | LLM + caveat in synthesizer prompt | The LLM reasons about what is in-scope; the synthesizer prompt enforces the final-answer format. |
| Kill switches (iter, tokens, cost) | Rule (hard caps in `guardrails.py`) | FinOps invariant. Must never depend on model cooperation. |

### Consequences

- The numerical core of the agent (regressions, percentiles, bootstrap CIs)
  is fully deterministic and reproducible. Same inputs produce the same
  outputs across runs.
- All five tools return structured JSON with `caveats` lists that the
  synthesizer is required to surface.
- The LLM cannot fabricate a number that wasn't in a tool output — this
  is enforced by the synthesizer's system prompt and verified across all
  five seed traces.

### Alternatives Considered

- **LLM-based numerical reasoning (e.g., asking Haiku to compute the
  bootstrap CI).** Rejected after a 10-minute prototype that produced
  three different "95% CIs" for the same inputs across three runs.
- **Rule-based router (regex on user prompt for keywords).** Rejected
  because the proposal's seed test #5 ("My cleanliness score dropped 0.3 —
  how much revenue am I losing?") doesn't match any keyword pattern but
  requires a graceful out-of-scope refusal — exactly the kind of
  ambiguity resolution an LLM is good at.

---

## ADR-003: State Strategy — full trace in state, no summarization
*Addresses rubric: Documentation & Justification → State Strategy*

### Context

The LangGraph state must carry every tool observation from the start of
the run through to the synthesizer so the final answer can cite specific
observations. Two main strategies exist: (a) keep the entire trace in
state, (b) summarize older observations to save context window space.

### Decision

**Full trace, no summarization.** The state is a TypedDict where `steps`
is an Annotated list with a custom reducer that appends new steps to old
ones. The synthesizer sees the complete unedited trace.

### Consequences

- The synthesizer's input message size grows linearly with iterations.
  For a typical 8-iteration run, the synthesizer call uses ~5-8k input
  tokens. This is well below Sonnet 4.5's 200k context window.
- Cost stays bounded: total tokens per run hover around 15-18k, far
  below the 40k coded cap.
- The trace is JSON-serializable and gets dumped to `runs/*.json` for
  the evaluation pipeline. The judge agent sees exactly what the
  synthesizer saw — no hidden summarization layer to debug.
- All seed test runs completed within token budget; we never observed
  the agent running out of context.

### Alternatives Considered

- **Rolling-window summarization** (keep last N steps, summarize the
  rest). Rejected because (i) we never came close to the context limit,
  so the complexity isn't justified; (ii) summarization would make the
  trace less reproducible across runs and harder to evaluate.
- **External vector store for tool observations.** Rejected as
  over-engineering for our problem size; we have at most 7 observations
  per run.

---

## ADR-004: Error Handling — graceful degradation, no silent failures
*Addresses rubric: Documentation & Justification → Error Handling*

### Context

Tools can fail for predictable reasons (listing not in the dataset, cohort
too small, regression fails to converge, planner returns malformed JSON)
and unpredictable reasons (DuckDB connection error, statsmodels matrix
singularity). The agent must respond to all of these without crashing,
without inventing data, and without burning through the iteration budget.

### Decision

**Structured-error returns at every tool boundary, plus three coded
kill-switches.**

Each tool returns either its expected output dict or an `{"error": str,
"message": str, ...}` dict. The planner sees the error in the next
turn's trace and routes around it — typically by skipping that tool and
attempting a related diagnostic.

Specific graceful-degradation behaviors:

- `get_listing_snapshot` on missing id → `{"error":
  "listing_not_found"}`. The planner can either FINISH with a refusal or
  attempt a different listing.
- `get_peer_benchmark` on cohort < 30 → `low_confidence: true` flag,
  return percentiles anyway. The synthesizer surfaces the warning.
- `price_elasticity` on a neighborhood with < 30 listings →
  `{"error": "neighborhood_below_min_cohort"}`. The agent typically
  proceeds without elasticity and relies more heavily on peer benchmark.
- `review_health_check` on a listing with very few reviews → each of the
  three sub-diagnostics independently returns `"finding":
  "insufficient_*"` rather than crashing.
- `simulate_action` on an invalid action string → `{"error":
  "invalid_action"}`. Confirmed in seed #3.
- **Planner-level JSON parse failure** → a synthetic step is appended
  with `"thought": "[parse_failure]"`, the planner gets another try.

Three coded kill-switches in `guardrails.py` fire before any LLM call:

- `MAX_ITERATIONS = 8`
- `MAX_TOKENS = 40,000`
- `MAX_USD = 0.50`

When any limit is hit, the agent emits a structured refusal naming the
limit (e.g., "Reached the maximum of 8 iterations without converging.")
and exits with `outcome: kill_switch_iter`.

### Consequences

- No tool failure has caused an agent crash in our seed evaluation runs.
  Seed #2 (sparse data) exercised `review_health_check`'s
  insufficient-data paths; seed #3 exercised `simulate_action`'s
  invalid-action path; seed #4 exercised the iteration kill-switch.
- The kill-switch on seed #4 (multi-listing) produced a clean refusal
  rather than a half-finished synthesis. This is the correct behavior
  for an out-of-scope input that nonetheless required real tool work to
  reach the conclusion.

### Alternatives Considered

- **Retry-on-failure.** We retry once on planner JSON parse failures but
  not on other errors — most tool errors are deterministic (listing
  missing is missing, cohort small is small) and retrying wastes budget.
- **Single-flag "hard refuse" mode.** Rejected because real users want
  graceful degradation (a partial diagnosis with caveats), not a flat
  "I can't help."

---

## ADR-005: Dataset Pivot — Kaggle NYC Airbnb 2023, with documented tool redesigns
*Addresses rubric: Documentation & Justification → Failure Analysis*

### Context

The Phase 1 proposal specified Inside Airbnb's 2026 NYC quarterly
snapshot as the data source. During Phase 2 implementation we discovered
that Inside Airbnb has redacted the `price` column from every snapshot
from 2024 onward — verified empirically across 6 dates spanning two
cities (NYC and Los Angeles). Older archived snapshots (2023 and prior)
are no longer hosted on Inside Airbnb's CDN; the maintainers gate them
behind a manual data-request form.

Without a price column, Tools 3 (`price_elasticity`) and 5
(`simulate_action`) are non-functional, and the agent loses the central
counterfactual revenue-prediction capability the proposal pitched as its
core value.

### Decision

**Pivot to Kaggle's "New York City Airbnb 2023, Public Data" dataset**
(~42,931 listings, 99.9% have populated price). Adapt the tools that
depended on data fields the Kaggle mirror does not include.

Tool redesigns forced by the pivot:

- **Tool 3 (`price_elasticity`):** original time-series OLS on
  `calendar.csv.gz` replaced with a cross-sectional hedonic OLS:
  `log(price) ~ log(reviews_per_month) + log(reviews_ltm) +
  log(minimum_nights) + neighborhood FE + room_type FE`. Same statistical
  legitimacy, different identification strategy. R² = 0.525 on the fit
  sample. Limitations documented in detail in
  `docs/causal_validity.md` §2.3.
- **Tool 4 (`review_health_check`):** original TF-IDF + χ² test on review
  text replaced with three quantitative diagnostics: review velocity
  z-test vs. cohort, momentum ratio (LTM rate vs. lifetime rate),
  dormancy days. The Kaggle dataset has no review text.
- **Tool 5 (`simulate_action`):** original 90-day Δ-RevPAN simulator
  rebuilt to use peer-occupancy bootstrap instead of listing-specific
  time-series elasticity. Same output structure (point estimate + 95%
  bootstrap CI); different underlying inference.

### Consequences

- Phase 2 schedule slipped ~2 hours for the discovery + replacement, but
  no proposal deliverables had to be cut.
- The tool redesigns *improved* the causal-validity story: the
  cross-sectional FE-controlled approach is more transparent about its
  observational nature than a time-series elasticity would have been.
  This becomes a substantive answer to the Phase 1 reviewer's feedback
  about confounding.
- The agent narrative ("Bed-Stuy 2BR, peer cohort, etc.") is preserved
  because the Kaggle dataset is also NYC.
- The "Comparison" axis of the Feasibility Checklist (§12.2) still holds.
- The "Math step" axis (§12.3) still holds via the cross-sectional
  regression and bootstrap CI.

### Alternatives Considered

- **Switch cities to LA.** Probed LA snapshots on Inside Airbnb; same
  blanked-price problem. Rejected.
- **Synthesize prices from other fields.** Considered briefly; rejected
  because (i) it would make our Precision@3 KPI a self-fulfilling
  prophecy, and (ii) it defeats the "real public data at meaningful
  scale" praise from Phase 1 feedback.
- **Hugging Face Airbnb dataset.** Comparable to Kaggle in scope but
  with less community usage and fewer prior validations. Kaggle won on
  diligence.
- **Older Inside Airbnb archive (2023-Q4 or earlier).** Archives are no
  longer publicly hosted; require a manual data request form. Rejected
  on timeline grounds.
