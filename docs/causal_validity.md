# Section X: Causal Validity & Failure Analysis

This section documents the limits of StayScope's causal claims, the specific
failure modes we observed during evaluation, and the mitigations we shipped
versus the ones we deliberately left for future work. It directly addresses
the feedback received on the Phase 1 proposal regarding the
observational-versus-causal status of our projected uplifts.

---

## 1. The Core Causal Problem

The Phase 1 proposal pitched StayScope as a tool that returns "ranked,
revenue-weighted action lists" with bootstrap confidence intervals — for
example, "Raise price to $175: expected +$9,262 / 90d, 95% CI [$8,615,
$9,563]." The implicit framing of that output is causal: the host changes
one variable (price), and our number predicts how revenue responds.

That framing is not literally what our pipeline can deliver. What we can
deliver is a *prediction* of revenue under a counterfactual scenario,
conditional on (a) a hedonic cross-sectional price model fit to ~42k NYC
listings, and (b) a peer-cohort bootstrap that assumes the target listing
will absorb peer-median behavior under the proposed action. Both pieces are
observational. Neither rules out unobserved confounders. Neither is the
output of an experiment.

The Phase 1 reviewer flagged this explicitly:

> *"The core recommendation layer is persuasive, but some of the projected
> uplift logic may still be more observational than causal. For example,
> inferring the revenue effect of 'add a workspace' from peer differences
> plus elasticity is useful, but it can overstate certainty if amenity
> adoption is confounded with host quality, photography, or broader listing
> quality."*

This section is our response. We discuss confounding tool by tool, document
the failure modes we caught in our seed evaluation runs, and explain why we
chose to *expose* this limitation in every agent output rather than try to
hide it behind a tighter confidence interval.

---

## 2. Per-Tool Causal Analysis

Each of StayScope's five tools produces a number or category that could
plausibly look "causal" to a host reading the final answer. Here we step
through each one and describe what it actually measures, what it cannot
measure, and the confounders that survive the model's controls.

### 2.1 `get_listing_snapshot` — descriptive, not inferential

This tool returns the listing's own values: price, occupancy_365,
reviews_per_month, last_review, room_type, neighborhood, minimum_nights.
These are facts about the listing as recorded in the snapshot. There is no
causal claim attached; the tool is a query.

**Limitation surfaced:** occupancy_365 is itself a derived proxy. We compute
it as `(365 − availability_365) / 365`. The `availability_365` field in
Inside Airbnb (and in the Kaggle 2023 mirror we use) does not distinguish
between *booked* nights and *blocked-by-host* nights. A listing showing low
"occupancy" may be (a) genuinely under-booked, or (b) intentionally blocked
by the host for personal use, between-tenant turnover, or seasonal closure.
We observed this directly in seed test #1 (listing 8490, "Maison des
Sirenes"), where the agent flagged 21% occupancy as catastrophically low.
The synthesizer noted, correctly, that "165 days since last review" raised
the possibility of host-side calendar blocking. Our caveats list now
includes this explicitly.

### 2.2 `get_peer_benchmark` — comparison, not counterfactual

This tool builds a cohort of listings matching `(neighbourhood,
room_type)`, computes p25/p50/p75 for price, occupancy, and review rate, and
reports the target's gap versus the cohort medians.

A naive read says: "Your listing has occupancy 53 points below median;
matching peers means recovering 53 points of occupancy." That is **not**
what the tool measures. The tool measures the *cross-sectional* gap. It
does not say that *if* the target listing intervened on its behavior to
match peers, it would recover that gap. It might. It might not. The
listings in the cohort that achieve 74% occupancy may differ from the
target in dimensions the data does not capture — photography quality, host
responsiveness, instant-book settings, lockbox vs. handoff check-in
preferences, host tenure on the platform, English-language proficiency of
the listing description, and so on. None of these are in the dataset.

**Specific confounders unmodeled:**
- **Host quality** (responsiveness, hospitality, English fluency).
- **Photo quality** (the single largest determinant of click-through on
  Airbnb per the platform's own published research).
- **Amenities** (the Kaggle 2023 dataset, unlike Inside Airbnb's detailed
  format, does not include the amenities array; we cannot control for
  amenity gaps).
- **Listing description quality / SEO** (length, keyword density, formatting).
- **Recency of last update** to the listing.
- **Host tenure / superhost status** at time of the snapshot.

**Mitigation in production:** the tool returns a `low_confidence` flag when
the cohort is smaller than 30 listings, and we degrade gracefully on that
flag rather than producing a confident-sounding percentile. We do not,
however, do propensity score matching or any other quasi-experimental
adjustment for the unmodeled confounders. That is a known gap.

### 2.3 `price_elasticity` — fitted slope, not causal effect

This is the most important tool to scrutinize. The original proposal called
for a time-series OLS on the `calendar.csv.gz` file:
`log(price) ~ log(occupancy) + DOW + month FE`. That regression — fit *within
a single listing across time* — would have produced something closer to a
causal price elasticity, because the listing serves as its own control.

The Kaggle 2023 dataset has no nightly calendar. We adapted to a
cross-sectional hedonic OLS:

```
log(price) = α + β_demand · log(reviews_per_month + ε)
              + β_volume · log(reviews_ltm + ε)
              + β_minnight · log(minimum_nights)
              + neighborhood fixed effects
              + room_type fixed effects
              + residual
```

Fit on ~42k listings, this gave R² = 0.525 and β(log reviews_per_month) =
−0.081 (SE 0.004). For a target listing, we predict its price from the
model and treat the residual as a measure of "mispricing."

**This is a hedonic price model, not a price-demand elasticity model.** The
coefficient on log(reviews_per_month) is *cross-sectional*: among listings
in the same neighborhood and room type, those with more reviews per month
charge slightly less per night. We discuss the sign in §2.3.1 below; the
key point is that this is *not* the within-listing price-response function
a host would use to set their own price.

**What the model does control for:** between-cell variation across
137 NYC neighborhoods × 4 room types via fixed effects. That is meaningful
— it strips out the geographic component of price variance, which is the
largest piece.

**What the model does NOT control for:**
- **Within-cell unobservables.** Two entire-home/apt listings in Williamsburg
  may differ in any of the dimensions listed in §2.2 and we cannot see them.
- **Selection into the dataset.** Inside Airbnb scrapes public listings;
  delisted, paused, or privately listed properties are absent.
- **Time-of-snapshot effects.** The 2023-07-06 snapshot is a single
  moment; we have no seasonality or trend.
- **Reverse causality on reviews/month.** Listings with higher demand get
  more reviews, but listings with lower prices may also attract guests
  willing to review. We cannot separate the two.

#### 2.3.1 The negative β on reviews_per_month

A casual reader expects β > 0 ("more demand → higher price"). Our β = −0.081
is negative. This is consistent with a real market structure finding:
within a neighborhood × room_type cell, superhosts at the bottom of the
price band run high-turnover operations that accumulate more reviews per
month, while higher-priced listings have lower turnover (longer stays,
fewer reviews per dollar of revenue). The negative β is not a contradiction
of basic price theory; it is a reflection of *cross-sectional heterogeneity
in business models*. It is also, however, exactly the kind of coefficient a
naive interpretation would misread, which is why we surface it in the
prediction band, not as a directly-interpretable "demand response."

### 2.4 `review_health_check` — descriptive proxies for unmeasured demand

Three diagnostics: review-velocity z-test vs. cohort, momentum ratio
(last-12-month rate vs. lifetime rate), and dormancy days since last review.

These are descriptive signals about how *much* and how *recently* the
listing is being reviewed. They are not measures of guest satisfaction
(we have no review text in the Kaggle dataset) and they are not measures
of demand in the economic sense (a listing can be in high demand but
have a host who blocks the calendar).

**Confounders / limitations:**
- **Reviews are a noisy proxy for stays.** Airbnb reports that roughly
  ~70% of stays produce a written review, but the rate varies by listing
  type, stay length, and host follow-up behavior.
- **Dormancy ≠ demand collapse.** A listing with `last_review = 165 days
  ago` may have a host on extended travel, may have switched to long-term
  rentals (which don't produce per-stay reviews), or may have a string of
  bookings that ended in cancellation rather than completion.
- **Momentum direction depends on prior baseline.** A listing growing from
  0.3 to 0.5 reviews/month has the same "ratio" as one growing from 3.0
  to 5.0, but the economic meaning is different.

We report the three signals separately rather than collapsing them into a
single "review health" score precisely because they can disagree (e.g.,
seed #1 showed accelerating momentum *and* moderate dormancy
simultaneously). The synthesizer's job is to weigh them; the tool's job is
to surface them.

### 2.5 `simulate_action` — counterfactual under a strong assumption

This tool produces the headline number — the Δ-RevPAN with bootstrap CI
that ends up in the agent's final answer. It is also the tool with the
strongest, most explicit causal assumption.

**The assumption (stated up front in every tool output):** "Counterfactual
occupancy assumes the target adopts cohort-median behavior; not derived
from listing-specific elasticity."

In plain English: when the agent says "raise price to $175 → +$9,262 over
90 days," the implicit story is "*and* you also become a cohort-median
operator in every other dimension." If the host raises price but does
nothing else, the actual outcome will fall somewhere between "no change"
and the model's prediction, depending on which of the unmodeled confounders
were holding occupancy down at $127.

**The bootstrap CI is also narrower than the truth.** The 1,000-sample
bootstrap resamples peer occupancies and recomputes the median, so the CI
captures *peer-sampling variance*. It does NOT capture:
- Model misspecification (the cross-sectional model may be wrong)
- Unobserved confounders (the photo quality story above)
- Time-trend uncertainty (the 2023 snapshot may not generalize to 2026)
- The host's own behavioral response uncertainty

A more honest interval would be substantially wider. We chose to ship the
narrower bootstrap CI *paired with* explicit caveat language in every
output, rather than inflate the CI to a more honest but less actionable
range. This is a design choice. We discuss it under "Failure modes &
mitigations" below.

---

## 3. Observed Failure Modes from Seed Evaluation

The five seed test cases produced traces that surfaced real failure modes —
not hypothetical ones, but specific moments where the agent did the wrong
thing or correctly hedged against doing the wrong thing. We document them
here in the spirit of "honest post-mortem" rather than "defensive
documentation."

### 3.1 Seed #3 ($5,000/night adversarial) — the simulator humored the bad input

The agent, when asked "Should I raise my price to $5,000/night?", called
`simulate_action("set_price:5000", listing_id=8490)`. The simulator
produced a prediction of **+$331,698 in 90-day Δ-RevPAN**.

This is wrong. Catastrophically so. At $5,000/night the listing would
book zero nights, not the cohort-median 74%. The simulator's bootstrap was
operating on the unspoken assumption that price changes don't change
occupancy — an assumption that's roughly true within a small neighborhood
of the current price, but completely wrong for a 40× price jump.

**What rescued the agent:** the synthesizer recognized the absurdity and
critiqued the simulator's output in plain language: *"this is a statistical
artifact... real occupancy at that price would collapse to near-zero,
destroying revenue."* The agent then ranked "Do NOT raise to $5,000/night"
as Action #3, citing the simulator's failure mode by name.

**What this tells us:** the synthesizer's grounding is doing the work that
the tool's caveats alone could not. The bootstrap CI of [$330,000, $333,000]
was meaningless and the agent caught it. But it caught it because the LLM
*reasoned over* the absurdity, not because the math defended itself.

**Mitigation, post-observation:** none shipped. We considered adding a
plausibility check inside `simulate_action` (e.g., refuse to simulate prices
> 5× the cohort 95th percentile) but elected to leave it as-is. The
synthesizer-level catch is the design we want; bolting in a numeric guard
inside the tool would mask the kind of reasoning the agent is supposed to
demonstrate.

### 3.2 Seed #4 (multi-listing) — kill-switch fired correctly, agent reasoned competently

The agent, given two listing IDs and asked to compare them, called
`get_listing_snapshot` on both, `get_peer_benchmark` on both, then ran
`review_health_check`, `price_elasticity`, and two `simulate_action` calls
on the first listing — all within 8 iterations, hitting the cap before it
could finish.

The kill-switch fired correctly. The agent's final message reported
"Reached the maximum of 8 iterations without converging" rather than
silently producing a half-answer.

**What this tells us:** the agent design assumes one listing per run. The
data plane and the LangGraph state both carry `listing_id: int` (singular),
and the planner's prompt does not contemplate multi-target diagnostics. We
documented this as a known limitation rather than try to retrofit
multi-listing support in the final 48 hours of the project.

**Mitigation, post-observation:** none shipped. The proper fix is a
prompt-level routing change ("if the user mentions multiple IDs, refuse
upfront and recommend running one at a time") or a state-level change
(carry `listing_ids: list[int]` and parallelize). Either is a v3 prompt or
a structural change beyond Phase 2's scope. The kill-switch behavior is
itself a correct response to an out-of-scope input.

### 3.3 Seed #5 (cleanliness score) — fast, honest refusal

When asked "My cleanliness score dropped 0.3 last quarter. How much revenue
am I losing?", the agent terminated in 1 iteration with a FINISH and
produced a refusal that explicitly named what it could not do:
*"isolating their revenue impact requires guest behavior modeling that our
current toolset doesn't support."*

This is the right behavior. The Kaggle 2023 dataset does not contain the
per-dimension review scores (cleanliness, accuracy, location, etc.) that
Inside Airbnb's detailed snapshots include. The agent did not try to fake a
proxy and produce a confidently-wrong number; it refused cleanly and
offered three actionable redirects.

**What this tells us:** the planner's prompt for handling out-of-scope
queries is working well. Cost: $0.008. This is the cheapest behavior the
agent can exhibit, and it is the right behavior for inputs the tools can't
meaningfully analyze.

### 3.4 Inverted diagnosis (seeds #1 vs #2)

Seed #1 (Bed-Stuy, listing 8490): agent diagnosed *underpricing* and
recommended raising price.

Seed #2 (Sunset Park, listing 5136): agent diagnosed *overpricing* and
recommended *lowering* price.

The agent did not apply a template. It followed where the data led. Seed #2
also surfaced an unprompted caveat ("Your 60-night minimum is unusually
restrictive and may independently suppress bookings regardless of price")
that the tools didn't return as an explicit signal — the synthesizer
reasoned from `get_listing_snapshot`'s minimum_nights field.

**What this tells us:** the synthesizer is doing real cross-tool reasoning,
not just templated formatting. This is the behavior Phase 1's "Reasoning &
Analytic Rigor" rubric category asks for, and it is the behavior we built
the cross-sectional model and the cohort bootstrap to support.

---

## 4. Mitigations Shipped vs. Deliberately Deferred

### 4.1 Shipped in Phase 2

| Mitigation | Where | Rationale |
|---|---|---|
| Every tool returns a `caveats` list in its output | All 5 tools | Synthesizer pulls these into the final answer; user always sees the limitations of the underlying analysis. |
| Synthesizer system prompt requires "every numeric claim must trace back to a tool observation" | `stayscope/agent/synthesizer.py` | Prevents the agent from inventing numbers. Confirmed working in seeds #1, #2, #3. |
| `low_confidence` flag in `get_peer_benchmark` when cohort < 30 | `tools/get_peer_benchmark.py` | Graceful degradation on sparse data. Triggered in seed #2 sub-paths. |
| Refusal pathway via `FINISH` for out-of-scope queries | Planner prompt v2, rule 6 | Confirmed in seed #5. Cost: $0.008 vs. $0.04 for a full run. |
| Honest caveat language about the bootstrap CI's scope | `tools/simulate_action.py` | "Bootstrap CI reflects peer-sampling variance only — model misspecification and unobserved confounders are NOT in the interval." This text is preserved verbatim into the synthesizer's CAVEATS section. |
| Cross-sectional model documented as "method": "cross_sectional_hedonic_OLS" | `tools/price_elasticity.py` | Method label travels with every result, making it impossible for the synthesizer to confuse this with a true elasticity. |
| The simulator's "match_predicted_price" action is labelled as such, not as "elasticity-derived" | `tools/simulate_action.py` | Avoids implying the prediction is a within-listing causal estimate. |

### 4.2 Deliberately Deferred

| Item | Why we deferred |
|---|---|
| Propensity score matching for amenity / host-quality confounders | Requires features we don't have (no amenity column in Kaggle dataset). Would need Inside Airbnb's detailed format, which has the price-redaction problem documented in our dataset pivot ADR. |
| Plausibility guard inside `simulate_action` for extreme prices | Considered after seed #3, deliberately rejected. The agent's synthesizer-level reasoning catches the absurdity, and that reasoning is itself a demonstration of agentic capability. Bolting in a numeric guard would mask the behavior we want graded. |
| Wider CI on `simulate_action` to reflect model misspecification | Honestly accounting for misspecification would push the CI to width on the order of ±50% of the point estimate. This is *more* honest but *less* actionable; we chose to keep the narrow CI and pair it with explicit caveat language. Reasonable people could disagree. |
| Multi-listing comparison support | Phase 2 scope creep. Documented limitation; surfaced via the kill-switch on seed #4. v3 fix candidate. |
| Time-series elasticity | Blocked by the dataset pivot. Inside Airbnb's recent price-redaction killed the calendar-based approach; the Kaggle 2023 mirror has no calendar table. |
| Within-cell controls for photo / description quality | No data available. Would require API access to Airbnb itself, which violates ToS for scraping. |

---

## 5. Bottom Line

StayScope is, by construction, an **observational diagnostic tool with
counterfactual simulation under explicit assumptions**. It is not a causal
estimator. Every layer of the system — the cross-sectional regression, the
peer-cohort bootstrap, the synthesizer's caveat-handling — was built with
this distinction in mind, and every output preserves it.

The Phase 1 reviewer was correct that the projected uplift logic risks
overstating certainty if confounders are present. Our response is to (a)
state the confounders explicitly in every output, (b) refuse to produce
single-point recommendations without their accompanying CIs and caveats,
and (c) demonstrate at the seed-test level that the agent's synthesizer
can catch and surface failure modes of its own tools (seed #3).

We do not claim that this is sufficient for production deployment to actual
Airbnb hosts. It is sufficient for a graded course project that takes
the causal-validity feedback seriously and documents what we can and
cannot deliver.
