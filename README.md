# StayScope: an agentic pricing coach for Airbnb hosts

**Status:** course project, Spring 2026 (BU.330.760 Generative AI, Johns Hopkins
Carey Business School). This repository holds the agent, its tools and the
analysis. It is not maintained as a product.

StayScope diagnoses why a short-term rental listing underperforms and returns a
ranked, revenue-weighted list of actions with bootstrap confidence intervals.
For example: *"raise nightly price to $175: projected +$9.3K over 90 days,
95% CI [$8.6K, $9.6K]."*

It is a multi-step **LangGraph** agent that plans, calls analytical tools,
inspects the results, and decides what to do next, rather than a single prompt
wrapped around a model.

---

## Why this repo may be worth a look

Most LLM-agent projects stop at "it produced plausible text." The parts of this
one I would point a reviewer at first are the parts that try to establish
whether the output is actually *trustworthy*:

- **[`docs/causal_validity.md`](docs/causal_validity.md)**: an explicit account of
  what the projected uplifts can and cannot support. The hedonic model and the
  peer-cohort bootstrap are both observational; neither rules out unobserved
  confounders; neither is an experiment. The agent surfaces that limitation in
  its own output instead of hiding it behind a tighter interval.
- **[`docs/adrs.md`](docs/adrs.md)**: architecture decision records covering model
  selection, where an LLM earns its place over a deterministic rule, and the
  cost/latency tradeoffs behind each choice.
- **[`runs/`](runs/)**: real execution traces in JSON, including the runs that
  exposed bugs and limitations rather than only the ones that worked.

---

## Example output

This is the synthesizer's answer from a real saved trace,
[`runs/20260524T140623Z_8490_v3.json`](runs/20260524T140623Z_8490_v3.json)
(listing 8490, prompt version v3, 8 iterations, 18,247 input and 1,897 output
tokens, $0.0394). The user question was "Why is my Bed-Stuy listing
underperforming?". The DIAGNOSIS and RECOMMENDED ACTIONS sections are quoted
below with one change: two em dashes the model wrote are replaced by commas.
The CAVEATS section that follows them in the file is omitted here for length.

```text
DIAGNOSIS:
Your Bed-Stuy listing is severely underperforming due to chronic underpricing, not weak demand. get_listing_snapshot shows 21.1% occupancy versus a 74.2% cohort median (get_peer_benchmark, n=1,539), despite your $127 nightly rate sitting $23 below the neighborhood median. price_elasticity reveals you're priced 27% below the hedonic model prediction of $175. Critically, review_health_check shows accelerating demand momentum (2.25 reviews/month in the last 12 months vs. 1.05 lifetime average), meaning guests want your space, you're simply leaving money on the table.

RECOMMENDED ACTIONS (ranked):
1. Raise price to $175 (model prediction): expected +$9,262 / 90d, 95% CI [$8,615, $9,563]. simulate_action confirms this captures your listing's true market value while maintaining peer-level occupancy (74%).
2. Raise price to $150 (cohort median): expected +$7,612 / 90d, 95% CI [$7,056, $7,871]. A conservative middle step that still closes two-thirds of the pricing gap and tests demand elasticity.
3. Hold price at $127 but optimize for occupancy: expected +$6,075 / 90d, 95% CI [$5,605, $6,294]. Only pursue this if you lack confidence in pricing power, it leaves $3,187/quarter on the table versus action #1.
```

Every dollar figure and percentage in that answer traces, after rounding, to a
tool observation earlier in the same trace (the snapshot, the peer benchmark,
the review health check, the hedonic model and three `simulate_action` calls).
The two figures the synthesizer computed itself are worth checking: $3,187 is
9,262 minus 6,075 and is right; "two-thirds of the pricing gap" is wrong, since
$150 closes 23 of a 48 dollar gap ($127 to $174.69), about half. That is the
kind of slip the hallucination axis of the evaluation rubric exists to catch.

The same directory also holds the less flattering traces: the v2 run that hit
the iteration kill-switch on a two-listing question
(`runs/20260511T014818Z_2595_v2.json`) and the $5,000/night adversarial prompt
where the simulator returned an absurd number and the synthesizer had to argue
against it (`runs/20260524T140917Z_8490_v3.json`).

---

## Architecture

```
stayscope/
├── agent/
│   ├── graph.py           # LangGraph state machine
│   ├── planner.py         # routing: which tool next, or stop
│   ├── dispatch.py        # tool invocation + observation handling
│   ├── guardrails.py      # iteration / token / cost kill-switches
│   ├── synthesizer.py     # final host-facing answer
│   ├── state.py           # typed agent state
│   └── tool_registry.py
├── tools/
│   ├── get_listing_snapshot.py
│   ├── get_peer_benchmark.py     # peer-cohort construction
│   ├── price_elasticity.py       # hedonic price model
│   ├── review_health_check.py
│   └── simulate_action.py        # counterfactual revenue simulation
└── schema.py              # trace schema (AgentRun, Step, RunMetadata)
```

The full diagram (Mermaid plus an ASCII fallback) and a component table are in
[`docs/architecture.md`](docs/architecture.md).

**Two models, chosen for different jobs.** The planner runs on every loop
iteration and needs structured-output discipline and low cost, so it uses a
smaller, faster model (`claude-haiku-4-5`). The synthesizer runs once and needs
to fuse evidence across observations without inventing numbers, so it uses a
stronger one (`claude-sonnet-4-5`). Average cost lands around **$0.04 per
successful run**. The reasoning is in ADR-001.

**Guardrails are code, not prompt instructions.** `guardrails.py` caps every
run at 8 planner iterations, 40,000 tokens and $0.50, and the graph routes
through that check on every loop entry, so a planner that tried to run forever
could not bypass it.

**Evaluation was designed as a separate pipeline.** The design in ADR-001
calls for an LLM-as-judge from a different model family than the agent, to
reduce self-preference bias, scoring a 50-case suite on 7 quality axes
(`docs/report.md`, section 5.2, lists the axes). The judge harness and its
results are not in this repository,
so I do not quote scores here. What is here is the agent it evaluated.

---

## Data and modelling

- 42,931 New York City Airbnb listings from the Kaggle "New York City Airbnb
  2023, Public Data" dataset, loaded into **DuckDB** as they come (42,904
  carry a positive price; the tools filter the rest at query time)
- Hedonic price model with **137 neighborhood fixed effects** (R² = 0.525) to
  identify over- and under-pricing relative to comparable listings. The
  regression is fit on the subset that survives the price, minimum-nights and
  neighborhood-size filters (n = 41,921 in the saved traces).
- Peer-cohort **bootstrap** (1,000 resamples) for confidence intervals on
  projected uplift

The listing data is the public Kaggle dataset named above (its columns are
Inside Airbnb's summary listings format), and the saved traces under `runs/`
carry fields from it (listing ids and titles, host first names). It is not my
data, and the licence below does not cover it.

The original data source (Inside Airbnb) redacted prices partway through the
project, which forced a mid-project pivot of the ingestion pipeline. ADR-005 in
[`docs/adrs.md`](docs/adrs.md) records what changed and why.

---

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then add your own ANTHROPIC_API_KEY

# Download the Kaggle CSV by hand and save it as data/NYC-Airbnb-2023.csv:
# https://www.kaggle.com/datasets/godofoutcasts/new-york-city-airbnb-2023-public-data
python scripts/load_duckdb.py
python scripts/sanity_check.py

python -m stayscope.agent.run 8490 "Why is my Bed-Stuy listing underperforming?"
```

Each run prints the outcome, iteration count, token usage and cost, then saves
the full trace to `runs/{timestamp}_{listing_id}_{prompt_version}.json`.

`scripts/download_data.py` is the earlier Inside Airbnb downloader. It is kept
for the record but is not part of the working path, because the archive
snapshots it targets are no longer publicly hosted (see ADR-005).

`.env`, the DuckDB file, and the raw CSVs are intentionally untracked.

---

## Tests

The unit tests cover the pure-Python parts of the agent (the guardrail
kill-switch logic, the state reducer and the trace schema) and need no API key
and no data file:

```bash
python -m pytest tests -v
# or, without pytest:
python -m unittest discover -s tests -v
```

They also run on every push through GitHub Actions
(`.github/workflows/ci.yml`).

---

## Honest limitations

- Projected uplifts are **predictions under a counterfactual**, not identified
  causal effects. `docs/causal_validity.md` is the long version.
- The simulator can produce absurd values at the tails; the synthesizer is
  prompted to hedge against them, and one seed trace shows it doing so.
- Multi-listing queries were a known failure mode; v3 handles them with a
  graceful refusal rather than a wrong answer.
- The dataset is a single July 2023 snapshot, so there is no seasonality and no
  time-series elasticity; the price model is cross-sectional.

---

## Documentation

- [`docs/architecture.md`](docs/architecture.md): graph topology, component table, control-flow guarantees
- [`docs/adrs.md`](docs/adrs.md): five architecture decision records
- [`docs/causal_validity.md`](docs/causal_validity.md): what the numbers can and cannot support, and the observed failure modes
- [`docs/prompts.md`](docs/prompts.md): planner prompt version log (v1 to v3) with what each change fixed
- [`docs/report.md`](docs/report.md): my draft of the Phase 2 performance report; the evaluation sections (5.1 to 5.3) are marked as not included in this repository

---

## Provenance

Built for BU.330.760 (Generative AI), Johns Hopkins Carey Business School,
Spring 2026.

The code and documentation are licensed under the MIT License; see
[`LICENSE`](LICENSE). The Airbnb data is not mine to license (see Data and
modelling above).
