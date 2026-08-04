# StayScope — an agentic pricing coach for Airbnb hosts

StayScope diagnoses why a short-term rental listing underperforms and returns a
ranked, revenue-weighted list of actions with bootstrap confidence intervals —
for example, *"raise nightly price to $175: projected +$9.3K over 90 days,
95% CI [$8.6K, $9.6K]."*

It is a multi-step **LangGraph** agent that plans, calls analytical tools,
inspects the results, and decides what to do next — rather than a single
prompt wrapped around a model.

---

## Why this repo may be worth a look

Most LLM-agent projects stop at "it produced plausible text." The parts of this
one I would point a reviewer at first are the parts that try to establish
whether the output is actually *trustworthy*:

- **[`docs/causal_validity.md`](docs/causal_validity.md)** — an explicit account of
  what the projected uplifts can and cannot support. The hedonic model and the
  peer-cohort bootstrap are both observational; neither rules out unobserved
  confounders; neither is an experiment. The agent surfaces that limitation in
  its own output instead of hiding it behind a tighter interval.
- **[`docs/adrs.md`](docs/adrs.md)** — architecture decision records covering model
  selection, where an LLM earns its place over a deterministic rule, and the
  cost/latency tradeoffs behind each choice.
- **[`runs/`](runs/)** — real execution traces in JSON, including the runs that
  exposed bugs and limitations rather than only the ones that worked.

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
└── schema.py              # typed tool I/O contracts
```

**Two models, chosen for different jobs.** The planner runs on every loop
iteration and needs structured-output discipline and low cost, so it uses a
smaller, faster model. The synthesizer runs once and needs to fuse evidence
across observations without inventing numbers, so it uses a stronger one.
Average cost lands around **$0.04 per successful run**. The reasoning is in
ADR-001.

**Evaluation uses a different model family than production** — a deliberate
choice to reduce self-preference bias in LLM-as-judge scoring, across a
50-case suite scored on 7 quality axes.

---

## Data and modelling

- ~42K New York City Airbnb listings, loaded into **DuckDB**
- Hedonic price model with **137 neighborhood fixed effects** (R² ≈ 0.53) to
  identify over- and under-pricing relative to comparable listings
- Peer-cohort **bootstrap** for confidence intervals on projected uplift

The original data source redacted prices partway through the project, which
forced a mid-project pivot of the ingestion pipeline — see the commit history.

---

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then add your own ANTHROPIC_API_KEY

python scripts/download_data.py
python scripts/load_duckdb.py
python scripts/sanity_check.py

python -m stayscope.agent.run --listing-id 8490
```

`.env`, the DuckDB file, and the raw CSVs are intentionally untracked.

---

## Honest limitations

- Projected uplifts are **predictions under a counterfactual**, not identified
  causal effects. `docs/causal_validity.md` is the long version.
- The simulator can produce absurd values at the tails; the synthesizer is
  prompted to hedge against them, and one seed trace shows it doing so.
- Multi-listing queries were a known failure mode; v3 handles them with a
  graceful refusal rather than a wrong answer.

---

## Provenance

Built for BU.330.760 (Generative AI), Johns Hopkins Carey Business School,
Spring 2026. The evaluation harness was built jointly with a project partner;
the agent, tools, and analysis in this repository are my own work.
