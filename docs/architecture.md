# StayScope Architecture Diagram

## Overview

StayScope is a LangGraph `StateGraph` with a planner-router that selects
among five typed tool nodes, a coded guardrail check at every loop entry,
and a synthesizer node for the final answer. The graph guarantees that:
- Every loop iteration passes through the guardrail check (FinOps
  invariant — never depends on model cooperation).
- All tool outputs accumulate in state for the synthesizer.
- Termination is either via `FINISH` from the planner (success path) or
  via kill-switch (iter/tokens/cost cap).

## Mermaid source

```mermaid
flowchart TD
    Start([User prompt + listing_id]) --> Guard{Guardrails<br/>iter ≤ 8<br/>tokens ≤ 40k<br/>cost ≤ $0.50}

    Guard -- exceeded --> KillSwitch[Kill switch<br/>structured refusal]
    Guard -- ok --> Planner[Planner / Router<br/>Haiku 4.5<br/>structured JSON]

    Planner --> Dispatch[Dispatch node<br/>validates args, runs tool]

    Dispatch --> Tool1[get_listing_snapshot<br/>SQL/DuckDB]
    Dispatch --> Tool2[get_peer_benchmark<br/>SQL + percentiles]
    Dispatch --> Tool3[price_elasticity<br/>statsmodels OLS]
    Dispatch --> Tool4[review_health_check<br/>z-test + momentum]
    Dispatch --> Tool5[simulate_action<br/>NumPy bootstrap CI]

    Tool1 --> Loop{Last action<br/>= FINISH?}
    Tool2 --> Loop
    Tool3 --> Loop
    Tool4 --> Loop
    Tool5 --> Loop

    Loop -- no --> Guard
    Loop -- yes --> Synth[Synthesizer<br/>Sonnet 4.5<br/>ranked answer with CIs]

    Synth --> End([Final answer + trace JSON])
    KillSwitch --> End

    style Start fill:#E6F1FB,stroke:#185FA5
    style End fill:#E6F1FB,stroke:#185FA5
    style Guard fill:#FAEEDA,stroke:#854F0B
    style Loop fill:#FAEEDA,stroke:#854F0B
    style KillSwitch fill:#FCEBEB,stroke:#A32D2D
    style Planner fill:#EEEDFE,stroke:#534AB7
    style Synth fill:#EEEDFE,stroke:#534AB7
    style Dispatch fill:#F1EFE8,stroke:#5F5E5A
    style Tool1 fill:#E1F5EE,stroke:#0F6E56
    style Tool2 fill:#E1F5EE,stroke:#0F6E56
    style Tool3 fill:#E1F5EE,stroke:#0F6E56
    style Tool4 fill:#E1F5EE,stroke:#0F6E56
    style Tool5 fill:#E1F5EE,stroke:#0F6E56
```

## ASCII fallback (if Mermaid doesn't render in your viewer)

```
        ┌─────────────────────────────┐
        │  User prompt + listing_id   │
        └──────────────┬──────────────┘
                       │
                       ▼
        ┌─────────────────────────────┐
        │   Guardrails (every loop)   │
        │   iter ≤ 8                  │
        │   tokens ≤ 40,000           │
        │   cost ≤ $0.50              │
        └─────┬─────────────────┬─────┘
              │ exceeded        │ ok
              ▼                 ▼
        ┌──────────┐   ┌─────────────────────────┐
        │ Kill     │   │  Planner / Router       │
        │ switch   │   │  (Haiku 4.5)            │
        └────┬─────┘   │  Returns structured     │
             │         │  JSON action            │
             │         └────────────┬────────────┘
             │                      │
             │                      ▼
             │         ┌─────────────────────────┐
             │         │  Dispatch node          │
             │         │  Validates args         │
             │         │  Runs selected tool     │
             │         └────────────┬────────────┘
             │                      │
             │           ┌──────────┼──────────┬──────────┬──────────┐
             │           ▼          ▼          ▼          ▼          ▼
             │      Tool 1     Tool 2     Tool 3     Tool 4     Tool 5
             │      snapshot   peer       price      review     simulate
             │      (SQL)      bench      elast      health     action
             │      DuckDB     SQL+pct    OLS        z-test +   bootstrap
             │                            stats-     momentum   CI (NumPy)
             │                            models                           
             │           │          │          │          │          │
             │           └──────────┴──────────┼──────────┴──────────┘
             │                                 │
             │                                 ▼
             │                    ┌─────────────────────────┐
             │                    │  Last action = FINISH?  │
             │                    └──────┬──────────────┬───┘
             │                           │ no           │ yes
             │                           │              │
             │                           └──┐           ▼
             │                              │   ┌──────────────────┐
             │                              │   │ Synthesizer      │
             │                              │   │ (Sonnet 4.5)     │
             │                              │   │ Ranked answer    │
             │                              │   │ with CIs +       │
             │                              │   │ caveats          │
             │                              │   └────────┬─────────┘
             │                              │            │
             │       (loop back to          │            │
             │        Guardrails) ◄─────────┘            │
             │                                           │
             ▼                                           ▼
        ┌─────────────────────────────────────────────────┐
        │      Final answer + trace JSON (runs/*.json)     │
        └─────────────────────────────────────────────────┘
```

## Component summary

| Component | File | Role |
|---|---|---|
| State schema | `stayscope/agent/state.py` | `AgentState` TypedDict — carries trace, iteration count, tokens, cost across nodes |
| Guardrails | `stayscope/agent/guardrails.py` | Hard caps (8 iter, 40k tokens, $0.50). Coded, never prompt-based. |
| Planner / Router | `stayscope/agent/planner.py` | Haiku 4.5; returns JSON action |
| Dispatch | `stayscope/agent/dispatch.py` | Validates args, calls registered tool, appends step to trace |
| Tool registry | `stayscope/agent/tool_registry.py` | Maps tool names to callables and arg schemas |
| Synthesizer | `stayscope/agent/synthesizer.py` | Sonnet 4.5; produces final host-facing answer with citations |
| Kill switch | `stayscope/agent/graph.py` | Emits structured refusal when guardrails fire |
| 5 tools | `stayscope/tools/*.py` | All deterministic Python; return structured JSON with `caveats` lists |
| Data plane | `stayscope.duckdb` | Single read-only DuckDB; Kaggle NYC Airbnb 2023 (~43k listings) |

## Control flow guarantees

1. **Guardrails on every iteration.** The graph routes through `guard`
   on entry and again after every dispatch, so even if the planner
   tries to run forever, it cannot bypass the hard caps.

2. **One LLM call per planner step.** The planner runs once per
   iteration, returning exactly one `next_action`. There is no nested
   LLM call inside any tool.

3. **No data mutation.** The DuckDB connection is `read_only=True`;
   no tool can write back to the data plane. The trace file in `runs/`
   is the only state that persists between runs.

4. **Tool output ⊆ synthesizer input.** Every claim in the final
   answer must originate from a tool observation visible in the trace.
   This is enforced by the synthesizer's system prompt and verified
   in all 5 seed evaluation runs.
