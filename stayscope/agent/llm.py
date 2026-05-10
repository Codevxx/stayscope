"""
LLM client wrapper.

Centralizes all Anthropic calls so cost tracking and model selection live
in one place. The agent never touches the Anthropic SDK directly — it goes
through call_llm().

Pricing as of this build (subject to change — check anthropic.com/pricing):
  Haiku 4.5:   $1.00 / MTok in, $5.00 / MTok out
  Sonnet 4.5:  $3.00 / MTok in, $15.00 / MTok out

Models are addressed by family name, not pinned version, so this code stays
forward-compatible with model rotations.
"""
from __future__ import annotations
import os
from typing import Any
from dotenv import load_dotenv
import anthropic

load_dotenv()

_CLIENT: anthropic.Anthropic | None = None


def _client() -> anthropic.Anthropic:
    global _CLIENT
    if _CLIENT is None:
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Put it in a .env file at the project root."
            )
        _CLIENT = anthropic.Anthropic(api_key=key)
    return _CLIENT


# Model family aliases — easy to swap if needed
MODELS = {
    "worker": "claude-haiku-4-5",
    "synthesizer": "claude-sonnet-4-5",
}

# Per-MTok pricing — update from anthropic.com/pricing if these drift
PRICING_PER_MTOK = {
    "claude-haiku-4-5":  {"in": 1.00,  "out": 5.00},
    "claude-sonnet-4-5": {"in": 3.00,  "out": 15.00},
}


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """Return USD cost for a single call."""
    p = PRICING_PER_MTOK.get(model, {"in": 3.0, "out": 15.0})
    return (tokens_in / 1_000_000) * p["in"] + (tokens_out / 1_000_000) * p["out"]


def call_llm(
    *,
    role: str,                    # "worker" or "synthesizer"
    system: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 2000,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Call Anthropic and return text + token usage + cost.

    Returns:
        {
            "text": str,
            "tokens_in": int,
            "tokens_out": int,
            "cost_usd": float,
            "model": str,
            "stop_reason": str,
        }
    """
    if role not in MODELS:
        raise ValueError(f"Unknown role {role!r}; expected one of {list(MODELS)}.")
    model = MODELS[role]
    resp = _client().messages.create(
        model=model,
        system=system,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    # Concatenate any text blocks (usually just one)
    text = "".join(
        block.text for block in resp.content
        if getattr(block, "type", None) == "text"
    )
    tokens_in = resp.usage.input_tokens
    tokens_out = resp.usage.output_tokens
    return {
        "text": text,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": estimate_cost(model, tokens_in, tokens_out),
        "model": model,
        "stop_reason": resp.stop_reason,
    }


if __name__ == "__main__":
    # Smoke test — minimum call to confirm the API key works.
    print("Testing Anthropic API connection (Haiku, ~1 cent or less)...")
    r = call_llm(
        role="worker",
        system="You are a one-word answerer.",
        messages=[{"role": "user", "content": "Reply with the word PONG and nothing else."}],
        max_tokens=10,
    )
    print(f"  model: {r['model']}")
    print(f"  reply: {r['text']!r}")
    print(f"  tokens_in: {r['tokens_in']}, tokens_out: {r['tokens_out']}")
    print(f"  cost: ${r['cost_usd']:.6f}")
    print("✓ API connection works.")
