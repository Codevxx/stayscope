"""
Tool 5: simulate_action

Counterfactual 90-day Δ-RevPAN simulator. Composes outputs from the other
tools to produce the central math step the agent cannot skip:

  Given a target listing and a proposed action, predict the 90-day revenue
  change with a 95% bootstrap confidence interval.

Supported actions (extensible):
  - "set_price:<NEW_PRICE>"       e.g. "set_price:175"
  - "match_peer_occupancy"         lift occupancy to cohort p50, hold price
  - "match_predicted_price"        set price to model prediction (Tool 3)

The simulator builds 1,000 bootstrap samples by re-drawing peer occupancies
and reviews/month from the cohort, computing Δ-RevPAN per sample, and
returning the empirical 2.5/97.5 percentiles as the 95% CI.

Δ-RevPAN_90d = (price' × occupancy'_90d - price × occupancy_90d) × 90
where occupancy_90d ≈ occupancy_365 (no shorter-window data available).

Limitations (must be surfaced):
  - Counterfactual occupancy comes from peer cohort, not from elasticity
    on this listing's own demand curve (no time-series data available).
  - Bootstrap CI captures peer-cohort sampling variability, not model
    misspecification or unobserved confounders.
  - "Stacked" actions are NOT additive; agent must run separate sims and
    flag the interaction caveat.
"""
from __future__ import annotations
from typing import Any
import numpy as np
from .db import get_conn
from .price_elasticity import price_elasticity

N_BOOTSTRAP = 1000
HORIZON_DAYS = 90
RNG_SEED = 42


def _get_listing(con, listing_id: int) -> dict[str, Any] | None:
    row = con.execute("""
        SELECT id, price_numeric, neighbourhood, room_type, occupancy_365,
               reviews_per_month, number_of_reviews_ltm, minimum_nights
          FROM listings WHERE id = ? LIMIT 1
    """, [listing_id]).fetchone()
    if row is None:
        return None
    return {
        "id": row[0], "price": row[1], "neighbourhood": row[2],
        "room_type": row[3], "occupancy_365": row[4],
        "reviews_per_month": row[5], "number_of_reviews_ltm": row[6],
        "minimum_nights": row[7],
    }


def _cohort_occupancies(con, listing: dict[str, Any]) -> np.ndarray:
    rows = con.execute("""
        SELECT occupancy_365 FROM listings
         WHERE neighbourhood = ?
           AND room_type = ?
           AND id != ?
           AND occupancy_365 IS NOT NULL
    """, [listing["neighbourhood"], listing["room_type"], listing["id"]]).fetchall()
    return np.array([r[0] for r in rows], dtype=float)


def _parse_action(action: str) -> tuple[str, Any]:
    if action.startswith("set_price:"):
        try:
            return "set_price", float(action.split(":", 1)[1])
        except (ValueError, IndexError):
            raise ValueError(f"Bad price in action: {action!r}")
    if action == "match_peer_occupancy":
        return "match_peer_occupancy", None
    if action == "match_predicted_price":
        return "match_predicted_price", None
    raise ValueError(f"Unsupported action: {action!r}")


def simulate_action(action: str, listing_id: int) -> dict[str, Any]:
    """Run one counterfactual simulation."""
    try:
        action_type, action_arg = _parse_action(action)
    except ValueError as e:
        return {"error": "invalid_action", "message": str(e), "action": action}

    con = get_conn()
    listing = _get_listing(con, listing_id)
    if listing is None:
        return {"error": "listing_not_found", "listing_id": listing_id}
    if listing["price"] is None or listing["price"] <= 0:
        return {"error": "no_price_for_listing", "listing_id": listing_id}
    if listing["occupancy_365"] is None:
        return {"error": "no_occupancy_for_listing", "listing_id": listing_id}

    peer_occupancies = _cohort_occupancies(con, listing)
    if len(peer_occupancies) < 30:
        return {
            "error": "cohort_too_small",
            "cohort_n": int(len(peer_occupancies)),
            "message": "Need ≥30 peer listings with occupancy to simulate.",
        }

    base_price = listing["price"]
    base_occupancy = listing["occupancy_365"]
    base_revpan_90d = base_price * base_occupancy * HORIZON_DAYS

    # Determine counterfactual price and occupancy
    if action_type == "set_price":
        new_price = action_arg
        # Occupancy after price change: stay anchored to peer median (no
        # listing-level elasticity available). Caveat surfaced below.
        new_occupancy_point = float(np.median(peer_occupancies))
    elif action_type == "match_peer_occupancy":
        new_price = base_price
        new_occupancy_point = float(np.median(peer_occupancies))
    elif action_type == "match_predicted_price":
        elast = price_elasticity(listing_id)
        if "error" in elast:
            return {
                "error": "elasticity_unavailable",
                "underlying": elast["error"],
                "message": "Cannot compute predicted price; aborting simulation.",
            }
        new_price = elast["predicted_price"]
        new_occupancy_point = float(np.median(peer_occupancies))
    else:
        return {"error": "unsupported_action", "action": action}

    # Bootstrap: resample peer occupancies, compute Δ-RevPAN per sample
    rng = np.random.default_rng(RNG_SEED)
    deltas = np.empty(N_BOOTSTRAP, dtype=float)
    n_peers = len(peer_occupancies)
    for i in range(N_BOOTSTRAP):
        sample = rng.choice(peer_occupancies, size=n_peers, replace=True)
        sampled_occupancy = float(np.median(sample))
        new_revpan_90d = new_price * sampled_occupancy * HORIZON_DAYS
        deltas[i] = new_revpan_90d - base_revpan_90d

    delta_point = new_price * new_occupancy_point * HORIZON_DAYS - base_revpan_90d
    ci_low, ci_high = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))

    return {
        "listing_id": listing_id,
        "action": action,
        "horizon_days": HORIZON_DAYS,
        "baseline": {
            "price": base_price,
            "occupancy_365": round(base_occupancy, 3),
            "revpan_90d": round(base_revpan_90d, 2),
        },
        "counterfactual": {
            "price": round(new_price, 2),
            "occupancy_point_estimate": round(new_occupancy_point, 3),
            "revpan_90d": round(new_price * new_occupancy_point * HORIZON_DAYS, 2),
        },
        "delta_revpan_90d": round(delta_point, 2),
        "delta_ci95": [round(ci_low, 2), round(ci_high, 2)],
        "ci_excludes_zero": bool(ci_low > 0 or ci_high < 0),
        "n_bootstrap": N_BOOTSTRAP,
        "cohort_n": int(n_peers),
        "method": "bootstrap_peer_occupancy_resample",
        "caveats": [
            "Counterfactual occupancy assumes target adopts cohort-median behavior; not derived from listing-specific elasticity.",
            "Bootstrap CI reflects peer-sampling variance only — model misspecification and unobserved confounders are NOT in the interval.",
            "Stacked actions are not additive; run each separately and flag the interaction.",
        ],
    }


if __name__ == "__main__":
    import json
    con = get_conn()
    test_id = con.execute("""
        SELECT id FROM listings 
         WHERE neighbourhood = 'Bedford-Stuyvesant' 
           AND room_type = 'Entire home/apt'
           AND price_numeric > 0
           AND occupancy_365 IS NOT NULL
         LIMIT 1
    """).fetchone()[0]

    for action in [
        "match_peer_occupancy",
        "match_predicted_price",
        "set_price:175",
        "set_price:not_a_number",
        "do_a_backflip",
    ]:
        print(f"\n=== simulate_action({action!r}, {test_id}) ===")
        print(json.dumps(simulate_action(action, test_id), indent=2))
