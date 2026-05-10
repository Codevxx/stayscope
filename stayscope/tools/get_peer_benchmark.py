"""
Tool 2: get_peer_benchmark

Builds a peer cohort matching on neighborhood + room_type, then computes
percentiles (price, occupancy, reviews_per_month) over that cohort.

Note on dataset constraints: the Kaggle 2023 dataset has no `bedrooms` column,
so we relax the original proposal's peer-match rule. This is documented in
the report and is part of the "graceful degradation" story.

Cohort validity rule (enforced in the agent's output guardrail):
  same neighborhood AND same room_type AND cohort_n >= 30
"""
from __future__ import annotations
from typing import Any
from .db import get_conn

MIN_COHORT_SIZE = 30  # below this we flag the cohort as low-confidence


def get_peer_benchmark(
    listing_id: int | None = None,
    neighbourhood: str | None = None,
    room_type: str | None = None,
) -> dict[str, Any]:
    """Build a peer cohort and return percentiles + the target's position in it.

    Either pass listing_id (and we look up its neighborhood/room_type), or
    pass neighbourhood + room_type directly.

    Returns:
        Dict with cohort_n, percentile stats, and target_position.
    """
    con = get_conn()

    # Resolve target attributes
    target = None
    if listing_id is not None:
        row = con.execute("""
            SELECT neighbourhood, room_type, price_numeric, occupancy_365, 
                   reviews_per_month, number_of_reviews_ltm
              FROM listings WHERE id = ? LIMIT 1
        """, [listing_id]).fetchone()
        if row is None:
            return {"error": "listing_not_found", "listing_id": listing_id}
        target = {
            "neighbourhood": row[0],
            "room_type": row[1],
            "price": row[2],
            "occupancy_365": round(row[3], 3) if row[3] is not None else None,
            "reviews_per_month": row[4],
            "number_of_reviews_ltm": row[5],
        }
        neighbourhood = neighbourhood or row[0]
        room_type = room_type or row[1]

    if not neighbourhood or not room_type:
        return {
            "error": "missing_args",
            "message": "Must provide either listing_id, or both neighbourhood and room_type.",
        }

    # Cohort = same neighborhood + same room type, excluding the target itself.
    # Filter price_numeric > 0 to drop the 27 known-bad rows.
    stats = con.execute("""
        SELECT
            COUNT(*) AS n,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY price_numeric) FILTER (WHERE price_numeric > 0) AS p25_price,
            PERCENTILE_CONT(0.5)  WITHIN GROUP (ORDER BY price_numeric) FILTER (WHERE price_numeric > 0) AS p50_price,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY price_numeric) FILTER (WHERE price_numeric > 0) AS p75_price,
            PERCENTILE_CONT(0.5)  WITHIN GROUP (ORDER BY occupancy_365)  FILTER (WHERE occupancy_365 IS NOT NULL) AS p50_occupancy,
            PERCENTILE_CONT(0.5)  WITHIN GROUP (ORDER BY reviews_per_month) FILTER (WHERE reviews_per_month IS NOT NULL) AS p50_rpm,
            PERCENTILE_CONT(0.5)  WITHIN GROUP (ORDER BY number_of_reviews_ltm) FILTER (WHERE number_of_reviews_ltm IS NOT NULL) AS p50_reviews_ltm
          FROM listings
         WHERE neighbourhood = ?
           AND room_type = ?
           AND (? IS NULL OR id != ?)
    """, [neighbourhood, room_type, listing_id, listing_id]).fetchone()

    n, p25_price, p50_price, p75_price, p50_occ, p50_rpm, p50_reviews = stats

    result: dict[str, Any] = {
        "neighbourhood": neighbourhood,
        "room_type": room_type,
        "cohort_n": n,
        "low_confidence": n < MIN_COHORT_SIZE,
        "price_p25": round(p25_price, 2) if p25_price else None,
        "price_p50": round(p50_price, 2) if p50_price else None,
        "price_p75": round(p75_price, 2) if p75_price else None,
        "occupancy_p50": round(p50_occ, 3) if p50_occ is not None else None,
        "reviews_per_month_p50": round(p50_rpm, 3) if p50_rpm is not None else None,
        "reviews_ltm_p50": round(p50_reviews, 1) if p50_reviews is not None else None,
    }

    if n < MIN_COHORT_SIZE:
        result["warning"] = f"Cohort size {n} below threshold {MIN_COHORT_SIZE}; treat percentiles as suggestive only."

    # If we have a target, compute its gaps vs. the cohort medians
    if target and not result.get("error"):
        gaps = {}
        if target["price"] is not None and result["price_p50"]:
            gaps["price_vs_median"] = round(target["price"] - result["price_p50"], 2)
        if target["occupancy_365"] is not None and result["occupancy_p50"] is not None:
            gaps["occupancy_vs_median"] = round(target["occupancy_365"] - result["occupancy_p50"], 3)
        if target["reviews_per_month"] is not None and result["reviews_per_month_p50"] is not None:
            gaps["reviews_per_month_vs_median"] = round(
                target["reviews_per_month"] - result["reviews_per_month_p50"], 3
            )
        result["target"] = target
        result["gaps_vs_cohort_median"] = gaps

    return result


if __name__ == "__main__":
    # Smoke test on a real Bed-Stuy listing
    con = get_conn()
    test_id = con.execute("""
        SELECT id FROM listings 
         WHERE neighbourhood = 'Bedford-Stuyvesant' 
           AND room_type = 'Entire home/apt'
           AND price_numeric > 0
         LIMIT 1
    """).fetchone()[0]

    import json
    print(f"=== Test 1: by listing_id ({test_id}) ===")
    print(json.dumps(get_peer_benchmark(listing_id=test_id), indent=2))

    print("\n=== Test 2: by neighborhood/room_type ===")
    print(json.dumps(
        get_peer_benchmark(neighbourhood="Midtown", room_type="Entire home/apt"),
        indent=2,
    ))

    print("\n=== Test 3: tiny cohort (Staten Island shared room) ===")
    print(json.dumps(
        get_peer_benchmark(neighbourhood="Tottenville", room_type="Shared room"),
        indent=2,
    ))

    print("\n=== Test 4: missing listing ===")
    print(json.dumps(get_peer_benchmark(listing_id=999999999), indent=2))
