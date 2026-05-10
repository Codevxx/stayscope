"""
Tool 1: get_listing_snapshot

Returns a structured snapshot of a single Airbnb listing. This is the cheapest
tool — agent should call this first to ground the diagnosis before reaching
for peer benchmarks or regressions.
"""
from __future__ import annotations
from typing import Any
from .db import get_conn


def get_listing_snapshot(listing_id: int) -> dict[str, Any]:
    """Fetch a single listing by id.

    Args:
        listing_id: Inside Airbnb listing id (integer).

    Returns:
        Dict with listing fields, or {"error": ..., "listing_id": ...} if not found.
    """
    con = get_conn()
    row = con.execute("""
        SELECT
            id,
            name,
            host_id,
            host_name,
            neighbourhood_group,
            neighbourhood,
            room_type,
            price_numeric,
            minimum_nights,
            number_of_reviews,
            number_of_reviews_ltm,
            reviews_per_month,
            last_review,
            availability_365,
            occupancy_365,
            calculated_host_listings_count,
            license
          FROM listings
         WHERE id = ?
         LIMIT 1
    """, [listing_id]).fetchone()

    if row is None:
        return {
            "error": "listing_not_found",
            "listing_id": listing_id,
            "message": f"No listing with id={listing_id} in the snapshot.",
        }

    cols = [
        "id", "name", "host_id", "host_name",
        "neighbourhood_group", "neighbourhood", "room_type",
        "price", "minimum_nights",
        "number_of_reviews", "number_of_reviews_ltm", "reviews_per_month",
        "last_review", "availability_365", "occupancy_365",
        "host_listings_count", "license",
    ]
    snap = dict(zip(cols, row))

    # Coerce date to ISO string for JSON-friendliness
    if snap.get("last_review") is not None:
        snap["last_review"] = str(snap["last_review"])

    # Round occupancy so agent doesn't choke on long floats
    if snap.get("occupancy_365") is not None:
        snap["occupancy_365"] = round(snap["occupancy_365"], 3)

    return snap


if __name__ == "__main__":
    # Smoke test on the first available Bed-Stuy listing
    con = get_conn()
    test_id = con.execute("""
        SELECT id FROM listings 
         WHERE neighbourhood = 'Bedford-Stuyvesant' 
           AND room_type = 'Entire home/apt'
           AND price_numeric > 0
         LIMIT 1
    """).fetchone()[0]
    print(f"Testing get_listing_snapshot({test_id}):")
    import json
    print(json.dumps(get_listing_snapshot(test_id), indent=2, default=str))
    print()
    print("Testing missing id:")
    print(json.dumps(get_listing_snapshot(999999999), indent=2))
