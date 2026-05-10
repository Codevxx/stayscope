"""
Tool 4: review_health_check

Three diagnostics in one tool, all comparing a target listing to its peer
cohort (same neighbourhood + room_type):

  1. Review velocity z-test
       Is the listing's reviews_per_month significantly below the cohort?
       Uses a one-sample z-test against cohort mean and std.
  2. Review momentum
       Compare reviews_per_month (recent) to lifetime average
       (number_of_reviews / months_since_first_review proxy).
       Flag accelerating, decelerating, or stable.
  3. Dormancy flag
       Days since last_review. >180 days = severe; >90 = warning.

Returns structured diagnostics so the synthesizer can fuse them with
price/occupancy signals from Tools 2 and 3.

This replaces the original TF-IDF + χ² review-theme test from the proposal.
The Kaggle 2023 dataset has no review text, so theme analysis isn't possible.
We adapted to volumetric/temporal review signals, which still answer the
core question ("is the review side dragging this listing down?").
"""
from __future__ import annotations
from typing import Any
from datetime import date, datetime
import math
from .db import get_conn

DORMANCY_WARN_DAYS = 90
DORMANCY_SEVERE_DAYS = 180
MOMENTUM_THRESHOLD = 0.20  # ±20% to flag accelerating/decelerating
SNAPSHOT_DATE = date(2023, 7, 6)  # last_modified of the Kaggle CSV; treat as "today"


def _parse_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError:
            return None
    return None


def review_health_check(listing_id: int) -> dict[str, Any]:
    con = get_conn()
    row = con.execute("""
        SELECT id, neighbourhood, room_type, reviews_per_month,
               number_of_reviews, number_of_reviews_ltm, last_review
          FROM listings WHERE id = ? LIMIT 1
    """, [listing_id]).fetchone()
    if row is None:
        return {"error": "listing_not_found", "listing_id": listing_id}

    target = {
        "id": row[0],
        "neighbourhood": row[1],
        "room_type": row[2],
        "reviews_per_month": row[3],
        "number_of_reviews": row[4],
        "number_of_reviews_ltm": row[5],
        "last_review": _parse_date(row[6]),
    }

    # --- 1. Review velocity z-test against cohort ---
    cohort = con.execute("""
        SELECT AVG(reviews_per_month), STDDEV_POP(reviews_per_month), COUNT(*)
          FROM listings
         WHERE neighbourhood = ?
           AND room_type = ?
           AND id != ?
           AND reviews_per_month IS NOT NULL
    """, [target["neighbourhood"], target["room_type"], listing_id]).fetchone()
    cohort_mean, cohort_std, cohort_n = cohort

    velocity = {
        "cohort_n": cohort_n,
        "cohort_mean_rpm": round(cohort_mean, 3) if cohort_mean is not None else None,
        "cohort_std_rpm": round(cohort_std, 3) if cohort_std is not None else None,
        "target_rpm": target["reviews_per_month"],
    }
    if (
        target["reviews_per_month"] is not None
        and cohort_mean is not None
        and cohort_std is not None
        and cohort_std > 0
        and cohort_n >= 30
    ):
        z = (target["reviews_per_month"] - cohort_mean) / cohort_std
        velocity["z_score"] = round(z, 3)
        # Two-sided p (approximation via erf)
        p_two_sided = math.erfc(abs(z) / math.sqrt(2))
        velocity["p_value"] = round(p_two_sided, 4)
        velocity["significant_at_5pct"] = bool(p_two_sided < 0.05)
        if z < -1.96:
            velocity["finding"] = "review_velocity_significantly_below_cohort"
        elif z > 1.96:
            velocity["finding"] = "review_velocity_significantly_above_cohort"
        else:
            velocity["finding"] = "review_velocity_within_cohort_range"
    else:
        velocity["finding"] = "insufficient_cohort_data_for_z_test"

    # --- 2. Review momentum (LTM rate vs lifetime rate) ---
    momentum: dict[str, Any] = {}
    rev_total = target["number_of_reviews"] or 0
    rev_ltm = target["number_of_reviews_ltm"] or 0
    rpm = target["reviews_per_month"]

    if rpm is not None and rev_total >= 10 and rpm > 0:
        # Lifetime months estimate from total reviews / rpm (rough proxy)
        lifetime_months = rev_total / rpm if rpm > 0 else None
        ltm_rate = rev_ltm / 12.0  # reviews/month over the last 12 months
        if lifetime_months and lifetime_months > 12:
            ratio = ltm_rate / rpm
            momentum["lifetime_rate_rpm"] = round(rpm, 3)
            momentum["last_12mo_rate_rpm"] = round(ltm_rate, 3)
            momentum["momentum_ratio"] = round(ratio, 3)
            if ratio < 1 - MOMENTUM_THRESHOLD:
                momentum["finding"] = "decelerating_demand"
            elif ratio > 1 + MOMENTUM_THRESHOLD:
                momentum["finding"] = "accelerating_demand"
            else:
                momentum["finding"] = "stable_demand"
        else:
            momentum["finding"] = "insufficient_history_for_momentum"
    else:
        momentum["finding"] = "insufficient_reviews_for_momentum"

    # --- 3. Dormancy ---
    dormancy: dict[str, Any] = {}
    if target["last_review"]:
        days_since = (SNAPSHOT_DATE - target["last_review"]).days
        dormancy["days_since_last_review"] = days_since
        dormancy["last_review"] = str(target["last_review"])
        if days_since >= DORMANCY_SEVERE_DAYS:
            dormancy["finding"] = "severe_dormancy"
        elif days_since >= DORMANCY_WARN_DAYS:
            dormancy["finding"] = "moderate_dormancy"
        else:
            dormancy["finding"] = "active"
    else:
        dormancy["finding"] = "never_reviewed"

    return {
        "listing_id": listing_id,
        "snapshot_reference_date": str(SNAPSHOT_DATE),
        "review_velocity_test": velocity,
        "review_momentum": momentum,
        "dormancy": dormancy,
    }


if __name__ == "__main__":
    import json
    con = get_conn()
    test_id = con.execute("""
        SELECT id FROM listings 
         WHERE neighbourhood = 'Bedford-Stuyvesant' 
           AND room_type = 'Entire home/apt'
           AND number_of_reviews > 50
         LIMIT 1
    """).fetchone()[0]
    print(f"=== review_health_check({test_id}) ===")
    print(json.dumps(review_health_check(test_id), indent=2))

    print("\n=== Test never-reviewed listing ===")
    sparse_id = con.execute("""
        SELECT id FROM listings WHERE last_review IS NULL LIMIT 1
    """).fetchone()[0]
    print(json.dumps(review_health_check(sparse_id), indent=2))

    print("\n=== Test missing id ===")
    print(json.dumps(review_health_check(999999999), indent=2))
