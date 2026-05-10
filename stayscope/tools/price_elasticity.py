"""
Tool 3: price_elasticity (cross-sectional)

Original proposal used time-series OLS on calendar.csv.gz. The Kaggle
2023 dataset has no nightly calendar, so we adapt to a cross-sectional
hedonic regression on listings:

    log(price) = α
                 + β_demand * log(reviews_per_month + ε)
                 + β_volume * log(number_of_reviews_ltm + ε)
                 + β_minnight * log(minimum_nights)
                 + neighborhood fixed effects
                 + room_type fixed effects
                 + ε_i

This estimates how price varies with demand proxies (reviews) within a
neighborhood × room_type cell. β_demand is interpreted as a *price-demand
gradient*, not a causal elasticity — we explicitly note this in the output.

For a target listing, we:
  1. Predict log(price) from the model using the listing's covariates
  2. Compare to actual log(price) → residual is "mispricing" in log dollars
  3. Convert residual to a revenue-maximizing price suggestion

Limitations (must be surfaced to the user):
  - Cross-sectional; observational, not causal
  - "Reviews per month" is a noisy demand proxy
  - Confounders that vary within (neighborhood × room_type) are not controlled
"""
from __future__ import annotations
from typing import Any
import math
import numpy as np
import pandas as pd
import statsmodels.api as sm
from .db import get_conn

# Cache the fitted model so we don't refit per call
_MODEL_CACHE: dict[str, Any] = {}


def _fit_model() -> dict[str, Any]:
    """Fit once, cache. Returns dict with model, formula, sample size, R²."""
    if "model" in _MODEL_CACHE:
        return _MODEL_CACHE

    con = get_conn()
    df = con.execute("""
        SELECT 
            id,
            price_numeric AS price,
            neighbourhood,
            room_type,
            reviews_per_month,
            number_of_reviews_ltm,
            minimum_nights
          FROM listings
         WHERE price_numeric > 0
           AND price_numeric < 5000
           AND neighbourhood IS NOT NULL
           AND room_type IS NOT NULL
           AND minimum_nights > 0
    """).fetchdf()

    # Tame the long tail and tiny corner cases
    df = df.dropna(subset=["price", "neighbourhood", "room_type", "minimum_nights"])
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0.0)
    df["number_of_reviews_ltm"] = df["number_of_reviews_ltm"].fillna(0.0)

    # Log transforms with small offset to handle zeros
    df["log_price"] = np.log(df["price"])
    df["log_rpm"] = np.log(df["reviews_per_month"] + 0.1)
    df["log_rev_ltm"] = np.log(df["number_of_reviews_ltm"] + 0.1)
    df["log_minnight"] = np.log(df["minimum_nights"])

    # Drop neighborhoods with <30 listings so FE matrix isn't crazy wide
    nbhd_counts = df.groupby("neighbourhood").size()
    keep_nbhds = nbhd_counts[nbhd_counts >= 30].index
    df = df[df["neighbourhood"].isin(keep_nbhds)].copy()

    # One-hot for FEs
    X_continuous = df[["log_rpm", "log_rev_ltm", "log_minnight"]]
    X_nbhd = pd.get_dummies(df["neighbourhood"], prefix="nbhd", drop_first=True)
    X_room = pd.get_dummies(df["room_type"], prefix="room", drop_first=True)
    X = pd.concat([X_continuous, X_nbhd, X_room], axis=1).astype(float)
    X = sm.add_constant(X)
    y = df["log_price"].astype(float)

    model = sm.OLS(y, X).fit()

    _MODEL_CACHE["model"] = model
    _MODEL_CACHE["X_columns"] = list(X.columns)
    _MODEL_CACHE["n_obs"] = int(model.nobs)
    _MODEL_CACHE["r2"] = float(model.rsquared)
    _MODEL_CACHE["beta_log_rpm"] = float(model.params["log_rpm"])
    _MODEL_CACHE["se_log_rpm"] = float(model.bse["log_rpm"])
    _MODEL_CACHE["valid_neighbourhoods"] = set(keep_nbhds)
    _MODEL_CACHE["valid_room_types"] = set(df["room_type"].unique())
    return _MODEL_CACHE


def _build_design_row(
    listing: dict[str, Any], X_columns: list[str]
) -> np.ndarray | None:
    """Build a 1×K design vector matching the trained model's columns."""
    row = {col: 0.0 for col in X_columns}
    row["const"] = 1.0
    rpm = listing.get("reviews_per_month") or 0.0
    rev_ltm = listing.get("number_of_reviews_ltm") or 0.0
    minnight = listing.get("minimum_nights") or 1
    if minnight < 1:
        return None
    row["log_rpm"] = math.log(rpm + 0.1)
    row["log_rev_ltm"] = math.log(rev_ltm + 0.1)
    row["log_minnight"] = math.log(minnight)
    nbhd_col = f"nbhd_{listing.get('neighbourhood', '')}"
    if nbhd_col in row:
        row[nbhd_col] = 1.0
    room_col = f"room_{listing.get('room_type', '')}"
    if room_col in row:
        row[room_col] = 1.0
    return np.array([row[c] for c in X_columns], dtype=float)


def price_elasticity(listing_id: int) -> dict[str, Any]:
    """Cross-sectional hedonic price model + per-listing residual.

    Args:
        listing_id: id of the target listing.

    Returns:
        Dict with model summary, prediction for the listing, residual, and
        a revenue-maximizing price band (predicted ± 1 SE).
    """
    con = get_conn()
    row = con.execute("""
        SELECT id, price_numeric, neighbourhood, room_type,
               reviews_per_month, number_of_reviews_ltm, minimum_nights
          FROM listings WHERE id = ? LIMIT 1
    """, [listing_id]).fetchone()
    if row is None:
        return {"error": "listing_not_found", "listing_id": listing_id}

    listing = {
        "id": row[0],
        "price": row[1],
        "neighbourhood": row[2],
        "room_type": row[3],
        "reviews_per_month": row[4],
        "number_of_reviews_ltm": row[5],
        "minimum_nights": row[6],
    }
    if listing["price"] is None or listing["price"] <= 0:
        return {"error": "no_price_for_listing", "listing_id": listing_id}

    fit = _fit_model()
    if listing["neighbourhood"] not in fit["valid_neighbourhoods"]:
        return {
            "error": "neighborhood_below_min_cohort",
            "listing_id": listing_id,
            "message": f"'{listing['neighbourhood']}' has fewer than 30 listings; "
                       f"FE not identified. Skipping elasticity.",
        }

    x = _build_design_row(listing, fit["X_columns"])
    if x is None:
        return {"error": "covariate_build_failed", "listing_id": listing_id}

    pred_log_price = float(np.dot(x, fit["model"].params.values))
    pred_price = float(np.exp(pred_log_price))
    actual_log_price = math.log(listing["price"])
    residual_log = actual_log_price - pred_log_price  # >0: overpriced; <0: underpriced

    # Standard error of the prediction (for a price band)
    cov = fit["model"].cov_params().values
    se_pred_log = float(np.sqrt(x @ cov @ x.T))
    band_low = float(np.exp(pred_log_price - se_pred_log))
    band_high = float(np.exp(pred_log_price + se_pred_log))

    return {
        "listing_id": listing_id,
        "actual_price": listing["price"],
        "predicted_price": round(pred_price, 2),
        "predicted_price_band_1se": [round(band_low, 2), round(band_high, 2)],
        "residual_log": round(residual_log, 4),
        "residual_pct": round((math.exp(residual_log) - 1) * 100, 1),
        "interpretation": (
            "overpriced" if residual_log > 0.05 else
            "underpriced" if residual_log < -0.05 else
            "fairly_priced"
        ),
        "model_summary": {
            "n_obs": fit["n_obs"],
            "r2": round(fit["r2"], 4),
            "beta_log_reviews_per_month": round(fit["beta_log_rpm"], 4),
            "se_beta_log_reviews_per_month": round(fit["se_log_rpm"], 4),
        },
        "method": "cross_sectional_hedonic_OLS",
        "caveats": [
            "Observational, not causal: residual reflects unmodeled confounders.",
            "Reviews per month is a noisy demand proxy.",
            "Cross-sectional only — no time-series elasticity due to no calendar data.",
            "FE absorbs neighborhood × room_type level effects, not within-cell variation.",
        ],
    }


if __name__ == "__main__":
    import json

    print("Fitting model (one-time)...")
    fit = _fit_model()
    print(f"  n={fit['n_obs']:,}  R²={fit['r2']:.4f}")
    print(f"  β(log reviews_per_month) = {fit['beta_log_rpm']:.4f} (SE {fit['se_log_rpm']:.4f})")
    print(f"  Neighborhoods retained (≥30 listings): {len(fit['valid_neighbourhoods'])}")

    con = get_conn()
    test_id = con.execute("""
        SELECT id FROM listings 
         WHERE neighbourhood = 'Bedford-Stuyvesant' 
           AND room_type = 'Entire home/apt'
           AND price_numeric > 0
         LIMIT 1
    """).fetchone()[0]
    print(f"\n=== price_elasticity({test_id}) ===")
    print(json.dumps(price_elasticity(test_id), indent=2))

    print("\n=== Test missing id ===")
    print(json.dumps(price_elasticity(999999999), indent=2))
