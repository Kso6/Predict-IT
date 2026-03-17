"""Fed rate decision model — Will the Fed cut/hike/hold?

Strongest predictors:
- Spread between 2Y Treasury yield and current Fed funds rate
- Taylor Rule implied rate vs actual
- CPI YoY change
- Unemployment rate

Uses logistic regression with literature-based coefficients.
"""

from __future__ import annotations

import logging

from prededge.econometrics.data import get_latest_value, get_yoy_change
from prededge.econometrics.models import ModelResult, logistic_model

logger = logging.getLogger(__name__)

# Pre-estimated coefficients based on historical Fed decision patterns.
# The 2Y-FF spread is the strongest single predictor: when the 2Y yield
# trades significantly below the Fed funds rate, the market expects cuts.
_CUT_COEFFICIENTS = {
    "spread_2y_ff": -3.5,      # 2Y yield minus Fed funds rate; negative spread → cut likely
    "taylor_gap": -1.2,        # Taylor Rule rate minus actual; negative → over-tightened
    "cpi_yoy": -0.3,           # Higher CPI → less likely to cut
    "unemployment": 0.8,       # Higher unemployment → more likely to cut
    "spread_10y2y": -0.6,      # Inverted curve → more likely to cut
}
_CUT_INTERCEPT = 0.5

_HIKE_COEFFICIENTS = {
    "spread_2y_ff": 2.5,       # 2Y above FF → hike expected
    "taylor_gap": 1.5,         # Taylor above actual → should hike
    "cpi_yoy": 0.5,            # Higher inflation → more likely to hike
    "unemployment": -0.6,      # Low unemployment → can afford to hike
    "spread_10y2y": 0.3,       # Steep curve → economy running hot
}
_HIKE_INTERCEPT = -2.0


def estimate_fed_probability(
    action: str = "cut",
    query: str = "",
) -> ModelResult:
    """Estimate probability of a Fed rate action.

    Args:
        action: "cut", "hike", or "hold".
        query: Original query string for context.

    Returns:
        ModelResult with probability and features used.
    """
    # Detect action from query if not explicit
    if not action or action == "cut":
        query_lower = query.lower()
        if any(w in query_lower for w in ["hike", "raise", "increase", "tighten"]):
            action = "hike"
        elif any(w in query_lower for w in ["hold", "pause", "unchanged", "steady"]):
            action = "hold"
        else:
            action = "cut"

    # Fetch current macro data
    ff_rate, ff_date = get_latest_value("FEDFUNDS")
    yield_2y, _ = get_latest_value("GS2")
    yield_10y, _ = get_latest_value("GS10")
    spread_10y2y, _ = get_latest_value("T10Y2Y")
    unemployment, _ = get_latest_value("UNRATE")
    cpi_yoy = get_yoy_change("CPIAUCSL")

    # Compute derived features
    features: dict[str, float] = {}

    if ff_rate is not None and yield_2y is not None:
        features["spread_2y_ff"] = yield_2y - ff_rate

    if ff_rate is not None and cpi_yoy is not None and unemployment is not None:
        # Taylor Rule: r* + inflation + 0.5*(inflation - 2%) + 0.5*(output gap proxy)
        # Using unemployment gap as output gap proxy
        r_star = 2.5  # neutral real rate estimate
        taylor_rate = r_star + cpi_yoy + 0.5 * (cpi_yoy - 2.0) + 0.5 * (4.5 - unemployment)
        features["taylor_gap"] = taylor_rate - ff_rate

    if cpi_yoy is not None:
        features["cpi_yoy"] = cpi_yoy

    if unemployment is not None:
        features["unemployment"] = unemployment

    if spread_10y2y is not None:
        features["spread_10y2y"] = spread_10y2y

    if action == "cut":
        result = logistic_model(features, _CUT_COEFFICIENTS, _CUT_INTERCEPT)
    elif action == "hike":
        result = logistic_model(features, _HIKE_COEFFICIENTS, _HIKE_INTERCEPT)
    else:
        # "hold" = 1 - P(cut) - P(hike)
        cut_result = logistic_model(features, _CUT_COEFFICIENTS, _CUT_INTERCEPT)
        hike_result = logistic_model(features, _HIKE_COEFFICIENTS, _HIKE_INTERCEPT)
        hold_prob = max(0.01, 1.0 - cut_result.probability - hike_result.probability)
        result = ModelResult(
            probability=hold_prob,
            confidence_interval=0.10,
            model_type="logit_complement",
            features_used=features,
            diagnostics={"p_cut": cut_result.probability, "p_hike": hike_result.probability},
        )

    # Add raw input values to features for display
    display_features = dict(result.features_used)
    if ff_rate is not None:
        display_features["fed_funds_rate"] = ff_rate
    if yield_2y is not None:
        display_features["treasury_2y"] = yield_2y
    if yield_10y is not None:
        display_features["treasury_10y"] = yield_10y

    result.features_used = display_features
    return result
