"""Fed rate decision model. Estimates whether the Fed cuts, hikes or holds.

Main inputs:
- 2-year Treasury yield minus the Fed funds rate
- Taylor rule rate minus the Fed funds rate
- CPI, year over year
- Unemployment rate

Logistic regression. Uses the coefficients saved by --retrain when they
exist, and defaults from published studies otherwise.
"""

from __future__ import annotations

import logging

from prededge.econometrics.data import get_latest_value, get_yoy_change
from prededge.econometrics.models import ModelResult, logistic_model
from prededge.econometrics.training import load_coefficients

logger = logging.getLogger(__name__)

# Default coefficients, used until --retrain saves fitted ones. Taken from
# studies of Fed reaction functions:
# - Kuttner (2001): Fed funds futures as predictors
# - Taylor (1993): Taylor Rule specification
# - Bernanke & Blinder (1992): Federal funds rate and credit channels
_DEFAULT_CUT_COEFFICIENTS = {
    "spread_2y_ff": -2.2,      # 2Y yield minus Fed funds rate. A negative spread predicts a cut (Kuttner 2001)
    "taylor_gap": -1.2,        # Taylor rule rate minus actual. Negative means policy is too tight
    "cpi_yoy": -0.3,           # Higher CPI makes a cut less likely
    "unemployment": 0.8,       # Higher unemployment makes a cut more likely
    "spread_10y2y": -0.6,      # An inverted curve makes a cut more likely
    "nfci": -0.4,              # Financial stress makes a cut more likely
    "core_pce_yoy": -0.2,      # Core PCE (Fed's preferred inflation measure)
}
_DEFAULT_CUT_INTERCEPT = -1.2

_DEFAULT_HIKE_COEFFICIENTS = {
    "spread_2y_ff": 2.5,       # 2Y yield above Fed funds predicts a hike
    "taylor_gap": 1.5,         # Taylor rule rate above actual points to a hike
    "cpi_yoy": 0.5,            # Higher inflation makes a hike more likely
    "unemployment": -0.6,      # Low unemployment leaves room to hike
    "spread_10y2y": 0.3,       # A steep curve signals a hot economy
    "nfci": 0.3,               # Loose financial conditions make a hike more likely
    "core_pce_yoy": 0.4,       # Core PCE (Fed's preferred inflation measure)
}
_DEFAULT_HIKE_INTERCEPT = -1.4


def _load_cut_params() -> tuple[dict[str, float], float]:
    trained = load_coefficients("fed_rates_cut")
    if trained and "coefficients" in trained:
        logger.info("Using trained fed_rates_cut coefficients (n=%s, R²=%s)",
                     trained.get("diagnostics", {}).get("n_obs", "?"),
                     trained.get("diagnostics", {}).get("pseudo_r2", "?"))
        return trained["coefficients"], trained.get("intercept", 0.0)
    return _DEFAULT_CUT_COEFFICIENTS, _DEFAULT_CUT_INTERCEPT


def _load_hike_params() -> tuple[dict[str, float], float]:
    trained = load_coefficients("fed_rates_hike")
    if trained and "coefficients" in trained:
        logger.info("Using trained fed_rates_hike coefficients")
        return trained["coefficients"], trained.get("intercept", 0.0)
    return _DEFAULT_HIKE_COEFFICIENTS, _DEFAULT_HIKE_INTERCEPT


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
        # Estimate r* from real 5Y forward rate (FRED: DFII5) when available
        r_star_val, _ = get_latest_value("DFII5")
        if r_star_val is None:
            # Fallback: estimate from 10Y TIPS yield (FRED: DFII10)
            r_star_val, _ = get_latest_value("DFII10")
        if r_star_val is None:
            # Last resort: 10Y nominal yield minus CPI inflation
            nom_10y, _ = get_latest_value("GS10")
            if nom_10y is not None:
                r_star_val = nom_10y - cpi_yoy
            else:
                r_star_val = 2.5  # fixed fallback

        # CBO natural rate of unemployment, FRED series NROU
        nairu, _ = get_latest_value("NROU")
        if nairu is None:
            nairu = 4.5  # fallback if FRED series unavailable

        taylor_rate = r_star_val + cpi_yoy + 0.5 * (cpi_yoy - 2.0) + 0.5 * (nairu - unemployment)
        features["taylor_gap"] = taylor_rate - ff_rate

    if cpi_yoy is not None:
        features["cpi_yoy"] = cpi_yoy

    if unemployment is not None:
        features["unemployment"] = unemployment

    if spread_10y2y is not None:
        features["spread_10y2y"] = spread_10y2y

    # National Financial Conditions Index, a financial stress measure
    nfci, _ = get_latest_value("NFCI")
    if nfci is not None:
        features["nfci"] = nfci

    # Core PCE, the Fed's preferred inflation measure
    core_pce_yoy = get_yoy_change("PCEPILFE")
    if core_pce_yoy is not None:
        features["core_pce_yoy"] = core_pce_yoy

    cut_coef, cut_int = _load_cut_params()
    hike_coef, hike_int = _load_hike_params()

    if action == "cut":
        result = logistic_model(features, cut_coef, cut_int)
    elif action == "hike":
        result = logistic_model(features, hike_coef, hike_int)
    else:
        # "hold" = 1 - P(cut) - P(hike)
        cut_result = logistic_model(features, cut_coef, cut_int)
        hike_result = logistic_model(features, hike_coef, hike_int)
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
