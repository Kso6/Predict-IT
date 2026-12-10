"""CPI threshold model. Estimates whether CPI inflation ends above or below X%.

Inputs: CPI level and 6-month momentum, oil, wage growth, shelter CPI,
core CPI, the 5-year breakeven rate and trimmed-mean CPI.
Model: probit. Uses the coefficients saved by --retrain when they exist.
"""

from __future__ import annotations

import logging
import re

import numpy as np

from prededge.econometrics.data import (
    get_latest_value,
    get_mom_changes,
    get_yoy_change,
    get_mom_change,
)
from prededge.econometrics.models import ModelResult, probit_model
from prededge.econometrics.training import load_coefficients

logger = logging.getLogger(__name__)

# Literature-based defaults. Sources:
# - Stock & Watson (2007): Phillips curve inflation forecasting
# - Cecchetti et al. (2007): Oil price pass-through to CPI
# - Blanchard & Galí (2007): Wage-price dynamics
_DEFAULT_COEFFICIENTS = {
    "cpi_momentum": 1.8,       # Trailing month-over-month average. Inflation persists
    "oil_yoy_change": 0.2,     # Energy pass-through, weaker since 2000
    "wage_growth": 0.6,        # Wage-price spiral
    "cpi_current_yoy": 1.2,    # Current level, the strongest near-term predictor
    "shelter_momentum": 0.5,   # Shelter is sticky and has a large CPI weight
    "shelter_cpi_yoy": 0.5,    # Shelter CPI, year over year
    "core_cpi_yoy": 0.8,       # Core CPI year over year, minus the threshold
    "breakeven_5y": 0.6,       # 5Y breakeven inflation expectations
    "trimmed_mean_cpi": 0.7,   # Trimmed-mean CPI, a trend measure that drops outliers
}
_DEFAULT_INTERCEPT = -0.8


def _load_params() -> tuple[dict[str, float], float]:
    trained = load_coefficients("inflation")
    if trained and "coefficients" in trained:
        logger.info("Using trained inflation coefficients (n=%s)",
                     trained.get("diagnostics", {}).get("n_obs", "?"))
        return trained["coefficients"], trained.get("intercept", 0.0)
    return _DEFAULT_COEFFICIENTS, _DEFAULT_INTERCEPT


def estimate_inflation_probability(
    threshold: float | None = None,
    direction: str = "above",
    query: str = "",
) -> ModelResult:
    """Estimate probability that CPI will be above/below a threshold.

    Args:
        threshold: CPI YoY threshold (e.g. 3.0 for 3%). Auto-detected from query.
        direction: "above" or "below".
        query: Original query for threshold extraction.
    """
    # Try to extract threshold from query
    if threshold is None:
        threshold = _extract_threshold(query)
    if threshold is None:
        threshold = 3.0  # default

    # Detect direction
    query_lower = query.lower()
    if "below" in query_lower or "under" in query_lower or "less" in query_lower:
        direction = "below"

    # Fetch data
    cpi_yoy = get_yoy_change("CPIAUCSL")
    mom_changes = get_mom_changes("CPIAUCSL", months=6)
    wage_growth = get_yoy_change("CES0500000003")

    features: dict[str, float] = {}

    if cpi_yoy is not None:
        features["cpi_current_yoy"] = cpi_yoy - threshold  # distance from threshold

    if mom_changes:
        features["cpi_momentum"] = np.mean(mom_changes)  # avg recent MoM

    oil_yoy = get_yoy_change("DCOILWTICO")
    if oil_yoy is not None:
        features["oil_yoy_change"] = oil_yoy

    if wage_growth is not None:
        features["wage_growth"] = wage_growth - 3.0  # above 3% = inflationary

    # Shelter momentum approximated from overall CPI momentum
    if mom_changes and len(mom_changes) >= 3:
        features["shelter_momentum"] = np.mean(mom_changes[-3:])

    # Shelter CPI, year over year
    shelter_cpi_yoy = get_yoy_change("CUSR0000SAH1")
    if shelter_cpi_yoy is not None:
        features["shelter_cpi_yoy"] = shelter_cpi_yoy

    # Core CPI year over year, minus the threshold, like cpi_current_yoy
    core_cpi_yoy = get_yoy_change("CPILFESL")
    if core_cpi_yoy is not None:
        features["core_cpi_yoy"] = core_cpi_yoy - threshold

    # 5-year breakeven inflation, minus the threshold
    breakeven_5y, _ = get_latest_value("T5YIE")
    if breakeven_5y is not None:
        features["breakeven_5y"] = breakeven_5y - threshold

    # Trimmed-mean CPI
    trimmed_mean_cpi = get_yoy_change("TRMMEANCPIM159SFRBCLE")
    if trimmed_mean_cpi is not None:
        features["trimmed_mean_cpi"] = trimmed_mean_cpi

    coef, intercept = _load_params()
    result = probit_model(features, coef, intercept)

    if direction == "below":
        result = ModelResult(
            probability=1.0 - result.probability,
            confidence_interval=result.confidence_interval,
            model_type=result.model_type,
            features_used=result.features_used,
            diagnostics=result.diagnostics,
        )

    # Add display features
    display = dict(result.features_used)
    if cpi_yoy is not None:
        display["cpi_yoy_current"] = cpi_yoy
    display["threshold"] = threshold
    display["direction"] = 1.0 if direction == "above" else 0.0
    result.features_used = display

    return result


def _extract_threshold(query: str) -> float | None:
    """Extract a numeric threshold from the query string."""
    # Match patterns like "above 3%", "over 2.5%", "CPI 3.5"
    patterns = [
        r"(\d+\.?\d*)\s*%",
        r"(?:above|below|over|under|exceed)\s+(\d+\.?\d*)",
    ]
    for pat in patterns:
        m = re.search(pat, query, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            if 0 < val < 30:  # sanity check
                return val
    return None
