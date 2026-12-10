"""GDP growth model. Estimates whether GDP growth ends above or below X%.

Nowcasts growth from monthly and weekly indicators, then turns the point
estimate and its standard error into a probability with the normal CDF.
"""

from __future__ import annotations

import logging
import re

from prededge.econometrics.data import (
    get_latest_value,
    get_mom_change,
    get_moving_average,
    get_prior_value,
    get_yoy_change,
)
from prededge.econometrics.models import ModelResult, ols_to_probability
from prededge.econometrics.training import load_coefficients

logger = logging.getLogger(__name__)

# Literature-based defaults. Sources:
# - Bok et al. (2018): NY Fed GDP nowcasting methodology
# - Giannone et al. (2008): Nowcasting with mixed-frequency data
# - Aruoba et al. (2009): Real-time measurement of business conditions
_DEFAULT_COEFFICIENTS = {
    "industrial_production_yoy": 0.15,  # Industrial production growth
    "retail_sales_yoy": 0.12,           # Consumer spending proxy
    "initial_claims_ma": -0.003,        # Jobless claims in thousands. More claims, slower growth
    "payrolls_mom_change": 0.008,       # Job growth (raw difference in thousands)
    "yield_curve_slope": 0.3,           # 10Y-2Y spread. Inversion predicts recessions
    "consumer_sentiment": 0.1,          # UMich consumer sentiment (normalized)
    "building_permits_mom": 0.05,       # Building permits MoM change
}
_DEFAULT_INTERCEPT = 1.8  # baseline growth when all features are at neutral
_DEFAULT_RESIDUAL_STD = 0.8  # typical GDP nowcast error, about 0.8 percentage points


def _load_params() -> tuple[dict[str, float], float, float]:
    trained = load_coefficients("gdp")
    if trained and "coefficients" in trained:
        logger.info("Using trained GDP coefficients (n=%s, R²=%s)",
                     trained.get("diagnostics", {}).get("n_obs", "?"),
                     trained.get("diagnostics", {}).get("r_squared", "?"))
        return (
            trained["coefficients"],
            trained.get("intercept", 0.0),
            trained.get("residual_std", _DEFAULT_RESIDUAL_STD),
        )
    return _DEFAULT_COEFFICIENTS, _DEFAULT_INTERCEPT, _DEFAULT_RESIDUAL_STD


def estimate_gdp_probability(
    threshold: float | None = None,
    direction: str = "above",
    query: str = "",
) -> ModelResult:
    """Estimate probability that GDP growth exceeds a threshold.

    Args:
        threshold: GDP growth rate threshold (e.g. 2.0 for 2%).
        direction: "above" or "below".
        query: Original query for context.
    """
    if threshold is None:
        threshold = _extract_threshold(query)
    if threshold is None:
        threshold = 2.0

    query_lower = query.lower()
    if any(w in query_lower for w in ["below", "under", "less", "negative", "recession", "contraction"]):
        direction = "below"
    if "recession" in query_lower or "contraction" in query_lower:
        threshold = 0.0  # recession = negative growth

    # Fetch indicators
    ip_yoy = get_yoy_change("INDPRO")
    retail_yoy = get_yoy_change("RSXFS")
    claims_ma = get_moving_average("ICSA", window=4)

    features: dict[str, float] = {}

    if ip_yoy is not None:
        features["industrial_production_yoy"] = ip_yoy

    if retail_yoy is not None:
        features["retail_sales_yoy"] = retail_yoy

    if claims_ma is not None:
        features["initial_claims_ma"] = claims_ma / 1000  # scale to thousands

    # Payrolls: compute raw difference in thousands (not percent change)
    payrolls_latest, _ = get_latest_value("PAYEMS")
    payrolls_prior = get_prior_value("PAYEMS", lag=1)
    if payrolls_latest is not None and payrolls_prior is not None:
        features["payrolls_mom_change"] = payrolls_latest - payrolls_prior  # raw diff in thousands

    # Yield curve slope, the 10Y-2Y spread
    t10y2y, _ = get_latest_value("T10Y2Y")
    if t10y2y is not None:
        features["yield_curve_slope"] = t10y2y

    # Consumer sentiment, centered on 70
    umcsent, _ = get_latest_value("UMCSENT")
    if umcsent is not None:
        features["consumer_sentiment"] = (umcsent - 70) / 20

    # Building permits, month-over-month change
    permits_mom = get_mom_change("PERMIT")
    if permits_mom is not None:
        features["building_permits_mom"] = permits_mom

    coef, intercept, resid_std = _load_params()

    if direction == "above":
        result = ols_to_probability(
            features, coef, intercept,
            threshold=threshold,
            residual_std=resid_std,
        )
    else:
        result = ols_to_probability(
            features, coef, intercept,
            threshold=threshold,
            residual_std=resid_std,
        )
        result = ModelResult(
            probability=1.0 - result.probability,
            confidence_interval=result.confidence_interval,
            model_type=result.model_type,
            features_used=result.features_used,
            diagnostics=result.diagnostics,
        )

    display = dict(result.features_used)
    display["threshold"] = threshold
    result.features_used = display

    return result


def _extract_threshold(query: str) -> float | None:
    patterns = [
        r"(\-?\d+\.?\d*)\s*%",
        r"(?:above|below|over|under|exceed)\s+(\-?\d+\.?\d*)",
    ]
    for pat in patterns:
        m = re.search(pat, query, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            if -10 < val < 20:
                return val
    return None
