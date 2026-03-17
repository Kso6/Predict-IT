"""GDP growth model — Will GDP growth exceed X%?

Nowcasts GDP using high-frequency indicators, then converts point estimate
+ standard error into a probability via the normal CDF.
"""

from __future__ import annotations

import logging
import re

from prededge.econometrics.data import (
    get_latest_value,
    get_moving_average,
    get_yoy_change,
)
from prededge.econometrics.models import ModelResult, ols_to_probability

logger = logging.getLogger(__name__)

# OLS nowcast coefficients for GDP growth rate (annualized QoQ).
# These approximate the Atlanta Fed GDPNow model's factor weights.
_COEFFICIENTS = {
    "industrial_production_yoy": 0.15,  # IP growth → GDP growth
    "retail_sales_yoy": 0.12,           # Consumer spending proxy
    "initial_claims_ma": -0.003,        # Higher claims → slower growth (in thousands)
    "payrolls_mom_change": 0.008,       # Job growth (in thousands)
    "ism_proxy": 0.05,                  # IP + retail combined as PMI proxy
}
_INTERCEPT = 1.8  # baseline growth when all features are at neutral
_RESIDUAL_STD = 0.8  # historical GDP nowcast error ~0.8pp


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
    payrolls_latest, _ = get_latest_value("PAYEMS")

    features: dict[str, float] = {}

    if ip_yoy is not None:
        features["industrial_production_yoy"] = ip_yoy

    if retail_yoy is not None:
        features["retail_sales_yoy"] = retail_yoy

    if claims_ma is not None:
        features["initial_claims_ma"] = claims_ma / 1000  # scale to thousands

    # Payrolls MoM change approximated
    if payrolls_latest is not None:
        features["payrolls_mom_change"] = 0.0  # neutral without prior month

    # ISM proxy from IP + retail
    if ip_yoy is not None and retail_yoy is not None:
        features["ism_proxy"] = (ip_yoy + retail_yoy) / 2

    if direction == "above":
        result = ols_to_probability(
            features, _COEFFICIENTS, _INTERCEPT,
            threshold=threshold,
            residual_std=_RESIDUAL_STD,
        )
    else:
        result = ols_to_probability(
            features, _COEFFICIENTS, _INTERCEPT,
            threshold=threshold,
            residual_std=_RESIDUAL_STD,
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
