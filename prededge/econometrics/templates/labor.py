"""Unemployment model. Estimates whether the unemployment rate ends above or below X%.

Inputs: UNRATE, JOLTS openings and quits, initial and continuing claims,
nonfarm payrolls, labor force participation and the Sahm rule.
Model: probit. Uses the coefficients saved by --retrain when they exist.
"""

from __future__ import annotations

import logging
import re

from prededge.econometrics.data import (
    get_latest_value,
    get_mom_change,
    get_mom_changes,
    get_moving_average,
    get_prior_value,
)
from prededge.econometrics.models import ModelResult, probit_model
from prededge.econometrics.training import load_coefficients

logger = logging.getLogger(__name__)

# Literature-based defaults. Sources:
# - Barnichon & Nekarda (2012): Beveridge curve and unemployment dynamics
# - Sahm (2019): the Sahm rule recession indicator
# - Valletta & Kuang (2010): JOLTS as labor market tightness proxy
_DEFAULT_ABOVE_COEFFICIENTS = {
    "unrate_distance": 2.0,        # Current rate minus threshold, the strongest predictor
    "claims_trend": 0.8,           # Rising claims predict rising unemployment
    "payrolls_weakness": -0.5,     # Weak payrolls predict rising unemployment
    "jolts_tightness": -0.6,       # Fewer openings predict rising unemployment
    "lfpr_change": -0.3,           # Falling participation can mask true unemployment
    "sahm_rule": 1.5,             # Sahm rule. Above 0.5 signals a recession
    "cont_claims_norm": 0.4,      # Continuing claims (normalized)
    "unrate_momentum": 1.2,       # 3-month unemployment rate change
    "quits_rate_norm": -0.3,      # JOLTS quits rate. More quits means a tighter market
}
_DEFAULT_INTERCEPT = 0.0


def _load_params() -> tuple[dict[str, float], float]:
    trained = load_coefficients("labor")
    if trained and "coefficients" in trained:
        logger.info("Using trained labor coefficients (n=%s)",
                     trained.get("diagnostics", {}).get("n_obs", "?"))
        return trained["coefficients"], trained.get("intercept", 0.0)
    return _DEFAULT_ABOVE_COEFFICIENTS, _DEFAULT_INTERCEPT


def estimate_labor_probability(
    threshold: float | None = None,
    direction: str = "above",
    query: str = "",
) -> ModelResult:
    """Estimate probability that unemployment crosses a threshold.

    Args:
        threshold: Unemployment rate threshold (e.g. 4.5 for 4.5%).
        direction: "above" or "below".
        query: Original query for context.
    """
    if threshold is None:
        threshold = _extract_threshold(query)
    if threshold is None:
        threshold = 4.5

    query_lower = query.lower()
    if any(w in query_lower for w in ["below", "under", "less", "fall", "drop"]):
        direction = "below"

    # Fetch data
    unrate, _ = get_latest_value("UNRATE")
    claims_ma = get_moving_average("ICSA", window=4)
    cont_claims, _ = get_latest_value("CCSA")
    payrolls, _ = get_latest_value("PAYEMS")
    jolts, _ = get_latest_value("JTSJOL")
    lfpr, _ = get_latest_value("CIVPART")

    features: dict[str, float] = {}

    if unrate is not None:
        features["unrate_distance"] = unrate - threshold

    if claims_ma is not None:
        # Centered on 220K claims. 300K or more is weak.
        features["claims_trend"] = (claims_ma - 220000) / 100000

    payrolls_mom = get_mom_change("PAYEMS")
    if payrolls_mom is not None:
        # A negative month-over-month change means job losses. 0% is
        # neutral and -0.5% is very weak.
        features["payrolls_weakness"] = -payrolls_mom

    if jolts is not None:
        # JOLTS openings in thousands. Above 8000 is tight, below 6000 is loose.
        features["jolts_tightness"] = (jolts - 7000) / 2000

    lfpr_prior = get_prior_value("CIVPART", lag=1)
    if lfpr is not None and lfpr_prior is not None:
        features["lfpr_change"] = lfpr - lfpr_prior

    # Sahm rule. Above 0.5 signals a recession
    sahm, _ = get_latest_value("SAHMREALTIME")
    if sahm is not None:
        features["sahm_rule"] = sahm

    # Continuing claims, centered on 1.8 million
    if cont_claims is not None:
        features["cont_claims_norm"] = (cont_claims - 1800000) / 500000

    # Unemployment momentum, the 3-month change
    unrate_mom_changes = get_mom_changes("UNRATE", months=3)
    if unrate_mom_changes and len(unrate_mom_changes) >= 3:
        features["unrate_momentum"] = sum(unrate_mom_changes)

    # JOLTS quits rate. More quits means a tighter labor market
    quits_rate, _ = get_latest_value("JTSQUR")
    if quits_rate is not None:
        features["quits_rate_norm"] = (quits_rate - 2.5) / 0.5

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

    display = dict(result.features_used)
    if unrate is not None:
        display["current_unrate"] = unrate
    display["threshold"] = threshold
    result.features_used = display

    return result


def _extract_threshold(query: str) -> float | None:
    patterns = [
        r"(\d+\.?\d*)\s*%",
        r"(?:above|below|over|under|exceed|reach)\s+(\d+\.?\d*)",
    ]
    for pat in patterns:
        m = re.search(pat, query, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            if 2 < val < 15:  # reasonable unemployment range
                return val
    return None
