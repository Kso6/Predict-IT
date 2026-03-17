"""Generic fallback model — Bayesian update with sentiment.

For any event category not covered by specialized templates.
Asks user for a base rate and applies Bayesian update using sentiment.
"""

from __future__ import annotations

import logging

from prededge.econometrics.models import ModelResult, bayesian_update

logger = logging.getLogger(__name__)


def estimate_generic_probability(
    base_rate: float = 0.5,
    sentiment_score: float = 0.0,
    query: str = "",
) -> ModelResult:
    """Estimate probability using prior + sentiment Bayesian update.

    Args:
        base_rate: User's subjective base rate probability [0, 1].
        sentiment_score: Sentiment score from news [-1, 1].
        query: Original query for context.
    """
    if sentiment_score != 0.0:
        result = bayesian_update(
            prior=base_rate,
            sentiment_score=sentiment_score,
            sentiment_weight=0.3,
        )
        result.model_type = "market_prior+sentiment"
    else:
        # No sentiment available — defer to market price
        # Use wider CI since we have no independent analysis
        is_market_based = base_rate != 0.5
        result = ModelResult(
            probability=base_rate,
            confidence_interval=0.15 if is_market_based else 0.20,
            model_type="market_prior" if is_market_based else "prior_only",
            features_used={"base_rate": base_rate},
        )

    display = dict(result.features_used)
    display["market_prior"] = base_rate
    if sentiment_score != 0.0:
        display["sentiment_score"] = sentiment_score
    result.features_used = display

    return result
