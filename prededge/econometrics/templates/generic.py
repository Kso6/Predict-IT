"""Generic fallback model — 4-layer estimation pipeline.

For any event category not covered by specialized templates.
Implements a 4-layer pipeline: Market Prior -> Macro Regime -> LLM Forecast
-> Bayesian Synthesis.
"""

from __future__ import annotations

import logging
import math

from prededge.econometrics.models import ModelResult

logger = logging.getLogger(__name__)


async def estimate_generic_probability(
    base_rate: float = 0.5,
    sentiment_score: float = 0.0,
    query: str = "",
    event_title: str = "",
    market_prices: dict[str, float | None] | None = None,
    headlines: list | None = None,
) -> ModelResult:
    """Estimate probability using a 4-layer pipeline.

    Layers:
        1. Market Prior — use market_prices if provided
        2. Macro Regime — adjust prior by macro environment signal
        3. LLM Forecast — structured probability forecast via LLM
        4. Bayesian Synthesis — combine layers via weighted log-odds

    Args:
        base_rate: Market-derived base rate probability [0, 1].
        sentiment_score: Sentiment score from news [-1, 1].
        query: Original query for context.
        event_title: Title of the prediction market event.
        market_prices: Platform prices, e.g. {"kalshi": 0.65, "polymarket": 0.63}.
        headlines: List of Headline objects from sentiment scraper.
    """
    features: dict[str, float] = {}
    model_layers: list[str] = []

    # ------------------------------------------------------------------
    # Layer 1: Market Prior
    # ------------------------------------------------------------------
    market_prior = base_rate
    is_market_based = base_rate != 0.5
    features["market_prior"] = market_prior
    if is_market_based:
        model_layers.append("market_prior")

    if sentiment_score != 0.0:
        features["sentiment_score"] = sentiment_score

    # ------------------------------------------------------------------
    # Layer 2: Macro Regime
    # ------------------------------------------------------------------
    macro_data = None
    macro_signal = 0.0
    try:
        from prededge.econometrics.macro_regime import get_macro_regime

        macro_data = get_macro_regime()
        regime = macro_data.get("regime", "stable")
        features["macro_regime"] = regime
        features["macro_recession_prob"] = macro_data.get("recession_probability", 0.0)

        # Convert regime to a directional signal for probability adjustment
        regime_signal_map = {
            "expansion": 0.07,
            "stable": 0.0,
            "contraction": -0.07,
            "crisis": -0.10,
        }
        macro_signal = regime_signal_map.get(regime, 0.0)

        if macro_data.get("yield_curve_signal") == "inverted":
            macro_signal -= 0.03
        if macro_data.get("labor_market") == "weak":
            macro_signal -= 0.03
        elif macro_data.get("labor_market") == "strong":
            macro_signal += 0.02

        features["macro_signal"] = macro_signal
        model_layers.append("macro_regime")
        logger.info("Macro regime: %s (signal=%.3f)", regime, macro_signal)

    except Exception as e:
        logger.warning("Layer 2 (macro regime) failed: %s", e)

    # ------------------------------------------------------------------
    # Layer 3: LLM Forecast
    # ------------------------------------------------------------------
    llm_probability = None
    try:
        from prededge.econometrics.llm_forecaster import forecast_probability

        llm_result = await forecast_probability(
            event_description=event_title or query,
            macro_regime=macro_data if macro_data is not None else {},
            headlines=headlines or [],
            market_prices=market_prices or {},
        )

        if llm_result is not None and llm_result.probability > 0:
            llm_probability = llm_result.probability
            features["llm_forecast"] = llm_probability
            features["llm_confidence"] = llm_result.confidence
            features["llm_base_rate"] = llm_result.base_rate
            features["llm_reference_class"] = llm_result.reference_class
            model_layers.append("llm_forecast")
            logger.info(
                "LLM forecast: %.1f%% (confidence=%.2f, ref=%s)",
                llm_probability * 100,
                llm_result.confidence,
                llm_result.reference_class,
            )

    except Exception as e:
        logger.warning("Layer 3 (LLM forecast) failed: %s", e)

    # ------------------------------------------------------------------
    # Layer 4: Bayesian Synthesis
    # ------------------------------------------------------------------
    probability, ci, model_type = _synthesize(
        market_prior=market_prior,
        is_market_based=is_market_based,
        macro_signal=macro_signal,
        llm_probability=llm_probability,
        sentiment_score=sentiment_score,
        model_layers=model_layers,
    )

    features["final_probability"] = probability
    features["synthesis_method"] = model_type

    return ModelResult(
        probability=probability,
        confidence_interval=ci,
        model_type=model_type,
        features_used=features,
    )


def _synthesize(
    *,
    market_prior: float,
    is_market_based: bool,
    macro_signal: float,
    llm_probability: float | None,
    sentiment_score: float,
    model_layers: list[str],
) -> tuple[float, float, str]:
    """Combine layers via weighted log-odds averaging.

    Returns:
        (probability, confidence_interval, model_type)
    """
    if llm_probability is not None and is_market_based:
        # Full synthesis: weighted average of log-odds
        # Market prior weight=0.3, LLM forecast weight=0.7
        market_lo = _to_log_odds(market_prior)
        llm_lo = _to_log_odds(llm_probability)
        combined_lo = 0.3 * market_lo + 0.7 * llm_lo

        # Apply macro signal as an additive adjustment in log-odds space
        combined_lo += macro_signal * 2.0  # scale signal for log-odds

        # Apply sentiment as a small additional adjustment
        if sentiment_score != 0.0:
            combined_lo += sentiment_score * 0.15

        probability = _from_log_odds(combined_lo)
        ci = 0.08  # tighter CI with multiple signals
        model_type = "llm_forecast+macro"
        return probability, ci, model_type

    elif llm_probability is not None:
        # LLM forecast available but no market price (base_rate=0.5)
        llm_lo = _to_log_odds(llm_probability)
        llm_lo += macro_signal * 2.0
        if sentiment_score != 0.0:
            llm_lo += sentiment_score * 0.15
        probability = _from_log_odds(llm_lo)
        ci = 0.10
        model_type = "llm_forecast+macro"
        return probability, ci, model_type

    elif macro_signal != 0.0 and is_market_based:
        # Macro regime available but no LLM — adjust market prior
        adjusted = market_prior + macro_signal
        # Apply sentiment if available
        if sentiment_score != 0.0:
            adjusted += sentiment_score * 0.05
        probability = max(0.01, min(0.99, adjusted))
        ci = 0.12
        model_type = "macro_regime"
        if sentiment_score != 0.0:
            model_type = "macro_regime+sentiment"
        return probability, ci, model_type

    elif sentiment_score != 0.0 and is_market_based:
        # Only sentiment available — Bayesian update on market prior
        from prededge.econometrics.models import bayesian_update

        result = bayesian_update(
            prior=market_prior,
            sentiment_score=sentiment_score,
            sentiment_weight=0.3,
        )
        model_type = "market_prior+sentiment"
        return result.probability, result.confidence_interval, model_type

    else:
        # Nothing available — return market prior with wide CI
        ci = 0.15 if is_market_based else 0.20
        model_type = "market_prior" if is_market_based else "prior_only"
        return market_prior, ci, model_type


def _to_log_odds(p: float) -> float:
    """Convert probability to log-odds, clamped to avoid infinities."""
    p = max(0.01, min(0.99, p))
    return math.log(p / (1.0 - p))


def _from_log_odds(lo: float) -> float:
    """Convert log-odds back to probability, clamped to [0.01, 0.99]."""
    try:
        p = 1.0 / (1.0 + math.exp(-lo))
    except OverflowError:
        p = 0.0 if lo < 0 else 1.0
    return max(0.01, min(0.99, p))
