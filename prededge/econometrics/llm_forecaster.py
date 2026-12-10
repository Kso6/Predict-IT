"""LLM probability forecast for the generic model.

The prompt follows Halawi et al. (2024). It asks the model for a
reference class, the base rate of that class, and the factors that move
the probability away from it. PredEdge asks gpt-4o-mini 3 times, at
temperatures 0.3, 0.5 and 0.7, and combines the answers in log-odds.

A forecast costs about $0.01 for the 3 calls. Without an OpenAI key,
forecast_probability returns None.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import date

from prededge.config import config
from prededge.sentiment.scraper import Headline

logger = logging.getLogger(__name__)

# Temperatures for multi-run aggregation
_TEMPERATURES = [0.3, 0.5, 0.7]

# Extremizing parameter (Satopaa et al. 2014, Goldstein & Rothschild 2014)
# d > 1 pushes probabilities away from 0.5 (typical range 1.5-2.5)
_EXTREMIZE_D = 1.8

# Forecasts are clamped to this range and never reach 0 or 1.
_PROB_MIN = 0.02
_PROB_MAX = 0.98


@dataclass
class ForecastResult:
    """Result from the LLM-based probability forecast."""

    probability: float
    confidence: float
    reasoning: str
    reference_class: str
    base_rate: float
    factors: list[str] = field(default_factory=list)


async def forecast_probability(
    event_description: str,
    macro_regime: dict,
    headlines: list[Headline],
    market_prices: dict[str, float | None],
) -> ForecastResult | None:
    """Generate a probability forecast for a prediction market event.

    Runs 3 LLM calls at temperatures 0.3, 0.5 and 0.7, combines them with
    a trimmed mean of log-odds, then extremizes the result.

    Args:
        event_description: Full description of the event to forecast.
        macro_regime: Dict from macro_regime.get_macro_regime().
        headlines: Recent headlines from sentiment.scraper.
        market_prices: Current market prices, e.g. {"kalshi": 0.87, "polymarket": None}.

    Returns:
        ForecastResult or None if all API calls fail.
    """
    if not config.openai_api_key:
        logger.warning("No OpenAI API key configured. Skipping the LLM forecaster")
        return None

    prompt = _build_prompt(event_description, macro_regime, headlines, market_prices)

    # Run 3 calls at different temperatures
    raw_results: list[dict] = []
    for temp in _TEMPERATURES:
        result = await _call_llm(prompt, temperature=temp)
        if result is not None:
            raw_results.append(result)

    if not raw_results:
        logger.error("All LLM forecast calls failed")
        return None

    # Aggregate
    return _aggregate_forecasts(raw_results)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _build_prompt(
    event_description: str,
    macro_regime: dict,
    headlines: list[Headline],
    market_prices: dict[str, float | None],
) -> str:
    """Build the structured superforecasting prompt."""
    today = date.today().strftime("%B %d, %Y")

    # Format headlines (top 10)
    headline_lines = []
    for h in headlines[:10]:
        source_info = f" ({h.source})" if h.source else ""
        headline_lines.append(f"- {h.title}{source_info}")
    headlines_text = "\n".join(headline_lines) if headline_lines else "No recent headlines available."

    # Format market prices
    price_lines = []
    for platform, price in market_prices.items():
        if price is not None:
            price_lines.append(f"- {platform}: {price:.0%}")
        else:
            price_lines.append(f"- {platform}: not available")
    prices_text = "\n".join(price_lines) if price_lines else "No market prices available."

    # Macro summary
    macro_summary = macro_regime.get("summary", "No macro data available.")

    return f"""You are a superforecaster estimating probabilities for prediction markets. \
You are well-calibrated, meaning your 70% predictions come true about 70% of the time. \
You update beliefs incrementally and avoid anchoring too heavily on any single piece of evidence.

EVENT: {event_description}
DATE: {today}

CURRENT ECONOMIC CONDITIONS:
{macro_summary}

RECENT HEADLINES:
{headlines_text}

CURRENT MARKET PRICES:
{prices_text}

Using reference class forecasting and Bayesian reasoning:
1. What is the reference class for this event? (e.g., "US midterm elections", "Fed rate decisions in tightening cycles")
2. What is the historical base rate for this class? (a probability from 0 to 1)
3. What are 3-5 key factors that adjust the probability up or down from the base rate?
4. What is your final probability estimate after weighing all evidence?

Important guidelines:
- Never give a probability of exactly 0 or 1. Use the range [0.02, 0.98].
- If market prices are available, treat them as informative but not definitive. Markets can be wrong.
- Weight recent, specific evidence more than general priors.
- Be precise: 0.73 is better than "around 70%".

Respond with JSON only, no other text:
{{"probability": <float 0-1>, "confidence": <float 0-1>, "reasoning": "<2-3 sentences>", "reference_class": "<name>", "base_rate": <float 0-1>, "factors": ["<factor1>", "<factor2>", ...]}}"""


# ---------------------------------------------------------------------------
# LLM API call
# ---------------------------------------------------------------------------

async def _call_llm(prompt: str, temperature: float) -> dict | None:
    """Make a single OpenAI API call and parse the JSON response."""
    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=config.openai_api_key)

        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a calibrated probability forecaster. Respond only with valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=512,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        if not content:
            logger.warning("Empty response from LLM at temperature %.1f", temperature)
            return None

        parsed = json.loads(content)

        # Validate required fields
        required = {"probability", "confidence", "reasoning", "reference_class", "base_rate", "factors"}
        if not required.issubset(parsed.keys()):
            missing = required - set(parsed.keys())
            logger.warning("LLM response missing fields: %s", missing)
            return None

        # Validate probability is numeric and in range
        prob = float(parsed["probability"])
        if not (0 <= prob <= 1):
            logger.warning("LLM returned out-of-range probability: %s", prob)
            return None

        parsed["probability"] = prob
        parsed["confidence"] = float(parsed["confidence"])
        parsed["base_rate"] = float(parsed["base_rate"])

        return parsed

    except json.JSONDecodeError as e:
        logger.warning("Failed to parse LLM JSON response at temp %.1f: %s", temperature, e)
        return None
    except Exception as e:
        logger.error("LLM API call failed at temperature %.1f: %s", temperature, e)
        return None


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _aggregate_forecasts(results: list[dict]) -> ForecastResult:
    """Aggregate multiple LLM forecasts via trimmed mean of log-odds with extremizing.

    Steps:
        1. Convert each probability to log-odds: logit(p) = ln(p / (1-p))
        2. Compute trimmed mean (drop highest and lowest if >= 3 results)
        3. Convert back to probability
        4. Apply extremizing: p_ext = p^d / (p^d + (1-p)^d) where d=1.8
        5. Clamp to [0.02, 0.98]
    """
    probabilities = [_clamp(r["probability"]) for r in results]

    # Convert to log-odds
    log_odds = [math.log(p / (1.0 - p)) for p in probabilities]

    # Trimmed mean: drop min and max if we have 3+ values
    if len(log_odds) >= 3:
        sorted_lo = sorted(log_odds)
        trimmed = sorted_lo[1:-1]  # drop lowest and highest
    else:
        trimmed = log_odds

    mean_log_odds = sum(trimmed) / len(trimmed)

    # Convert back to probability
    aggregated = 1.0 / (1.0 + math.exp(-mean_log_odds))

    # Extremize
    aggregated = _extremize(aggregated, _EXTREMIZE_D)

    # Clamp
    aggregated = _clamp(aggregated)

    # Pick the result closest to the aggregated probability for reasoning
    best_idx = min(range(len(results)), key=lambda i: abs(results[i]["probability"] - aggregated))
    best = results[best_idx]

    # Average confidence across runs
    avg_confidence = sum(r["confidence"] for r in results) / len(results)
    avg_confidence = max(0.0, min(1.0, avg_confidence))

    # Merge factors from all runs (deduplicate)
    all_factors: list[str] = []
    seen: set[str] = set()
    for r in results:
        for f in r.get("factors", []):
            f_lower = f.lower().strip()
            if f_lower not in seen:
                seen.add(f_lower)
                all_factors.append(f)

    return ForecastResult(
        probability=aggregated,
        confidence=avg_confidence,
        reasoning=best.get("reasoning", ""),
        reference_class=best.get("reference_class", ""),
        base_rate=float(best.get("base_rate", 0.5)),
        factors=all_factors,
    )


def _extremize(p: float, d: float) -> float:
    """Apply extremizing transform: p_ext = p^d / (p^d + (1-p)^d).

    When d > 1, this pushes probabilities away from 0.5.
    When d = 1, this is the identity function.
    """
    if p <= 0 or p >= 1:
        return p
    p_d = p ** d
    q_d = (1.0 - p) ** d
    denominator = p_d + q_d
    if denominator == 0:
        return p
    return p_d / denominator


def _clamp(p: float) -> float:
    """Clamp probability to [0.02, 0.98]."""
    return max(_PROB_MIN, min(_PROB_MAX, p))
