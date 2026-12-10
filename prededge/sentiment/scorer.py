"""LLM-based sentiment scoring of news headlines."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from prededge.config import config
from prededge.sentiment.scraper import Headline

logger = logging.getLogger(__name__)


@dataclass
class SentimentResult:
    """Result from sentiment analysis."""

    score: float  # -1.0 to +1.0
    rationale: str
    headline_count: int
    source: str  # "openai", "ollama", "n/a"


async def score_sentiment(
    headlines: list[Headline],
    event_description: str,
) -> SentimentResult:
    """Score how the headlines bear on an event, from -1.0 to +1.0.

    Uses OpenAI if OPENAI_API_KEY is set, otherwise Ollama if OLLAMA_MODEL
    is set. With neither, returns a score of 0 with source "n/a".
    """
    if not headlines:
        return SentimentResult(
            score=0.0,
            rationale="No headlines available for analysis.",
            headline_count=0,
            source="n/a",
        )

    if not config.has_llm:
        return SentimentResult(
            score=0.0,
            rationale="No LLM is configured, so sentiment was not scored.",
            headline_count=len(headlines),
            source="n/a",
        )

    headline_text = "\n".join(
        f"- {h.title} ({h.source})" for h in headlines[:15]
    )

    prompt = (
        f"Score the sentiment of these headlines regarding the following event: "
        f'"{event_description}"\n\n'
        f"Headlines:\n{headline_text}\n\n"
        f"Score the overall sentiment on a scale of -1.0 (strongly negative for "
        f"the outcome occurring) to +1.0 (strongly positive for the outcome "
        f"occurring). Consider how each headline would affect the probability "
        f"of this event happening.\n\n"
        f'Respond with JSON only: {{"score": <float>, "rationale": "<one sentence>"}}'
    )

    if config.openai_api_key:
        return await _score_openai(prompt, len(headlines))

    if config.ollama_model:
        return await _score_ollama(prompt, len(headlines))

    return SentimentResult(
        score=0.0,
        rationale="No LLM configured.",
        headline_count=len(headlines),
        source="n/a",
    )


async def _score_openai(prompt: str, count: int) -> SentimentResult:
    """Score with OpenAI. The async client keeps the TUI event loop free."""
    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=config.openai_api_key)
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )

        response_text = response.choices[0].message.content or ""
        parsed = _parse_response(response_text)

        return SentimentResult(
            score=parsed["score"],
            rationale=parsed["rationale"],
            headline_count=count,
            source="openai",
        )

    except Exception as e:
        logger.error("OpenAI API error: %s", e)
        return SentimentResult(
            score=0.0,
            rationale=f"OpenAI API error: {e}",
            headline_count=count,
            source="error",
        )


async def _score_ollama(prompt: str, count: int) -> SentimentResult:
    """Score using local Ollama model."""
    try:
        import httpx

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{config.ollama_url}/api/generate",
                json={
                    "model": config.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            response_text = data.get("response", "")

        parsed = _parse_response(response_text)

        return SentimentResult(
            score=parsed["score"],
            rationale=parsed["rationale"],
            headline_count=count,
            source="ollama",
        )

    except Exception as e:
        logger.error("Ollama error: %s", e)
        return SentimentResult(
            score=0.0,
            rationale=f"Ollama error: {e}",
            headline_count=count,
            source="error",
        )


def _parse_response(text: str) -> dict:
    """Parse LLM response to extract score and rationale."""
    # Try JSON parsing first
    try:
        # Find JSON in response
        json_match = re.search(r"\{[^}]+\}", text)
        if json_match:
            data = json.loads(json_match.group())
            score = float(data.get("score", 0))
            score = max(-1.0, min(1.0, score))
            rationale = str(data.get("rationale", ""))
            return {"score": score, "rationale": rationale}
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: extract number from text
    numbers = re.findall(r"-?\d+\.?\d*", text)
    for n in numbers:
        val = float(n)
        if -1.0 <= val <= 1.0:
            return {"score": val, "rationale": text.strip()[:200]}

    return {"score": 0.0, "rationale": "Could not parse LLM response."}
