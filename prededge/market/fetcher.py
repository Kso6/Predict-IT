"""Market data fetching from Kalshi and Polymarket public APIs.

Kalshi: REST API at api.elections.kalshi.com — no auth needed for reading.
  - Series endpoint lists all ~9000 series (cached, searched locally).
  - Markets endpoint returns markets per series with prices.

Polymarket: Gamma API at gamma-api.polymarket.com — no auth needed.
  - Fetches active markets, filtered locally for relevance.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx
from rapidfuzz import fuzz

logger = logging.getLogger(__name__)

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
POLYMARKET_GAMMA_API = "https://gamma-api.polymarket.com"

_kalshi_series_cache = None  # type: list[dict] | None
_kalshi_series_cache_time = None  # type: datetime | None


@dataclass
class MarketContract:
    """A single prediction market contract."""

    platform: str
    title: str
    ticker: str
    yes_price: float
    no_price: float
    volume: float | None = None
    expiry: str | None = None
    category: str | None = None
    price_change_24h: float | None = None
    fetched_at: datetime = field(default_factory=datetime.now)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def yes_cents(self) -> int:
        return round(self.yes_price * 100)

    @property
    def no_cents(self) -> int:
        return round(self.no_price * 100)

    def liquidity_score(self) -> str:
        if self.volume is None or self.volume == 0:
            return "NONE"
        if self.volume > 100000:
            return "HIGH"
        if self.volume > 10000:
            return "MEDIUM"
        return "LOW"


async def search_markets(query: str) -> list[MarketContract]:
    """Search both Kalshi and Polymarket for markets matching the query."""
    contracts = []  # type: list[MarketContract]

    async with httpx.AsyncClient(timeout=20) as client:
        # Run both platform searches concurrently
        kalshi_task = asyncio.create_task(_search_kalshi(client, query))
        poly_task = asyncio.create_task(_search_polymarket(client, query))

        kalshi_results = await kalshi_task
        poly_results = await poly_task

        contracts.extend(kalshi_results)
        contracts.extend(poly_results)

    return contracts


# ---------------------------------------------------------------------------
# Kalshi
# ---------------------------------------------------------------------------

async def _get_kalshi_series(client: httpx.AsyncClient) -> list[dict]:
    """Fetch and cache all Kalshi series (10 min TTL)."""
    global _kalshi_series_cache, _kalshi_series_cache_time

    now = datetime.now()
    if (_kalshi_series_cache is not None
            and _kalshi_series_cache_time is not None
            and (now - _kalshi_series_cache_time).seconds < 600):
        return _kalshi_series_cache

    resp = await client.get(f"{KALSHI_API}/series", params={"limit": 10000})
    if resp.status_code != 200:
        return _kalshi_series_cache or []

    series = resp.json().get("series", [])
    _kalshi_series_cache = series
    _kalshi_series_cache_time = now
    return series


def _score_series(query_lower: str, query_words: set, title: str, ticker: str) -> float:
    """Score how relevant a Kalshi series is to a query.

    Returns a relevance score (higher = more relevant).
    """
    title_lower = title.lower()
    ticker_lower = ticker.lower()

    # Fuzzy full-query match against title
    fuzzy = fuzz.token_set_ratio(query_lower, title_lower)

    # Count how many query words appear in title
    title_word_hits = sum(1 for w in query_words if w in title_lower)

    # Count how many query words appear in ticker (strong signal for abbreviations)
    ticker_hits = sum(1 for w in query_words if w in ticker_lower)

    # Check partial word matches (e.g., "rate" matching "rates")
    title_words = title_lower.split()
    partial = any(
        qw in tw or tw in qw
        for qw in query_words
        for tw in title_words
        if len(qw) >= 3 and len(tw) >= 3
    )

    # Composite score
    score = fuzzy

    # Bonus for word-level matches
    if title_word_hits >= 2:
        score = max(score, 55 + title_word_hits * 10)
    elif title_word_hits == 1:
        score = max(score, 40)

    # Strong bonus for ticker matches (abbreviations like "rba" in "kxrbadecision")
    if ticker_hits > 0:
        score = max(score, 60 + ticker_hits * 15)

    if partial:
        score = max(score, 45)

    return score


async def _fetch_series_markets(
    client: httpx.AsyncClient,
    series_ticker: str,
    series_title: str,
) -> list[MarketContract]:
    """Fetch markets for a single Kalshi series."""
    contracts = []  # type: list[MarketContract]

    try:
        resp = await client.get(
            f"{KALSHI_API}/markets",
            params={"series_ticker": series_ticker, "limit": 20},
        )
        if resp.status_code != 200:
            return contracts
    except Exception:
        return contracts

    markets = resp.json().get("markets", [])
    for m in markets:
        status = m.get("status", "")
        title = m.get("title", m.get("subtitle", series_title))
        ticker = m.get("ticker", "")

        # Extract prices — try multiple fields
        yes_price = (
            _safe_float(m.get("yes_ask"))
            or _safe_float(m.get("yes_bid"))
            or _safe_float(m.get("last_price"))
        )
        no_price = (
            _safe_float(m.get("no_ask"))
            or _safe_float(m.get("no_bid"))
        )

        # For finalized markets, derive from result
        if status == "finalized" and not yes_price and not no_price:
            result_str = str(m.get("result", "")).lower()
            if result_str == "yes":
                yes_price, no_price = 1.0, 0.0
            elif result_str == "no":
                yes_price, no_price = 0.0, 1.0

        if not no_price and yes_price:
            no_price = 100 - yes_price if yes_price > 1 else 1.0 - yes_price

        if not yes_price and not no_price:
            continue

        # Normalize from cents to 0-1
        if yes_price > 1:
            yes_price /= 100
        if no_price > 1:
            no_price /= 100

        volume = _safe_float(m.get("volume")) or _safe_float(m.get("volume_24h"))
        expiry = m.get("close_time") or m.get("expiration_time")

        contracts.append(MarketContract(
            platform="kalshi",
            title=title,
            ticker=ticker,
            yes_price=yes_price,
            no_price=no_price,
            volume=volume,
            expiry=expiry,
            category=m.get("category"),
            raw=m,
        ))

    return contracts


async def _search_kalshi(client: httpx.AsyncClient, query: str) -> list[MarketContract]:
    """Search Kalshi: match query against all series, fetch markets in parallel."""
    # Step 1: Get all series and score them
    all_series = await _get_kalshi_series(client)
    query_lower = query.lower()
    query_words = set(w for w in query_lower.split() if len(w) >= 2)

    scored = []
    for s in all_series:
        title = s.get("title", "")
        ticker = s.get("ticker", "")
        score = _score_series(query_lower, query_words, title, ticker)
        if score >= 50:
            scored.append((ticker, title, score))

    scored.sort(key=lambda x: x[2], reverse=True)

    # Step 2: Fetch markets for top matches IN PARALLEL (much faster)
    # Limit to 25 series to keep API calls reasonable
    top_series = scored[:25]

    if not top_series:
        return []

    tasks = [
        _fetch_series_markets(client, ticker, title)
        for ticker, title, _ in top_series
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    contracts = []  # type: list[MarketContract]
    for r in results:
        if isinstance(r, list):
            contracts.extend(r)

    return contracts


# ---------------------------------------------------------------------------
# Polymarket
# ---------------------------------------------------------------------------

async def _search_polymarket(client: httpx.AsyncClient, query: str) -> list[MarketContract]:
    """Search Polymarket: fetch active markets, filter locally."""
    contracts = []  # type: list[MarketContract]

    # Fetch active markets — multiple pages for broader coverage
    all_raw = []  # type: list[dict]

    # Page 1: by volume (most liquid)
    try:
        resp = await client.get(
            f"{POLYMARKET_GAMMA_API}/markets",
            params={"limit": 100, "order": "volume24hr", "ascending": "false", "active": "true"},
        )
        if resp.status_code == 200:
            all_raw.extend(resp.json())
    except Exception as e:
        logger.warning("Polymarket fetch error: %s", e)

    # Page 2: by liquidity (catches different markets)
    try:
        resp2 = await client.get(
            f"{POLYMARKET_GAMMA_API}/markets",
            params={"limit": 100, "order": "liquidity", "ascending": "false", "active": "true"},
        )
        if resp2.status_code == 200:
            # Deduplicate by conditionId
            seen = set(m.get("conditionId", "") for m in all_raw)
            for m in resp2.json():
                cid = m.get("conditionId", "")
                if cid and cid not in seen:
                    all_raw.append(m)
                    seen.add(cid)
    except Exception as e:
        logger.warning("Polymarket fetch error (page 2): %s", e)

    # Filter by relevance
    query_lower = query.lower()
    query_words = set(w for w in query_lower.split() if len(w) >= 2)

    for m in all_raw:
        title = m.get("question", m.get("title", ""))
        title_lower = title.lower()

        fuzzy_score = fuzz.token_set_ratio(query_lower, title_lower)
        word_overlap = sum(1 for w in query_words if w in title_lower)

        if fuzzy_score < 40 and word_overlap < 2:
            continue

        # Extract prices
        outcome_prices = m.get("outcomePrices", "")
        if isinstance(outcome_prices, str) and outcome_prices:
            try:
                prices = json.loads(outcome_prices)
                yes_p = float(prices[0]) if prices else None
                no_p = float(prices[1]) if len(prices) > 1 else (
                    1.0 - yes_p if yes_p is not None else None
                )
            except (json.JSONDecodeError, ValueError, IndexError):
                continue
        else:
            continue

        if yes_p is None or no_p is None:
            continue
        if yes_p == 0.0 and no_p == 0.0:
            continue

        contracts.append(MarketContract(
            platform="polymarket",
            title=title,
            ticker=m.get("conditionId", m.get("slug", "")),
            yes_price=yes_p,
            no_price=no_p,
            volume=_safe_float(m.get("volume")),
            expiry=m.get("endDate"),
            category=m.get("groupSlug"),
            raw=m,
        ))

    return contracts


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_float(val: Any) -> float:
    if val is None:
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0
