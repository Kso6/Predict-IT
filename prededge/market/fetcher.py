"""Market data fetching from Kalshi and Polymarket public APIs.

Kalshi: REST API at api.elections.kalshi.com — no auth needed for reading.
  - Series endpoint lists all series (searchable locally).
  - Events endpoint returns event-level data with nested markets.
  - Markets endpoint supports filtering by series_ticker/event_ticker.

Polymarket: Gamma API at gamma-api.polymarket.com — no auth needed.
  - CLOB API provides order book data.
  - Gamma API provides market metadata.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx
from rapidfuzz import fuzz

logger = logging.getLogger(__name__)

# API endpoints
KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
POLYMARKET_GAMMA_API = "https://gamma-api.polymarket.com"

# Cache Kalshi series list (rarely changes)
_kalshi_series_cache = None  # type: list[dict] | None
_kalshi_series_cache_time = None  # type: datetime | None


@dataclass
class MarketContract:
    """A single prediction market contract."""

    platform: str  # "kalshi" or "polymarket"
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
        try:
            kalshi_results = await _search_kalshi(client, query)
            contracts.extend(kalshi_results)
        except Exception as e:
            logger.warning("Kalshi search failed: %s", e)

        try:
            poly_results = await _search_polymarket(client, query)
            contracts.extend(poly_results)
        except Exception as e:
            logger.warning("Polymarket search failed: %s", e)

    return contracts


async def _get_kalshi_series(client: httpx.AsyncClient) -> list[dict]:
    """Fetch and cache the list of all Kalshi series."""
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


async def _search_kalshi(client: httpx.AsyncClient, query: str) -> list[MarketContract]:
    """Search Kalshi by matching query against series titles, then fetching markets."""
    contracts = []  # type: list[MarketContract]

    # Step 1: Fetch all series and find relevant ones
    all_series = await _get_kalshi_series(client)
    query_lower = query.lower()
    query_words = set(w for w in query_lower.split() if len(w) >= 2)

    matching_tickers = []
    for s in all_series:
        title = s.get("title", "").lower()
        ticker = s.get("ticker", "").lower()

        # Check relevance via multiple signals
        fuzzy_score = fuzz.token_set_ratio(query_lower, title)
        word_overlap = sum(1 for w in query_words if w in title)
        # Also check if query words appear in the ticker (e.g., "rba" in "kxrbadecision")
        ticker_overlap = sum(1 for w in query_words if w in ticker)
        # Partial matching: check if any query word is a substring of title words
        partial_match = any(
            qw in tw or tw in qw
            for qw in query_words
            for tw in title.split()
            if len(qw) >= 3 and len(tw) >= 3
        )

        score = max(
            fuzzy_score,
            word_overlap * 30,   # 2 word overlaps = 60
            ticker_overlap * 50,  # ticker match is very strong signal
        )
        if partial_match:
            score = max(score, 45)
        # Boost when query word is an exact abbreviation match in ticker
        # e.g., "rba" in "kxrbadecision" should score very high
        if ticker_overlap > 0:
            score += 20

        if score >= 40:
            matching_tickers.append((s.get("ticker", ""), s.get("title", ""), score))

    # Sort by relevance
    matching_tickers.sort(key=lambda x: x[2], reverse=True)

    # Step 2: For top matching series, fetch their markets
    # Fetch markets for top matches — generous limit needed since
    # common words like "cut"/"rates" match many irrelevant series
    for series_ticker, series_title, score in matching_tickers[:50]:
        resp = await client.get(
            f"{KALSHI_API}/markets",
            params={"series_ticker": series_ticker, "limit": 20},
        )
        if resp.status_code != 200:
            continue

        markets = resp.json().get("markets", [])
        for m in markets:
            status = m.get("status", "")

            title = m.get("title", m.get("subtitle", series_title))
            ticker = m.get("ticker", "")

            # Extract prices — try multiple fields
            # Kalshi prices may be in cents (0-100) or decimals (0-1)
            yes_price = (
                _safe_float(m.get("yes_ask"))
                or _safe_float(m.get("yes_bid"))
                or _safe_float(m.get("last_price"))
                or _safe_float(m.get("result"))  # finalized markets
                or _safe_float(m.get("yes_sub_title"))
            )
            no_price = (
                _safe_float(m.get("no_ask"))
                or _safe_float(m.get("no_bid"))
            )

            # For finalized markets, result=yes means yes_price=1.0
            result_str = str(m.get("result", "")).lower()
            if status == "finalized" and not yes_price and not no_price:
                if result_str == "yes":
                    yes_price = 1.0
                    no_price = 0.0
                elif result_str == "no":
                    yes_price = 0.0
                    no_price = 1.0

            if not no_price and yes_price:
                no_price = 100 - yes_price if yes_price > 1 else 1.0 - yes_price

            if not yes_price and not no_price:
                continue

            # Normalize from cents to 0-1 range
            if yes_price > 1:
                yes_price = yes_price / 100
            if no_price > 1:
                no_price = no_price / 100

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


async def _search_polymarket(client: httpx.AsyncClient, query: str) -> list[MarketContract]:
    """Search Polymarket via the Gamma API, filtering locally for relevance."""
    contracts = []  # type: list[MarketContract]

    # Fetch active markets sorted by volume (most liquid first)
    resp = await client.get(
        f"{POLYMARKET_GAMMA_API}/markets",
        params={"limit": 100, "order": "volume24hr", "ascending": "false", "active": "true"},
    )
    if resp.status_code != 200:
        return contracts

    all_markets = resp.json()

    # Filter by relevance locally
    query_lower = query.lower()
    query_words = set(w for w in query_lower.split() if len(w) >= 2)

    for m in all_markets:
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
                no_p = float(prices[1]) if len(prices) > 1 else (1.0 - yes_p if yes_p is not None else None)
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


def _safe_float(val: Any) -> float:
    if val is None:
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0
