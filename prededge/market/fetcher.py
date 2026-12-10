"""Market search on Kalshi and Polymarket through their public APIs.

Kalshi's REST API at api.elections.kalshi.com needs no key for reads. The
series endpoint lists about 9000 series. This module caches that list for
10 minutes, scores each series against the query, and fetches markets for
the top 25.

Polymarket's Gamma API at gamma-api.polymarket.com needs no key. This
module fetches the top 100 active markets by 24-hour volume and the top
100 by liquidity, then keeps the ones that match the query.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx
from rapidfuzz import fuzz

logger = logging.getLogger(__name__)

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
POLYMARKET_GAMMA_API = "https://gamma-api.polymarket.com"

_COMMON_WORDS = frozenset({
    "will", "the", "before", "after", "above", "below", "more", "than",
    "what", "when", "how", "this", "that", "from", "with", "have", "been",
    "does", "rate", "rates", "price", "increase", "decrease", "cut",
    "change", "market", "next", "year", "month", "day", "week",
    # Month names match too many unrelated series
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    # Short generic words
    "for", "and", "not", "are", "was", "but", "all", "can", "had", "her",
    "one", "our", "out", "new", "now", "way", "may", "any", "its",
})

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
    """Fetch all Kalshi series and cache them for 10 minutes."""
    global _kalshi_series_cache, _kalshi_series_cache_time

    now = datetime.now()
    if (_kalshi_series_cache is not None
            and _kalshi_series_cache_time is not None
            and (now - _kalshi_series_cache_time).total_seconds() < 600):
        return _kalshi_series_cache

    resp = await client.get(f"{KALSHI_API}/series", params={"limit": 10000})
    if resp.status_code != 200:
        return _kalshi_series_cache or []

    series = resp.json().get("series", [])
    _kalshi_series_cache = series
    _kalshi_series_cache_time = now
    return series


def _score_series(query_lower: str, query_words: set, title: str, ticker: str) -> float:
    """Score how well a Kalshi series matches a query. Higher is better."""
    title_lower = title.lower()
    ticker_lower = ticker.lower()

    # Split into word sets for exact word-boundary matching
    title_word_set = set(re.findall(r'[a-z0-9]+', title_lower))

    # Fuzzy full-query match against title
    fuzzy = fuzz.token_set_ratio(query_lower, title_lower)

    # Count query words that appear as exact words in title (not substring)
    title_word_hits = sum(1 for w in query_words if w in title_word_set)

    # Count distinctive (non-common) word hits in title
    distinctive_title_hits = sum(
        1 for w in query_words
        if w in title_word_set and w not in _COMMON_WORDS and len(w) >= 3
    )

    # Ticker matches use non-common words only. Substring matching is fine
    # here because tickers are joined abbreviations like "kxrbadecision".
    ticker_hits = sum(
        1 for w in query_words
        if w in ticker_lower and w not in _COMMON_WORDS and len(w) >= 3
    )

    # The score is a sum, so each extra matching signal raises it.
    score = fuzzy  # 0 to 100
    score += distinctive_title_hits * 25  # +25 per distinctive word
    score += ticker_hits * 30  # +30 per ticker match

    # +3 per common word in the title
    common_title_hits = title_word_hits - distinctive_title_hits
    score += common_title_hits * 3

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

        # Kalshi returns dollar prices in fields ending in _dollars.
        yes_price = (
            _safe_float(m.get("yes_ask_dollars"))
            or _safe_float(m.get("yes_bid_dollars"))
            or _safe_float(m.get("last_price_dollars"))
            or _safe_float(m.get("yes_ask"))
            or _safe_float(m.get("yes_bid"))
            or _safe_float(m.get("last_price"))
        )
        no_price = (
            _safe_float(m.get("no_ask_dollars"))
            or _safe_float(m.get("no_bid_dollars"))
            or _safe_float(m.get("no_ask"))
            or _safe_float(m.get("no_bid"))
        )

        # A finalized market with no prices gets 1.0 or 0.0 from its result.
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

        volume = _safe_float(m.get("volume_fp")) or _safe_float(m.get("volume")) or _safe_float(m.get("volume_24h_fp")) or _safe_float(m.get("volume_24h"))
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
    """Score all Kalshi series against the query and fetch markets for the best matches."""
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

    # Step 2: fetch markets for the top 25 series concurrently. The cap
    # keeps the number of API calls down.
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
    """Fetch active Polymarket markets and keep the ones that match the query."""
    contracts = []  # type: list[MarketContract]

    # Two requests with different sort orders return more distinct markets.
    all_raw = []  # type: list[dict]

    # Request 1: top 100 by 24-hour volume
    try:
        resp = await client.get(
            f"{POLYMARKET_GAMMA_API}/markets",
            params={"limit": 100, "order": "volume24hr", "ascending": "false", "active": "true"},
        )
        if resp.status_code == 200:
            all_raw.extend(resp.json())
    except Exception as e:
        logger.warning("Polymarket fetch error: %s", e)

    # Request 2: top 100 by liquidity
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
        # Split title into individual words for exact word boundary matching.
        # This prevents "fed" from matching "FalleN" as a substring.
        title_words = set(re.findall(r'[a-z0-9]+', title_lower))

        fuzzy_score = fuzz.token_set_ratio(query_lower, title_lower)
        word_overlap = sum(
            1 for w in query_words
            if len(w) >= 2 and w not in _COMMON_WORDS and w in title_words
        )

        # A distinctive word has 3 or more characters, is not in
        # _COMMON_WORDS, and appears as a whole word in the title. This
        # matches acronyms like "rba", "fed", "btc" and "gdp" without
        # matching names like "FalleN".
        has_distinctive = any(
            w in title_words
            for w in query_words
            if len(w) >= 3 and w not in _COMMON_WORDS
        )

        # Keep the market if it shares 2 or more words with the query or
        # has a distinctive word match.
        if fuzzy_score < 50 and word_overlap < 2 and not has_distinctive:
            continue
        if fuzzy_score >= 50 and not has_distinctive and word_overlap < 2:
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
