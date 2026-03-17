"""Unified price fetch via pmxt for Kalshi and Polymarket.

pmxt provides a CCXT-style unified API across prediction market exchanges.
Key objects:
- UnifiedMarket: has .marketId, .title, .outcomes, .yes, .no shorthands,
  .volume24h, .volume, .resolutionDate, .category, .tags
- MarketOutcome: has .outcomeId, .label, .price (0-1), .priceChange24h
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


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
        """Return a liquidity tier based on volume."""
        if self.volume is None or self.volume == 0:
            return "NONE"
        if self.volume > 100000:
            return "HIGH"
        if self.volume > 10000:
            return "MEDIUM"
        return "LOW"


async def search_markets(query: str) -> list[MarketContract]:
    """Search both Kalshi and Polymarket for markets matching the query."""
    contracts: list[MarketContract] = []

    # Try pmxt first
    try:
        contracts.extend(await _search_pmxt(query))
    except Exception as e:
        logger.warning("pmxt search failed: %s", e)

    # If pmxt yields nothing, try direct API fallbacks
    if not contracts:
        try:
            contracts.extend(await _search_fallback(query))
        except Exception as e:
            logger.warning("Fallback search also failed: %s", e)

    return contracts


async def _search_pmxt(query: str) -> list[MarketContract]:
    """Search via the pmxt unified API.

    pmxt exposes exchange classes (Kalshi, Polymarket) with a unified
    fetch_markets(query=...) method returning UnifiedMarket objects.
    """
    import asyncio
    import pmxt

    contracts: list[MarketContract] = []

    # Search Kalshi via pmxt unified interface (run in thread to avoid blocking)
    try:
        kalshi = pmxt.Kalshi()
        kalshi_markets = await asyncio.to_thread(kalshi.fetch_markets, query=query)
        if kalshi_markets:
            for m in kalshi_markets[:10]:
                yes_price, no_price, pc24h = _extract_pmxt_prices(m)
                if yes_price == 0.0 and no_price == 0.0:
                    continue
                contracts.append(MarketContract(
                    platform="kalshi",
                    title=_pmxt_title(m),
                    ticker=_pmxt_id(m),
                    yes_price=yes_price,
                    no_price=no_price,
                    volume=_pmxt_volume(m),
                    expiry=_pmxt_expiry(m),
                    category=_pmxt_category(m),
                    price_change_24h=pc24h,
                    raw=_pmxt_to_dict(m),
                ))
    except Exception as e:
        logger.warning("pmxt Kalshi search error: %s", e)

    # Search Polymarket via pmxt unified interface
    try:
        poly = pmxt.Polymarket()
        poly_markets = await asyncio.to_thread(poly.fetch_markets, query=query)
        if poly_markets:
            for m in poly_markets[:10]:
                yes_price, no_price, pc24h = _extract_pmxt_prices(m)
                if yes_price == 0.0 and no_price == 0.0:
                    continue
                contracts.append(MarketContract(
                    platform="polymarket",
                    title=_pmxt_title(m),
                    ticker=_pmxt_id(m),
                    yes_price=yes_price,
                    no_price=no_price,
                    volume=_pmxt_volume(m),
                    expiry=_pmxt_expiry(m),
                    category=_pmxt_category(m),
                    price_change_24h=pc24h,
                    raw=_pmxt_to_dict(m),
                ))
    except Exception as e:
        logger.warning("pmxt Polymarket search error: %s", e)

    return contracts


def _extract_pmxt_prices(market: Any) -> tuple[float, float, float | None]:
    """Extract yes/no prices and 24h price change from a pmxt UnifiedMarket.

    UnifiedMarket has .yes and .no shorthand properties that return
    MarketOutcome objects with a .price attribute (0.0 to 1.0).
    Also has .outcomes list of MarketOutcome objects.

    Returns (yes_price, no_price, price_change_24h).
    """
    yes_price = None
    no_price = None
    price_change_24h = None

    # Try .yes/.no shorthand properties first
    try:
        yes_outcome = getattr(market, "yes", None)
        if yes_outcome is not None:
            p = getattr(yes_outcome, "price", None)
            if p is not None:
                yes_price = _safe_float(p)
            pc = getattr(yes_outcome, "priceChange24h", None)
            if pc is not None:
                price_change_24h = _safe_float(pc)
    except Exception:
        pass

    try:
        no_outcome = getattr(market, "no", None)
        if no_outcome is not None:
            p = getattr(no_outcome, "price", None)
            if p is not None:
                no_price = _safe_float(p)
    except Exception:
        pass

    # Fallback to .outcomes list
    if yes_price is None and no_price is None:
        try:
            outcomes = getattr(market, "outcomes", None)
            if outcomes and len(outcomes) >= 1:
                first = outcomes[0]
                p = getattr(first, "price", None)
                if p is not None:
                    yes_price = _safe_float(p)
                # Try to extract priceChange24h from first outcome
                if price_change_24h is None:
                    pc = getattr(first, "priceChange24h", None)
                    if pc is not None:
                        price_change_24h = _safe_float(pc)
                if len(outcomes) >= 2:
                    p2 = getattr(outcomes[1], "price", None)
                    if p2 is not None:
                        no_price = _safe_float(p2)
        except Exception:
            pass

    # Derive complement when only one side is available
    if yes_price is not None and no_price is None:
        no_price = 1.0 - yes_price
    elif no_price is not None and yes_price is None:
        yes_price = 1.0 - no_price
    elif yes_price is None and no_price is None:
        # Could not extract any real price — log warning and skip
        logger.warning("Could not extract prices from market: %s", _pmxt_title(market))
        yes_price = 0.0
        no_price = 0.0

    return yes_price, no_price, price_change_24h


def _pmxt_title(market: Any) -> str:
    for attr in ("title", "description", "question"):
        val = getattr(market, attr, None)
        if val:
            return str(val)
    return "Unknown"


def _pmxt_id(market: Any) -> str:
    for attr in ("marketId", "market_id", "id"):
        val = getattr(market, attr, None)
        if val:
            return str(val)
    return ""


def _pmxt_volume(market: Any) -> float | None:
    for attr in ("volume24h", "volume", "liquidity"):
        val = getattr(market, attr, None)
        if val is not None:
            return _safe_float(val)
    return None


def _pmxt_expiry(market: Any) -> str | None:
    for attr in ("resolutionDate", "resolution_date", "endDate", "end_date"):
        val = getattr(market, attr, None)
        if val is not None:
            return str(val)
    return None


def _pmxt_category(market: Any) -> str | None:
    val = getattr(market, "category", None)
    if val:
        return str(val)
    tags = getattr(market, "tags", None)
    if tags and isinstance(tags, (list, tuple)) and tags:
        return str(tags[0])
    return None


def _pmxt_to_dict(market: Any) -> dict:
    """Convert a pmxt market object to a dict for storage."""
    try:
        if hasattr(market, "__dict__"):
            return {k: str(v) for k, v in market.__dict__.items()
                    if not k.startswith("_")}
    except Exception:
        pass
    return {}


async def _search_fallback(query: str) -> list[MarketContract]:
    """Fallback search using direct API calls if pmxt is unavailable."""
    import httpx

    contracts: list[MarketContract] = []

    # Polymarket Gamma API (public, no key needed)
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(
                "https://gamma-api.polymarket.com/markets",
                params={"slug_contains": query.lower().replace(" ", "-"), "limit": 10},
            )
            if resp.status_code == 200:
                for m in resp.json():
                    outcome_prices = m.get("outcomePrices", "")
                    if isinstance(outcome_prices, str) and outcome_prices:
                        import json
                        prices = json.loads(outcome_prices)
                        yes_p = float(prices[0]) if prices else None
                        no_p = float(prices[1]) if len(prices) > 1 else (1.0 - yes_p if yes_p is not None else None)
                    else:
                        yes_p = None
                        no_p = None
                    if yes_p is None or no_p is None:
                        logger.warning("Skipping Polymarket market with no price data: %s", m.get("question", ""))
                        continue
                    if yes_p == 0.0 and no_p == 0.0:
                        continue
                    contracts.append(MarketContract(
                        platform="polymarket",
                        title=m.get("question", m.get("title", query)),
                        ticker=m.get("conditionId", m.get("slug", "")),
                        yes_price=yes_p,
                        no_price=no_p,
                        volume=_safe_float(m.get("volume")),
                        expiry=m.get("endDate"),
                        raw=m,
                    ))
    except Exception as e:
        logger.warning("Polymarket fallback failed: %s", e)

    return contracts


def _safe_float(val: Any) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0
