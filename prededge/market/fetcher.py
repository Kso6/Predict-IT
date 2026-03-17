"""Unified price fetch via pmxt for Kalshi and Polymarket."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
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
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def yes_cents(self) -> int:
        return round(self.yes_price * 100)

    @property
    def no_cents(self) -> int:
        return round(self.no_price * 100)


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
    """Search via the pmxt unified API."""
    import pmxt  # noqa: F811

    contracts: list[MarketContract] = []

    # Search Kalshi
    try:
        kalshi_markets = pmxt.search_kalshi(query)
        if kalshi_markets:
            for m in kalshi_markets[:10]:
                yes_price = _extract_price(m, "yes")
                no_price = _extract_price(m, "no")
                contracts.append(MarketContract(
                    platform="kalshi",
                    title=_extract_title(m),
                    ticker=_extract_ticker(m),
                    yes_price=yes_price,
                    no_price=no_price if no_price > 0 else 1.0 - yes_price,
                    volume=_extract_volume(m),
                    expiry=_extract_expiry(m),
                    raw=m if isinstance(m, dict) else {},
                ))
    except Exception as e:
        logger.warning("pmxt Kalshi search error: %s", e)

    # Search Polymarket
    try:
        poly_markets = pmxt.search_polymarket(query)
        if poly_markets:
            for m in poly_markets[:10]:
                yes_price = _extract_price(m, "yes")
                no_price = _extract_price(m, "no")
                contracts.append(MarketContract(
                    platform="polymarket",
                    title=_extract_title(m),
                    ticker=_extract_ticker(m),
                    yes_price=yes_price,
                    no_price=no_price if no_price > 0 else 1.0 - yes_price,
                    volume=_extract_volume(m),
                    expiry=_extract_expiry(m),
                    raw=m if isinstance(m, dict) else {},
                ))
    except Exception as e:
        logger.warning("pmxt Polymarket search error: %s", e)

    return contracts


async def _search_fallback(query: str) -> list[MarketContract]:
    """Fallback search using direct API calls if pmxt is unavailable."""
    import httpx

    contracts: list[MarketContract] = []

    # Polymarket CLOB API (public, no key needed)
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
                        yes_p = float(prices[0]) if prices else 0.5
                        no_p = float(prices[1]) if len(prices) > 1 else 1.0 - yes_p
                    else:
                        yes_p = 0.5
                        no_p = 0.5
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


def _extract_price(market: Any, side: str) -> float:
    """Extract yes/no price from a pmxt market object."""
    if isinstance(market, dict):
        if side == "yes":
            for key in ("yes_price", "yesPrice", "yes_bid", "price", "lastTradeYes"):
                if key in market:
                    return _safe_float(market[key])
            # Check nested
            if "prices" in market and isinstance(market["prices"], dict):
                return _safe_float(market["prices"].get("yes", 0.5))
        else:
            for key in ("no_price", "noPrice", "no_bid", "lastTradeNo"):
                if key in market:
                    return _safe_float(market[key])
            if "prices" in market and isinstance(market["prices"], dict):
                return _safe_float(market["prices"].get("no", 0.5))
    # Try attribute access for objects
    try:
        if side == "yes":
            for attr in ("yes_price", "price", "last_price"):
                val = getattr(market, attr, None)
                if val is not None:
                    return _safe_float(val)
        else:
            for attr in ("no_price",):
                val = getattr(market, attr, None)
                if val is not None:
                    return _safe_float(val)
    except Exception:
        pass
    return 0.5


def _extract_title(market: Any) -> str:
    if isinstance(market, dict):
        return market.get("title", market.get("question", market.get("name", "Unknown")))
    for attr in ("title", "question", "name"):
        val = getattr(market, attr, None)
        if val:
            return str(val)
    return str(market)


def _extract_ticker(market: Any) -> str:
    if isinstance(market, dict):
        return market.get("ticker", market.get("id", market.get("slug", "")))
    for attr in ("ticker", "id", "slug"):
        val = getattr(market, attr, None)
        if val:
            return str(val)
    return ""


def _extract_volume(market: Any) -> float | None:
    if isinstance(market, dict):
        for key in ("volume", "totalVolume", "volume24h"):
            if key in market:
                return _safe_float(market[key])
    for attr in ("volume", "total_volume"):
        val = getattr(market, attr, None)
        if val is not None:
            return _safe_float(val)
    return None


def _extract_expiry(market: Any) -> str | None:
    if isinstance(market, dict):
        for key in ("expiry", "endDate", "end_date", "close_time", "expirationTime"):
            if key in market:
                return str(market[key])
    for attr in ("expiry", "end_date", "close_time"):
        val = getattr(market, attr, None)
        if val is not None:
            return str(val)
    return None


def _safe_float(val: Any) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0
