"""FRED API data pipeline for econometric models."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from prededge.config import config

logger = logging.getLogger(__name__)

# Cache to avoid redundant API calls within a session
_cache: dict[str, tuple[pd.Series, datetime]] = {}
_CACHE_TTL = timedelta(minutes=15)


def get_fred_series(
    series_id: str,
    start: str | None = None,
    periods: int = 120,
) -> pd.Series:
    """Fetch a FRED data series, with caching.

    Args:
        series_id: FRED series ID (e.g. "FEDFUNDS").
        start: Start date string. If None, defaults to ~10 years back.
        periods: Number of recent observations to return.

    Returns:
        Pandas Series indexed by date.
    """
    now = datetime.now()

    # Check cache
    if series_id in _cache:
        cached_data, cached_at = _cache[series_id]
        if now - cached_at < _CACHE_TTL:
            return cached_data.tail(periods)

    if not config.has_fred:
        logger.warning("No FRED API key configured — returning empty series for %s", series_id)
        return pd.Series(dtype=float, name=series_id)

    try:
        from fredapi import Fred

        fred = Fred(api_key=config.fred_api_key)
        if start is None:
            start = (now - timedelta(days=365 * 10)).strftime("%Y-%m-%d")

        data = fred.get_series(series_id, observation_start=start)
        data = data.dropna()
        _cache[series_id] = (data, now)
        return data.tail(periods)

    except Exception as e:
        logger.error("Failed to fetch FRED series %s: %s", series_id, e)
        # Return cached stale data if available
        if series_id in _cache:
            logger.info("Returning stale cached data for %s", series_id)
            return _cache[series_id][0].tail(periods)
        return pd.Series(dtype=float, name=series_id)


def get_latest_value(series_id: str) -> tuple[float | None, str | None]:
    """Get the most recent value and its date for a FRED series.

    Returns:
        Tuple of (value, date_string) or (None, None) if unavailable.
    """
    data = get_fred_series(series_id, periods=5)
    if data.empty:
        return None, None
    return float(data.iloc[-1]), str(data.index[-1].date())


def get_yoy_change(series_id: str) -> float | None:
    """Compute year-over-year percent change for a monthly series."""
    data = get_fred_series(series_id, periods=24)
    if len(data) < 13:
        return None
    current = data.iloc[-1]
    year_ago = data.iloc[-13]
    if year_ago == 0:
        return None
    return ((current - year_ago) / year_ago) * 100


def get_mom_changes(series_id: str, months: int = 6) -> list[float]:
    """Compute month-over-month percent changes for recent months."""
    data = get_fred_series(series_id, periods=months + 2)
    if len(data) < 2:
        return []
    pct = data.pct_change().dropna() * 100
    return pct.tail(months).tolist()


def get_moving_average(series_id: str, window: int = 4) -> float | None:
    """Compute a moving average of the last `window` observations."""
    data = get_fred_series(series_id, periods=window + 1)
    if len(data) < window:
        return None
    return float(data.tail(window).mean())


def build_feature_dataframe(series_map: dict[str, str], periods: int = 120) -> pd.DataFrame:
    """Build a DataFrame of multiple FRED series aligned by date.

    Args:
        series_map: Mapping of feature name → FRED series ID.
        periods: Number of recent observations per series.

    Returns:
        DataFrame with feature columns, forward-filled and dropna'd.
    """
    frames = {}
    for name, sid in series_map.items():
        s = get_fred_series(sid, periods=periods)
        if not s.empty:
            frames[name] = s

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames)
    df = df.sort_index()
    df = df.ffill().dropna()
    return df


def get_mom_change(series_id: str) -> float | None:
    """Compute the most recent month-over-month percent change."""
    data = get_fred_series(series_id, periods=5)
    if len(data) < 2:
        return None
    current = data.iloc[-1]
    prior = data.iloc[-2]
    if prior == 0:
        return None
    return ((current - prior) / prior) * 100


def get_prior_value(series_id: str, lag: int = 1) -> float | None:
    """Get a lagged value from a FRED series.

    Args:
        series_id: FRED series ID.
        lag: How many observations back (1 = previous observation).
    """
    data = get_fred_series(series_id, periods=lag + 2)
    if len(data) < lag + 1:
        return None
    return float(data.iloc[-(lag + 1)])


async def fetch_crypto_price(symbol: str = "bitcoin") -> float | None:
    """Fetch live crypto price from CoinGecko (free, no API key needed).

    Args:
        symbol: CoinGecko ID — "bitcoin" or "ethereum".
    """
    import httpx

    url = "https://api.coingecko.com/api/v3/simple/price"
    params = {"ids": symbol, "vs_currencies": "usd"}

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            return float(data[symbol]["usd"])
    except Exception as e:
        logger.error("CoinGecko fetch failed for %s: %s", symbol, e)
        return None


async def fetch_crypto_history(symbol: str = "bitcoin", days: int = 365) -> pd.Series:
    """Fetch historical daily crypto prices from CoinGecko.

    Returns a pandas Series of daily close prices.
    """
    import httpx

    url = f"https://api.coingecko.com/api/v3/coins/{symbol}/market_chart"
    params = {"vs_currency": "usd", "days": str(days), "interval": "daily"}

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            prices = data.get("prices", [])
            if not prices:
                return pd.Series(dtype=float)
            dates = [pd.Timestamp(p[0], unit="ms") for p in prices]
            values = [p[1] for p in prices]
            return pd.Series(values, index=dates, name=symbol)
    except Exception as e:
        logger.error("CoinGecko history fetch failed for %s: %s", symbol, e)
        return pd.Series(dtype=float)


def get_data_staleness(series_id: str) -> dict[str, Any]:
    """Check how stale a FRED series is."""
    data = get_fred_series(series_id, periods=3)
    if data.empty:
        return {"available": False, "series_id": series_id}

    last_date = data.index[-1]
    days_old = (datetime.now() - last_date.to_pydatetime().replace(tzinfo=None)).days

    return {
        "available": True,
        "series_id": series_id,
        "last_date": str(last_date.date()),
        "last_value": float(data.iloc[-1]),
        "days_old": days_old,
        "stale": days_old > 30,
    }
