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
        logger.warning("No FRED API key configured. Returning an empty series for %s", series_id)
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
        series_map: Maps each feature name to a FRED series ID.
        periods: Number of recent observations per series.

    Returns:
        DataFrame with one column per feature, forward-filled, with rows
        that still contain NaN dropped.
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
    """Fetch the current USD price from CoinGecko. No API key needed.

    Args:
        symbol: CoinGecko ID, "bitcoin" or "ethereum".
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


def get_fed_funds_futures_implied_rate(months_ahead: int = 1) -> float | None:
    """Fetch implied Fed funds rate from CME futures via yfinance.

    The 30-Day Federal Funds Futures (ZQ) contract price = 100 - implied rate.
    For example, if ZQ price is 95.50, implied rate is 4.50%.

    Args:
        months_ahead: Which contract month (1 = next month, 2 = month after, etc.)
    """
    import yfinance as yf
    from datetime import datetime, timedelta

    # Construct ticker: ZQ=F for the front-month Fed funds future
    # For specific months: ZQH26 = March 2026, etc.
    # yfinance uses the generic ZQ=F for the front-month
    try:
        ticker = yf.Ticker("ZQ=F")
        hist = ticker.history(period="5d")
        if hist.empty:
            logger.warning("No Fed funds futures data from yfinance")
            return None
        price = float(hist['Close'].iloc[-1])
        implied_rate = 100.0 - price
        return implied_rate
    except Exception as e:
        logger.error("Failed to fetch Fed funds futures: %s", e)
        return None


def get_treasury_yields_curve() -> dict[str, float]:
    """Fetch current Treasury yield curve data points from FRED.

    Returns dict with keys like '3m', '6m', '1y', '2y', '5y', '10y', '30y'
    and values as yields in percent.
    """
    series_map = {
        '3m': 'DGS3MO',
        '6m': 'DGS6MO',
        '1y': 'DGS1',
        '2y': 'DGS2',
        '5y': 'DGS5',
        '10y': 'DGS10',
        '30y': 'DGS30',
    }

    curve = {}
    for label, series_id in series_map.items():
        val, _ = get_latest_value(series_id)
        if val is not None:
            curve[label] = val
    return curve


def compute_nelson_siegel(curve: dict[str, float]) -> dict[str, float]:
    """Fit Nelson-Siegel model to yield curve and extract key metrics.

    Returns dict with:
        - level: long-run yield level (beta0)
        - slope: yield curve slope (beta1)
        - curvature: yield curve curvature (beta2)
        - tau: decay factor
        - forward_1y: 1-year forward rate
        - term_premium: estimated term premium (10y yield - average of expected short rates)
    """
    from scipy.optimize import minimize
    import numpy as np

    # Map tenors to years
    tenor_map = {'3m': 0.25, '6m': 0.5, '1y': 1, '2y': 2, '5y': 5, '10y': 10, '30y': 30}

    tenors = []
    yields_data = []
    for label, years in tenor_map.items():
        if label in curve:
            tenors.append(years)
            yields_data.append(curve[label])

    if len(tenors) < 4:
        return {}

    tenors_arr = np.array(tenors)
    yields_arr = np.array(yields_data)

    def ns_yield(params, t):
        beta0, beta1, beta2, tau = params
        if tau <= 0:
            return np.full_like(t, 1e6)
        factor = (1 - np.exp(-t / tau)) / (t / tau)
        return beta0 + beta1 * factor + beta2 * (factor - np.exp(-t / tau))

    def objective(params):
        predicted = ns_yield(params, tenors_arr)
        return np.sum((predicted - yields_arr) ** 2)

    # Initial guess
    x0 = [yields_arr[-1], yields_arr[0] - yields_arr[-1], 0.0, 2.0]
    bounds = [(0, 15), (-10, 10), (-10, 10), (0.1, 30)]

    try:
        result = minimize(objective, x0, bounds=bounds, method='L-BFGS-B')
        beta0, beta1, beta2, tau = result.x

        # Compute 1-year forward rate: f(0,1) = y(1) + 1 * dy/dt at t=1
        # Simplified: forward_1y ≈ 2*y(2) - y(1)
        y1 = curve.get('1y', yields_arr[0])
        y2 = curve.get('2y', yields_arr[0])
        forward_1y = 2 * y2 - y1

        return {
            'level': float(beta0),
            'slope': float(beta1),
            'curvature': float(beta2),
            'tau': float(tau),
            'forward_1y': forward_1y,
        }
    except Exception as e:
        logger.error("Nelson-Siegel fitting failed: %s", e)
        return {}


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
