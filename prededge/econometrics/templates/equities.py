"""Equities model — S&P/index above X by date Y?

Uses Geometric Brownian Motion (Black-Scholes N(d2) style) to compute
probability of exceeding a strike level by expiry.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime

import numpy as np
import pandas as pd

from prededge.econometrics.data import (
    fetch_crypto_history,
    fetch_crypto_price,
    get_fred_series,
    get_latest_value,
    get_yoy_change,
)
from prededge.econometrics.models import ModelResult, gbm_probability
from prededge.econometrics.volatility import compute_return_series, estimate_garch_volatility

logger = logging.getLogger(__name__)


async def estimate_equities_probability(
    strike: float | None = None,
    expiry_date: str | None = None,
    query: str = "",
) -> ModelResult:
    """Estimate probability of an equity index exceeding a strike level."""
    # Extract parameters from query
    if strike is None:
        strike = _extract_strike(query)
    if expiry_date is None:
        expiry_date = _extract_date(query)

    # Determine which index
    is_crypto = any(w in query.lower() for w in ["btc", "bitcoin", "eth", "ethereum", "crypto"])
    crypto_id = "ethereum" if any(w in query.lower() for w in ["eth", "ethereum"]) else "bitcoin"

    days_to_expiry = _days_until(expiry_date) if expiry_date else 90

    if is_crypto:
        # Fetch real crypto data from CoinGecko
        current_level = await fetch_crypto_price(crypto_id)

        if current_level is None:
            logger.warning("Could not fetch %s price — cannot estimate", crypto_id)
            return ModelResult(
                probability=0.5,
                confidence_interval=0.25,
                model_type="error",
                features_used={"error": "Could not fetch live crypto price"},
                diagnostics={"error": "CoinGecko API unavailable"},
            )

        # Fetch historical data for return/vol estimation
        history = await fetch_crypto_history(crypto_id, days=365)

        if not history.empty and len(history) >= 30:
            returns = compute_return_series(history)
            annual_return = float(returns.mean() * 365)
            annual_vol = float(returns.std() * np.sqrt(365))
        else:
            # Last resort: use VIX-scaled estimate (crypto ~3x equity vol)
            vix, _ = get_latest_value("VIXCLS")
            if vix is not None:
                annual_vol = (vix / 100) * 3.0
            else:
                annual_vol = 0.60
            annual_return = 0.0  # neutral assumption when no data

        # Ethereum has higher vol than Bitcoin
        if crypto_id == "ethereum":
            annual_vol *= 1.35

    else:
        # S&P 500 / equity indices from FRED
        sp500_data = get_fred_series("SP500", periods=252)
        if sp500_data.empty:
            logger.warning("Could not fetch S&P 500 data from FRED")
            return ModelResult(
                probability=0.5,
                confidence_interval=0.25,
                model_type="error",
                features_used={"error": "Could not fetch S&P 500 data from FRED"},
                diagnostics={"error": "FRED API unavailable or no data"},
            )

        current_level = float(sp500_data.iloc[-1])
        returns = compute_return_series(sp500_data)

        if len(returns) >= 20:
            annual_return = float(returns.mean() * 252)
            # Use EGARCH for equities (captures leverage effect)
            garch_est = estimate_garch_volatility(returns, days_to_expiry=days_to_expiry, asymmetric=True)
            annual_vol = garch_est.current_vol
        else:
            # Use VIX as volatility if historical returns are sparse
            vix, _ = get_latest_value("VIXCLS")
            annual_vol = (vix / 100) if vix is not None else 0.18
            annual_return = 0.0

    if strike is None:
        strike = current_level * 1.05  # default: 5% above current

    # Get VIX for vol adjustment (equity only — crypto uses its own vol)
    vix, _ = get_latest_value("VIXCLS")
    if vix is not None and not is_crypto:
        implied_vol = vix / 100
        annual_vol = 0.5 * annual_vol + 0.5 * implied_vol

    # S&P 500 YoY return as momentum signal
    gs10, _ = get_latest_value("GS10")
    if not is_crypto:
        sp500_yoy_return = get_yoy_change("SP500")
        if sp500_yoy_return is not None:
            # Positive momentum → slightly higher drift
            if sp500_yoy_return > 0:
                annual_return += 0.01
            elif sp500_yoy_return < -5:
                annual_return -= 0.01

    # Credit spreads — high yield spread affects equity returns
    if not is_crypto:
        hy_spread, _ = get_latest_value("BAMLH0A0HYM2")
        if hy_spread is not None:
            if hy_spread > 5:
                annual_return -= 0.03  # wide spreads = risk-off, reduce drift
            elif hy_spread < 3:
                annual_return += 0.01  # tight spreads = risk-on, increase drift

    # 200-day MA distance (real data, not hardcoded)
    if not is_crypto:
        if not sp500_data.empty and len(sp500_data) >= 200:
            ma200 = float(sp500_data.tail(200).mean())
            ma_distance = (current_level - ma200) / ma200
            # Scale adjustment by actual distance — no arbitrary thresholds
            # Mean reversion strength proportional to deviation
            annual_return -= ma_distance * 0.15  # slight mean reversion pressure

    result = gbm_probability(
        current_level=current_level,
        strike=strike,
        days_to_expiry=days_to_expiry,
        annual_return=annual_return,
        annual_vol=annual_vol,
    )

    # Enrich features for display
    display = dict(result.features_used)
    display["current_level"] = current_level
    display["annual_vol"] = annual_vol
    display["annual_return"] = annual_return
    if vix is not None:
        display["vix"] = vix
    if gs10 is not None:
        display["treasury_10y"] = gs10
    result.features_used = display

    return result


def _extract_strike(query: str) -> float | None:
    """Extract a strike/target level from the query."""
    patterns = [
        r"(\d{3,6}(?:\.\d+)?)\s*(?:by|before|end|level)",
        r"(?:above|over|reach|hit|exceed)\s+\$?(\d{3,6}(?:\.\d+)?)",
        r"\$?(\d{3,6})(?:k|K)",
    ]
    for pat in patterns:
        m = re.search(pat, query, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            if "k" in query.lower() or "K" in query:
                if re.search(r"\d+[kK]", query):
                    val *= 1000
            return val

    numbers = re.findall(r"(\d{3,6}(?:\.\d+)?)", query)
    for n in numbers:
        val = float(n)
        if val > 100:
            return val
    return None


def _extract_date(query: str) -> str | None:
    """Extract an expiry date from the query."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})", query)
    if m:
        return m.group(1)

    months = {
        "jan": 1, "january": 1, "feb": 2, "february": 2,
        "mar": 3, "march": 3, "apr": 4, "april": 4,
        "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
        "aug": 8, "august": 8, "sep": 9, "september": 9,
        "oct": 10, "october": 10, "nov": 11, "november": 11,
        "dec": 12, "december": 12,
    }
    for name, num in months.items():
        pattern = rf"{name}\s*(\d{{4}}|\d{{2}})"
        m = re.search(pattern, query, re.IGNORECASE)
        if m:
            year = int(m.group(1))
            if year < 100:
                year += 2000
            if num == 12:
                return f"{year}-12-31"
            next_month = datetime(year, num + 1, 1)
            last_day = next_month - pd.Timedelta(days=1)
            return last_day.strftime("%Y-%m-%d")

    return None


def _days_until(date_str: str) -> int:
    """Compute days from today until a date string."""
    try:
        target = datetime.strptime(date_str, "%Y-%m-%d")
        delta = (target - datetime.now()).days
        return max(1, delta)
    except (ValueError, TypeError):
        return 90
