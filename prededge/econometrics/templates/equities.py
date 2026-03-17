"""Equities model — S&P/index above X by date Y?

Uses Geometric Brownian Motion (Black-Scholes N(d2) style) to compute
probability of exceeding a strike level by expiry.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime

import numpy as np
import pandas as pd

from prededge.econometrics.data import get_fred_series, get_latest_value
from prededge.econometrics.models import ModelResult, gbm_probability
from prededge.econometrics.volatility import compute_return_series, estimate_garch_volatility

logger = logging.getLogger(__name__)


def estimate_equities_probability(
    strike: float | None = None,
    expiry_date: str | None = None,
    query: str = "",
) -> ModelResult:
    """Estimate probability of an equity index exceeding a strike level.

    Args:
        strike: Target level (e.g. 5000 for S&P 5000).
        expiry_date: Expiry date string (YYYY-MM-DD).
        query: Original query for context extraction.
    """
    # Extract parameters from query
    if strike is None:
        strike = _extract_strike(query)
    if expiry_date is None:
        expiry_date = _extract_date(query)

    # Determine which index
    is_crypto = any(w in query.lower() for w in ["btc", "bitcoin", "eth", "ethereum", "crypto"])

    # Fetch current level
    if is_crypto:
        # Crypto not on FRED — use fallback
        current_level = strike * 0.9 if strike else 100000  # rough placeholder
        annual_return = 0.30
        annual_vol = 0.60
        days_to_expiry = _days_until(expiry_date) if expiry_date else 90
    else:
        sp500_data = get_fred_series("SP500", periods=252)
        if sp500_data.empty:
            current_level = strike * 0.95 if strike else 5000
            annual_return = 0.08
            annual_vol = 0.18
        else:
            current_level = float(sp500_data.iloc[-1])
            returns = compute_return_series(sp500_data)

            # Estimate return and volatility from recent data
            if len(returns) >= 20:
                annual_return = float(returns.mean() * 252)
                annual_vol = float(returns.std() * np.sqrt(252))
            else:
                annual_return = 0.08
                annual_vol = 0.18

        days_to_expiry = _days_until(expiry_date) if expiry_date else 90

    if strike is None:
        strike = current_level * 1.05  # default: 5% above current

    # Get VIX for vol adjustment
    vix, _ = get_latest_value("VIXCLS")
    if vix is not None and not is_crypto:
        # VIX is annualized vol in percentage — blend with historical
        implied_vol = vix / 100
        annual_vol = 0.5 * annual_vol + 0.5 * implied_vol

    # Earnings yield vs 10Y for sentiment adjustment
    gs10, _ = get_latest_value("GS10")
    earnings_yield_premium = 0.0
    if gs10 is not None and not is_crypto:
        # S&P earnings yield ~4-5%, if premium over 10Y is negative, bearish
        estimated_earnings_yield = 4.5  # rough estimate
        earnings_yield_premium = estimated_earnings_yield - gs10

    # Adjust expected return based on valuation
    if earnings_yield_premium < -1:
        annual_return -= 0.02  # expensive market
    elif earnings_yield_premium > 1:
        annual_return += 0.02  # cheap market

    # 200-day MA distance
    if not is_crypto and not sp500_data.empty and len(sp500_data) >= 200:
        ma200 = float(sp500_data.tail(200).mean())
        ma_distance = (current_level - ma200) / ma200
        if ma_distance < -0.05:
            annual_return += 0.03  # mean reversion upward
        elif ma_distance > 0.10:
            annual_return -= 0.02  # extended, may revert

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
    if vix is not None:
        display["vix"] = vix
    if gs10 is not None:
        display["treasury_10y"] = gs10
    result.features_used = display

    return result


def _extract_strike(query: str) -> float | None:
    """Extract a strike/target level from the query."""
    # Match numbers that look like price levels (>100 for indices, >1000 for crypto)
    patterns = [
        r"(\d{3,6}(?:\.\d+)?)\s*(?:by|before|end|level)",
        r"(?:above|over|reach|hit|exceed)\s+\$?(\d{3,6}(?:\.\d+)?)",
        r"\$?(\d{3,6})(?:k|K)",  # e.g. "150K" for BTC
    ]
    for pat in patterns:
        m = re.search(pat, query, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            if "k" in query.lower() or "K" in query:
                # Check if this specific match had k/K
                if re.search(r"\d+[kK]", query):
                    val *= 1000
            return val

    # Fallback: look for any large number
    numbers = re.findall(r"(\d{3,6}(?:\.\d+)?)", query)
    for n in numbers:
        val = float(n)
        if val > 100:
            return val
    return None


def _extract_date(query: str) -> str | None:
    """Extract an expiry date from the query."""
    # Match explicit dates
    m = re.search(r"(\d{4}-\d{2}-\d{2})", query)
    if m:
        return m.group(1)

    # Match month/year patterns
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
            # Use last day of the month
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
