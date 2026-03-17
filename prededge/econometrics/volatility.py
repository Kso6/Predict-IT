"""GARCH volatility modeling for time-decay adjustments."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class VolatilityEstimate:
    """GARCH-based volatility estimate."""

    current_vol: float  # Annualized volatility
    forecast_vol: float  # Forecasted volatility over horizon
    vol_ratio: float  # forecast/historical — >1 means vol expanding
    days_to_expiry: int
    persistence: float  # GARCH alpha + beta — how persistent is vol
    edge_decay_factor: float  # Multiplier for edge: closer to 0 = edge compressing

    @property
    def vol_regime(self) -> str:
        if self.current_vol > 0.25:
            return "HIGH"
        if self.current_vol > 0.15:
            return "MODERATE"
        return "LOW"


def estimate_garch_volatility(
    returns: pd.Series,
    days_to_expiry: int = 30,
    asymmetric: bool = False,
) -> VolatilityEstimate:
    """Estimate current and forecasted volatility using GARCH(1,1) or EGARCH.

    Args:
        returns: Series of log returns.
        days_to_expiry: Forecast horizon in days.
        asymmetric: When True, use EGARCH (captures leverage effect where
            negative returns increase vol more than positive returns).

    Falls back to simple historical volatility if arch package fails.
    """
    if returns.empty or len(returns) < 20:
        return _fallback_vol(returns, days_to_expiry)

    # Scale returns to percentage for arch package
    scaled_returns = returns * 100

    vol_model = "EGARCH" if asymmetric else "Garch"

    try:
        from arch import arch_model

        model = arch_model(
            scaled_returns.dropna(),
            vol=vol_model,
            p=1,
            q=1,
            mean="Constant",
            rescale=False,
        )
        result = model.fit(disp="off", show_warning=False)

        # Current conditional volatility (annualized)
        cond_vol = result.conditional_volatility
        current_vol_daily = cond_vol.iloc[-1] / 100  # back to decimal
        current_vol_annual = current_vol_daily * np.sqrt(252)

        # Forecast volatility over the expiry horizon
        forecast = result.forecast(horizon=min(days_to_expiry, 252))
        forecast_var = forecast.variance.iloc[-1].values
        avg_forecast_var = np.mean(forecast_var) / 10000  # back to decimal
        forecast_vol_annual = np.sqrt(avg_forecast_var * 252)

        # Persistence
        params = result.params
        alpha = params.get("alpha[1]", 0.1)
        beta = params.get("beta[1]", 0.85)
        persistence = alpha + beta

        # Edge decay factor: how much of current edge is likely to persist
        # High persistence + short time = edge persists
        # Low persistence + long time = edge compresses
        decay = _compute_edge_decay(persistence, days_to_expiry)

        return VolatilityEstimate(
            current_vol=float(current_vol_annual),
            forecast_vol=float(forecast_vol_annual),
            vol_ratio=float(forecast_vol_annual / current_vol_annual) if current_vol_annual > 0 else 1.0,
            days_to_expiry=days_to_expiry,
            persistence=float(persistence),
            edge_decay_factor=decay,
        )

    except Exception as e:
        logger.warning("GARCH estimation failed, using fallback: %s", e)
        return _fallback_vol(returns, days_to_expiry)


def _fallback_vol(returns: pd.Series, days_to_expiry: int) -> VolatilityEstimate:
    """Simple historical volatility fallback. Uses VIX if returns are sparse."""
    if returns.empty or len(returns) < 2:
        # Try to use VIX as real-data fallback instead of hardcoded 0.18
        try:
            from prededge.econometrics.data import get_latest_value
            vix, _ = get_latest_value("VIXCLS")
            if vix is not None:
                annual_vol = vix / 100
                return VolatilityEstimate(
                    current_vol=annual_vol,
                    forecast_vol=annual_vol,
                    vol_ratio=1.0,
                    days_to_expiry=days_to_expiry,
                    persistence=0.9,
                    edge_decay_factor=_compute_edge_decay(0.9, days_to_expiry),
                )
        except Exception:
            pass

        # Absolute last resort — VIX unavailable and no returns
        logger.warning("No return data and VIX unavailable — using 20%% vol estimate")
        return VolatilityEstimate(
            current_vol=0.20,
            forecast_vol=0.20,
            vol_ratio=1.0,
            days_to_expiry=days_to_expiry,
            persistence=0.9,
            edge_decay_factor=0.5,
        )

    daily_vol = float(returns.std())
    annual_vol = daily_vol * np.sqrt(252)

    return VolatilityEstimate(
        current_vol=annual_vol,
        forecast_vol=annual_vol,
        vol_ratio=1.0,
        days_to_expiry=days_to_expiry,
        persistence=0.9,
        edge_decay_factor=_compute_edge_decay(0.9, days_to_expiry),
    )


def _compute_edge_decay(persistence: float, days_to_expiry: int) -> float:
    """Compute how much current model edge is likely to persist.

    Returns a factor between 0 and 1:
    - Close to 1: edge is likely to persist (act on it)
    - Close to 0: edge will likely compress (be cautious)
    """
    # Short-dated contracts: edge compresses fast as info gets priced in
    # Long-dated contracts: edge can persist but uncertainty is higher
    time_factor = min(1.0, days_to_expiry / 90)

    # High persistence vol → prices move slowly → edge persists
    vol_factor = persistence

    # Combined decay factor
    decay = 0.3 * time_factor + 0.7 * vol_factor
    return float(np.clip(decay, 0.1, 0.95))


def compute_return_series(prices: pd.Series) -> pd.Series:
    """Compute log returns from a price series."""
    if prices.empty or len(prices) < 2:
        return pd.Series(dtype=float)
    return np.log(prices / prices.shift(1)).dropna()
