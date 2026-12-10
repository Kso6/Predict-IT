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
    vol_ratio: float  # forecast / current. Above 1 means volatility is rising.
    days_to_expiry: int
    persistence: float  # GARCH alpha + beta. Closer to 1 means shocks last longer.
    edge_decay_factor: float  # 0.1 to 0.95. Lower means the edge is likely to shrink.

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
        asymmetric: Use EGARCH, which lets negative returns raise
            volatility more than positive returns of the same size.

    Falls back to the standard deviation of returns if the arch fit fails.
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

        # The edge decay factor rises with persistence and with days to
        # expiry.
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
    """Volatility from the standard deviation of returns. Uses VIX with fewer than 2 returns."""
    if returns.empty or len(returns) < 2:
        # Use VIX if it is available.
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

        # No returns and no VIX. Use a fixed 20% volatility.
        logger.warning("No return data and no VIX. Using a 20%% volatility estimate")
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
    """Estimate how much of the current model edge will last.

    Returns a factor between 0.1 and 0.95. Near 1, the edge is likely to
    last. Near 0, it is likely to shrink.
    """
    # Short-dated contracts lose edge fast as news gets priced in.
    # Long-dated contracts keep edge longer but carry more uncertainty.
    time_factor = min(1.0, days_to_expiry / 90)

    # High volatility persistence means prices move slowly, so edge lasts.
    vol_factor = persistence

    # Combined decay factor
    decay = 0.3 * time_factor + 0.7 * vol_factor
    return float(np.clip(decay, 0.1, 0.95))


def compute_return_series(prices: pd.Series) -> pd.Series:
    """Compute log returns from a price series."""
    if prices.empty or len(prices) < 2:
        return pd.Series(dtype=float)
    return np.log(prices / prices.shift(1)).dropna()
