"""Probit/logit probability models for binary event estimation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class ModelResult:
    """Result from an econometric probability model."""

    probability: float  # Fair value probability [0, 1]
    confidence_interval: float  # half-width. 0.07 means plus or minus 7 points.
    model_type: str  # "probit", "logit", "ols_cdf", "gbm", "bayesian"
    features_used: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, float] = field(default_factory=dict)

    @property
    def probability_pct(self) -> float:
        return self.probability * 100

    @property
    def ci_low(self) -> float:
        return max(0, self.probability - self.confidence_interval)

    @property
    def ci_high(self) -> float:
        return min(1, self.probability + self.confidence_interval)


def logistic_model(
    features: dict[str, float],
    coefficients: dict[str, float],
    intercept: float = 0.0,
) -> ModelResult:
    """Run a logistic regression model with pre-specified coefficients.

    P(Y=1) = 1 / (1 + exp(-(intercept + sum(coef_i * x_i))))
    """
    linear_pred = intercept
    features_used = {}

    for name, coef in coefficients.items():
        if name in features and features[name] is not None:
            val = features[name]
            linear_pred += coef * val
            features_used[name] = val

    probability = 1.0 / (1.0 + np.exp(-linear_pred))
    probability = float(np.clip(probability, 0.01, 0.99))

    # The interval widens when fewer than 5 features are available.
    n_features = len(features_used)
    se = 0.05 + 0.02 * max(0, 5 - n_features)  # wider CI with fewer features
    ci = min(0.15, se * 1.96)

    return ModelResult(
        probability=probability,
        confidence_interval=ci,
        model_type="logit",
        features_used=features_used,
        diagnostics={"linear_predictor": linear_pred, "n_features": n_features},
    )


def probit_model(
    features: dict[str, float],
    coefficients: dict[str, float],
    intercept: float = 0.0,
) -> ModelResult:
    """Run a probit model with pre-specified coefficients.

    P(Y=1) = Phi(intercept + sum(coef_i * x_i))
    """
    linear_pred = intercept
    features_used = {}

    for name, coef in coefficients.items():
        if name in features and features[name] is not None:
            val = features[name]
            linear_pred += coef * val
            features_used[name] = val

    probability = float(stats.norm.cdf(linear_pred))
    probability = float(np.clip(probability, 0.01, 0.99))

    n_features = len(features_used)
    se = 0.05 + 0.02 * max(0, 5 - n_features)
    ci = min(0.15, se * 1.96)

    return ModelResult(
        probability=probability,
        confidence_interval=ci,
        model_type="probit",
        features_used=features_used,
        diagnostics={"linear_predictor": linear_pred, "n_features": n_features},
    )


def ols_to_probability(
    features: dict[str, float],
    coefficients: dict[str, float],
    intercept: float = 0.0,
    threshold: float = 0.0,
    residual_std: float = 1.0,
) -> ModelResult:
    """OLS regression converted to probability via normal CDF.

    Estimates E[Y], then computes P(Y > threshold) using the normal CDF
    with the estimated residual standard error.
    """
    point_estimate = intercept
    features_used = {}

    for name, coef in coefficients.items():
        if name in features and features[name] is not None:
            val = features[name]
            point_estimate += coef * val
            features_used[name] = val

    # P(Y > threshold) = P(Z > (threshold - estimate) / std)
    z = (threshold - point_estimate) / residual_std
    probability = float(1.0 - stats.norm.cdf(z))
    probability = float(np.clip(probability, 0.01, 0.99))

    n_features = len(features_used)
    se = residual_std / max(1, np.sqrt(n_features))
    ci = min(0.20, float(stats.norm.cdf(se) - 0.5) * 2)

    return ModelResult(
        probability=probability,
        confidence_interval=max(0.05, ci),
        model_type="ols_cdf",
        features_used=features_used,
        diagnostics={
            "point_estimate": point_estimate,
            "threshold": threshold,
            "z_score": z,
            "residual_std": residual_std,
        },
    )


def gbm_probability(
    current_level: float,
    strike: float,
    days_to_expiry: int,
    annual_return: float = 0.08,
    annual_vol: float = 0.18,
) -> ModelResult:
    """Probability of finishing above the strike under geometric Brownian motion.

    Uses N(d2) from Black-Scholes:

    P(S_T > K) = N(d2)
    d2 = (ln(S/K) + (mu - sigma^2/2) * T) / (sigma * sqrt(T))
    """
    if days_to_expiry <= 0:
        prob = 1.0 if current_level > strike else 0.0
        return ModelResult(
            probability=prob,
            confidence_interval=0.0,
            model_type="gbm",
            features_used={"current_level": current_level, "strike": strike},
        )

    T = days_to_expiry / 365.0
    S = current_level
    K = strike
    mu = annual_return
    sigma = annual_vol

    if S <= 0 or K <= 0:
        return ModelResult(
            probability=0.5,
            confidence_interval=0.25,
            model_type="gbm",
            features_used={"current_level": S, "strike": K},
        )

    d2 = (np.log(S / K) + (mu - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    probability = float(stats.norm.cdf(d2))
    probability = float(np.clip(probability, 0.01, 0.99))

    # The interval widens with time to expiry.
    ci = min(0.25, sigma * np.sqrt(T) * 0.3)

    return ModelResult(
        probability=probability,
        confidence_interval=ci,
        model_type="gbm",
        features_used={
            "current_level": S,
            "strike": K,
            "days_to_expiry": days_to_expiry,
            "annual_return": mu,
            "annual_vol": sigma,
        },
        diagnostics={"d2": float(d2), "T": T},
    )


def bayesian_update(
    prior: float,
    sentiment_score: float,
    sentiment_weight: float = 0.3,
) -> ModelResult:
    """Bayesian update that uses sentiment as a likelihood ratio.

    Converts sentiment score [-1, 1] to a likelihood ratio and updates
    the prior probability.
    """
    # Convert sentiment to a likelihood ratio. With the default weight of
    # 0.3, sentiment +1 gives 1.93, 0 gives 1 and -1 gives 0.52.
    lr = np.exp(sentiment_score * sentiment_weight * np.log(9))

    prior_odds = prior / (1.0 - prior) if prior < 1.0 else 99.0
    posterior_odds = prior_odds * lr
    posterior = posterior_odds / (1.0 + posterior_odds)
    posterior = float(np.clip(posterior, 0.01, 0.99))

    return ModelResult(
        probability=posterior,
        confidence_interval=0.15,  # Bayesian fallback has wide CI
        model_type="bayesian",
        features_used={
            "prior": prior,
            "sentiment_score": sentiment_score,
            "likelihood_ratio": float(lr),
        },
    )
