"""Macro regime classifier using 15 universal FRED indicators.

Fetches a broad set of real-time macro indicators and classifies the
current economic state into one of four regimes: expansion, contraction,
crisis, or stable. Designed to feed context into the LLM forecaster and
the terminal dashboard.

Indicators:
    NFCI (financial conditions), STLFSI4 (financial stress), T10Y3M (yield curve),
    VIXCLS (VIX), BAMLH0A0HYM2 (credit spreads), UMCSENT (consumer sentiment),
    RECPROUSM156N (recession probability), ICSA (jobless claims),
    SAHMREALTIME (Sahm rule), INDPRO (industrial production), DCOILWTICO (oil),
    DTWEXBGS (dollar index), USEPUINDXD (policy uncertainty), T10Y2Y (10Y-2Y spread),
    UNRATE (unemployment)
"""

from __future__ import annotations

import logging
from typing import Any

from prededge.econometrics.data import get_latest_value, get_yoy_change

logger = logging.getLogger(__name__)

# FRED series IDs for the 15 universal indicators
_SERIES: dict[str, str] = {
    "nfci": "NFCI",
    "financial_stress": "STLFSI4",
    "yield_curve_10y3m": "T10Y3M",
    "vix": "VIXCLS",
    "credit_spreads": "BAMLH0A0HYM2",
    "consumer_sentiment": "UMCSENT",
    "recession_probability": "RECPROUSM156N",
    "initial_claims": "ICSA",
    "sahm_rule": "SAHMREALTIME",
    "industrial_production": "INDPRO",
    "oil_wti": "DCOILWTICO",
    "dollar_index": "DTWEXBGS",
    "policy_uncertainty": "USEPUINDXD",
    "yield_curve_10y2y": "T10Y2Y",
    "unemployment": "UNRATE",
}


def get_macro_regime() -> dict[str, Any]:
    """Classify the current macro regime from FRED data.

    Returns a dict with:
        regime: "expansion" | "contraction" | "crisis" | "stable"
        recession_probability: float (from RECPROUSM156N)
        financial_stress: float (STLFSI4 value)
        consumer_confidence: float (UMCSENT value)
        yield_curve_signal: "normal" | "flat" | "inverted"
        credit_conditions: "tight" | "normal" | "loose"
        labor_market: "strong" | "weakening" | "weak"
        summary: str (one-paragraph summary suitable for LLM context)
        indicators: dict[str, float] (all raw values for display)
    """
    # ------------------------------------------------------------------
    # 1. Fetch all indicators
    # ------------------------------------------------------------------
    indicators: dict[str, float] = {}
    dates: dict[str, str] = {}

    for name, series_id in _SERIES.items():
        val, dt = get_latest_value(series_id)
        if val is not None:
            indicators[name] = val
            if dt is not None:
                dates[name] = dt

    # Also fetch INDPRO YoY for expansion check
    indpro_yoy = get_yoy_change("INDPRO")

    # ------------------------------------------------------------------
    # 2. Extract key values (with safe defaults)
    # ------------------------------------------------------------------
    nfci = indicators.get("nfci")
    stress = indicators.get("financial_stress")
    vix = indicators.get("vix")
    recession_prob = indicators.get("recession_probability")
    sahm = indicators.get("sahm_rule")
    t10y3m = indicators.get("yield_curve_10y3m")
    t10y2y = indicators.get("yield_curve_10y2y")
    umcsent = indicators.get("consumer_sentiment")
    credit = indicators.get("credit_spreads")
    claims = indicators.get("initial_claims")
    unemployment = indicators.get("unemployment")

    # ------------------------------------------------------------------
    # 3. Classify sub-signals
    # ------------------------------------------------------------------
    yield_curve_signal = _classify_yield_curve(t10y3m, t10y2y)
    credit_conditions = _classify_credit(credit, nfci)
    labor_market = _classify_labor(claims, unemployment, sahm)

    # ------------------------------------------------------------------
    # 4. Classify regime
    # ------------------------------------------------------------------
    regime = _classify_regime(
        nfci=nfci,
        stress=stress,
        vix=vix,
        recession_prob=recession_prob,
        sahm=sahm,
        t10y3m=t10y3m,
        umcsent=umcsent,
        indpro_yoy=indpro_yoy,
    )

    # ------------------------------------------------------------------
    # 5. Build summary paragraph
    # ------------------------------------------------------------------
    summary = _build_summary(
        regime=regime,
        indicators=indicators,
        yield_curve_signal=yield_curve_signal,
        credit_conditions=credit_conditions,
        labor_market=labor_market,
        indpro_yoy=indpro_yoy,
    )

    return {
        "regime": regime,
        "recession_probability": recession_prob if recession_prob is not None else 0.0,
        "financial_stress": stress if stress is not None else 0.0,
        "consumer_confidence": umcsent if umcsent is not None else 0.0,
        "yield_curve_signal": yield_curve_signal,
        "credit_conditions": credit_conditions,
        "labor_market": labor_market,
        "summary": summary,
        "indicators": indicators,
    }


# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------

def _classify_regime(
    *,
    nfci: float | None,
    stress: float | None,
    vix: float | None,
    recession_prob: float | None,
    sahm: float | None,
    t10y3m: float | None,
    umcsent: float | None,
    indpro_yoy: float | None,
) -> str:
    """Determine the overall macro regime.

    Priority order (first match wins):
        crisis:      STLFSI4 > 1.5 OR NFCI > 0.5 OR VIX > 35
        contraction: RECPROUSM156N > 30 OR SAHMREALTIME > 0.5 OR T10Y3M < 0
        expansion:   UMCSENT > 80 AND RECPROUSM156N < 10 AND INDPRO YoY > 2%
        stable:      everything else
    """
    # Crisis checks
    if stress is not None and stress > 1.5:
        return "crisis"
    if nfci is not None and nfci > 0.5:
        return "crisis"
    if vix is not None and vix > 35:
        return "crisis"

    # Contraction checks
    if recession_prob is not None and recession_prob > 30:
        return "contraction"
    if sahm is not None and sahm > 0.5:
        return "contraction"
    if t10y3m is not None and t10y3m < 0:
        return "contraction"

    # Expansion checks (all three conditions must hold)
    umcsent_ok = umcsent is not None and umcsent > 80
    recession_ok = recession_prob is not None and recession_prob < 10
    indpro_ok = indpro_yoy is not None and indpro_yoy > 2.0
    if umcsent_ok and recession_ok and indpro_ok:
        return "expansion"

    # Default
    return "stable"


def _classify_yield_curve(
    t10y3m: float | None,
    t10y2y: float | None,
) -> str:
    """Classify yield curve shape."""
    # Prefer 10Y-3M spread as a richer signal, fall back to 10Y-2Y
    spread = t10y3m if t10y3m is not None else t10y2y
    if spread is None:
        return "normal"
    if spread < -0.1:
        return "inverted"
    if spread < 0.3:
        return "flat"
    return "normal"


def _classify_credit(
    credit_spread: float | None,
    nfci: float | None,
) -> str:
    """Classify credit conditions based on HY spread and NFCI."""
    if credit_spread is not None:
        if credit_spread > 5.0:
            return "tight"
        if credit_spread < 3.0:
            return "loose"
        return "normal"

    # Fall back to NFCI if credit spread is unavailable
    if nfci is not None:
        if nfci > 0.25:
            return "tight"
        if nfci < -0.25:
            return "loose"
        return "normal"

    return "normal"


def _classify_labor(
    claims: float | None,
    unemployment: float | None,
    sahm: float | None,
) -> str:
    """Classify labor market conditions."""
    # Sahm rule is the most direct recession indicator for labor
    if sahm is not None and sahm > 0.5:
        return "weak"

    weak_signals = 0
    strong_signals = 0

    if claims is not None:
        if claims > 300_000:
            weak_signals += 1
        elif claims < 220_000:
            strong_signals += 1

    if unemployment is not None:
        if unemployment > 5.0:
            weak_signals += 1
        elif unemployment < 4.0:
            strong_signals += 1

    if sahm is not None:
        if sahm > 0.3:
            weak_signals += 1
        elif sahm < 0.1:
            strong_signals += 1

    if weak_signals >= 2:
        return "weak"
    if weak_signals >= 1:
        return "weakening"
    if strong_signals >= 2:
        return "strong"
    return "strong"


# ---------------------------------------------------------------------------
# Summary builder
# ---------------------------------------------------------------------------

def _build_summary(
    *,
    regime: str,
    indicators: dict[str, float],
    yield_curve_signal: str,
    credit_conditions: str,
    labor_market: str,
    indpro_yoy: float | None,
) -> str:
    """Build a one-paragraph summary suitable for LLM context injection."""
    parts: list[str] = []

    regime_desc = {
        "crisis": "The economy is in a crisis state with elevated financial stress.",
        "contraction": "The economy shows signs of contraction or approaching recession.",
        "expansion": "The economy is in expansion with broad-based growth.",
        "stable": "The economy is in a stable state without extreme signals.",
    }
    parts.append(regime_desc.get(regime, "Economic conditions are mixed."))

    # Financial stress
    stress = indicators.get("financial_stress")
    vix = indicators.get("vix")
    if stress is not None or vix is not None:
        stress_parts = []
        if stress is not None:
            stress_parts.append(f"financial stress index at {stress:.2f}")
        if vix is not None:
            stress_parts.append(f"VIX at {vix:.1f}")
        parts.append(f"Financial conditions: {', '.join(stress_parts)}.")

    # Yield curve
    parts.append(f"The yield curve is {yield_curve_signal}.")

    # Credit
    credit = indicators.get("credit_spreads")
    if credit is not None:
        parts.append(f"High-yield credit spreads are at {credit:.2f}% ({credit_conditions} conditions).")

    # Labor
    unemployment = indicators.get("unemployment")
    claims = indicators.get("initial_claims")
    labor_parts = []
    if unemployment is not None:
        labor_parts.append(f"unemployment at {unemployment:.1f}%")
    if claims is not None:
        labor_parts.append(f"initial claims at {claims:,.0f}")
    if labor_parts:
        parts.append(f"Labor market is {labor_market}: {', '.join(labor_parts)}.")

    # Consumer sentiment
    umcsent = indicators.get("consumer_sentiment")
    if umcsent is not None:
        parts.append(f"Consumer sentiment reads {umcsent:.1f}.")

    # Industrial production
    if indpro_yoy is not None:
        parts.append(f"Industrial production is {'growing' if indpro_yoy > 0 else 'declining'} at {indpro_yoy:.1f}% YoY.")

    # Recession probability
    rec_prob = indicators.get("recession_probability")
    if rec_prob is not None:
        parts.append(f"Model-based recession probability is {rec_prob:.1f}%.")

    return " ".join(parts)
