"""Historical outcome construction and model training pipeline.

Builds labeled datasets from FRED history for each template category,
fits proper statsmodels Probit/Logit/OLS models, saves coefficients,
and provides backtesting metrics.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Directory to persist trained model coefficients
_COEFF_DIR = Path(__file__).resolve().parent / "trained_coefficients"


def ensure_coeff_dir() -> Path:
    _COEFF_DIR.mkdir(exist_ok=True)
    return _COEFF_DIR


def save_coefficients(category: str, data: dict) -> None:
    """Save fitted coefficients to JSON."""
    path = ensure_coeff_dir() / f"{category}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info("Saved coefficients for %s to %s", category, path)


def load_coefficients(category: str) -> dict | None:
    """Load fitted coefficients from JSON, or None if not trained."""
    path = _COEFF_DIR / f"{category}.json"
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        logger.warning("Failed to load coefficients for %s: %s", category, e)
        return None


# ---------------------------------------------------------------------------
# Outcome construction helpers
# ---------------------------------------------------------------------------

def build_fed_cut_outcomes(df: pd.DataFrame) -> pd.Series:
    """Construct binary outcomes: 1 = Fed funds rate decreased next period.

    Uses month-over-month change in FEDFUNDS.
    """
    ff = df["fed_funds"] if "fed_funds" in df.columns else None
    if ff is None or len(ff) < 2:
        return pd.Series(dtype=float)
    changes = ff.diff().shift(-1)  # next-period change
    return (changes < -0.1).astype(float).dropna()


def build_fed_hike_outcomes(df: pd.DataFrame) -> pd.Series:
    """Construct binary outcomes: 1 = Fed funds rate increased next period."""
    ff = df["fed_funds"] if "fed_funds" in df.columns else None
    if ff is None or len(ff) < 2:
        return pd.Series(dtype=float)
    changes = ff.diff().shift(-1)
    return (changes > 0.1).astype(float).dropna()


def build_cpi_threshold_outcomes(
    df: pd.DataFrame, threshold: float = 3.0
) -> pd.Series:
    """Construct binary outcomes: 1 = CPI YoY > threshold next period."""
    if "cpi" not in df.columns:
        return pd.Series(dtype=float)
    cpi = df["cpi"]
    cpi_yoy = cpi.pct_change(periods=12) * 100
    # Shift forward: did CPI YoY exceed threshold in the NEXT period?
    outcome = (cpi_yoy.shift(-1) > threshold).astype(float)
    return outcome.dropna()


def build_unemployment_threshold_outcomes(
    df: pd.DataFrame, threshold: float = 5.0
) -> pd.Series:
    """Construct binary outcomes: 1 = UNRATE > threshold next quarter."""
    if "unemployment" not in df.columns:
        return pd.Series(dtype=float)
    unrate = df["unemployment"]
    # 3-month forward: did unemployment exceed threshold?
    future_unrate = unrate.shift(-3)
    outcome = (future_unrate > threshold).astype(float)
    return outcome.dropna()


def build_gdp_threshold_outcomes(
    df: pd.DataFrame, threshold: float = 2.0
) -> pd.Series:
    """Construct binary outcomes: 1 = GDP growth > threshold."""
    if "gdp" not in df.columns:
        return pd.Series(dtype=float)
    gdp = df["gdp"]
    gdp_growth = gdp.pct_change(periods=4) * 100  # YoY for quarterly
    outcome = (gdp_growth > threshold).astype(float)
    return outcome.dropna()


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------

def build_fed_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build feature matrix for Fed rate decision model."""
    features = pd.DataFrame(index=df.index)

    if "fed_funds" in df.columns and "treasury_2y" in df.columns:
        features["spread_2y_ff"] = df["treasury_2y"] - df["fed_funds"]

    if "spread_10y2y" in df.columns:
        features["spread_10y2y"] = df["spread_10y2y"]

    if "cpi" in df.columns:
        features["cpi_yoy"] = df["cpi"].pct_change(periods=12) * 100

    if "unemployment" in df.columns:
        features["unemployment"] = df["unemployment"]

    # Taylor Rule gap
    if all(c in features.columns for c in ["cpi_yoy", "unemployment"]):
        if "fed_funds" in df.columns:
            r_star = 2.5
            taylor = (r_star + features["cpi_yoy"]
                      + 0.5 * (features["cpi_yoy"] - 2.0)
                      + 0.5 * (4.5 - features["unemployment"]))
            features["taylor_gap"] = taylor - df["fed_funds"]

    return features.dropna()


def build_inflation_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build feature matrix for CPI threshold model."""
    features = pd.DataFrame(index=df.index)

    if "cpi" in df.columns:
        cpi_yoy = df["cpi"].pct_change(periods=12) * 100
        features["cpi_current_yoy"] = cpi_yoy
        mom = df["cpi"].pct_change() * 100
        features["cpi_momentum"] = mom.rolling(6).mean()

    if "oil_wti" in df.columns:
        features["oil_yoy_change"] = df["oil_wti"].pct_change(periods=252) * 100

    if "avg_hourly_earnings" in df.columns:
        features["wage_growth"] = df["avg_hourly_earnings"].pct_change(periods=12) * 100

    return features.dropna()


def build_labor_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build feature matrix for unemployment threshold model."""
    features = pd.DataFrame(index=df.index)

    if "unemployment" in df.columns:
        features["unemployment"] = df["unemployment"]

    if "initial_claims" in df.columns:
        features["claims_trend"] = (
            df["initial_claims"].rolling(4).mean() - 220000
        ) / 100000

    if "jolts_openings" in df.columns:
        features["jolts_tightness"] = (df["jolts_openings"] - 7000) / 2000

    if "nonfarm_payrolls" in df.columns:
        features["payrolls_mom"] = df["nonfarm_payrolls"].diff()

    if "labor_force_participation" in df.columns:
        features["lfpr_change"] = df["labor_force_participation"].diff(periods=3)

    return features.dropna()


def build_gdp_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build feature matrix for GDP nowcast model."""
    features = pd.DataFrame(index=df.index)

    if "industrial_production" in df.columns:
        features["ip_yoy"] = df["industrial_production"].pct_change(periods=12) * 100

    if "retail_sales" in df.columns:
        features["retail_yoy"] = df["retail_sales"].pct_change(periods=12) * 100

    if "initial_claims" in df.columns:
        features["claims_ma"] = df["initial_claims"].rolling(4).mean() / 1000

    if "nonfarm_payrolls" in df.columns:
        features["payrolls_3m_avg"] = df["nonfarm_payrolls"].diff().rolling(3).mean()

    return features.dropna()


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------

def fit_logit(X: pd.DataFrame, y: pd.Series) -> dict:
    """Fit a statsmodels Logit model and return coefficients."""
    import statsmodels.api as sm

    # Align indices
    common = X.index.intersection(y.index)
    X_fit = sm.add_constant(X.loc[common])
    y_fit = y.loc[common]

    if len(y_fit) < 30:
        logger.warning("Too few observations (%d) for reliable logit fit", len(y_fit))

    try:
        model = sm.Logit(y_fit, X_fit)
        result = model.fit(disp=0, maxiter=100)

        coefficients = {}
        for name in X.columns:
            coefficients[name] = float(result.params.get(name, 0))
        intercept = float(result.params.get("const", 0))

        # Diagnostics
        diagnostics = {
            "n_obs": int(len(y_fit)),
            "pseudo_r2": float(result.prsquared),
            "aic": float(result.aic),
            "bic": float(result.bic),
            "converged": bool(result.mle_retvals.get("converged", False)),
            "log_likelihood": float(result.llf),
        }

        # P-values for feature significance
        pvalues = {}
        for name in X.columns:
            pvalues[name] = float(result.pvalues.get(name, 1.0))

        return {
            "coefficients": coefficients,
            "intercept": intercept,
            "diagnostics": diagnostics,
            "pvalues": pvalues,
            "fitted_at": datetime.now().isoformat(),
        }

    except Exception as e:
        logger.error("Logit fitting failed: %s", e)
        return {"error": str(e)}


def fit_probit(X: pd.DataFrame, y: pd.Series) -> dict:
    """Fit a statsmodels Probit model and return coefficients."""
    import statsmodels.api as sm

    common = X.index.intersection(y.index)
    X_fit = sm.add_constant(X.loc[common])
    y_fit = y.loc[common]

    if len(y_fit) < 30:
        logger.warning("Too few observations (%d) for reliable probit fit", len(y_fit))

    try:
        model = sm.Probit(y_fit, X_fit)
        result = model.fit(disp=0, maxiter=100)

        coefficients = {}
        for name in X.columns:
            coefficients[name] = float(result.params.get(name, 0))
        intercept = float(result.params.get("const", 0))

        diagnostics = {
            "n_obs": int(len(y_fit)),
            "pseudo_r2": float(result.prsquared),
            "aic": float(result.aic),
            "bic": float(result.bic),
            "converged": bool(result.mle_retvals.get("converged", False)),
            "log_likelihood": float(result.llf),
        }

        pvalues = {}
        for name in X.columns:
            pvalues[name] = float(result.pvalues.get(name, 1.0))

        return {
            "coefficients": coefficients,
            "intercept": intercept,
            "diagnostics": diagnostics,
            "pvalues": pvalues,
            "fitted_at": datetime.now().isoformat(),
        }

    except Exception as e:
        logger.error("Probit fitting failed: %s", e)
        return {"error": str(e)}


def fit_ols(X: pd.DataFrame, y: pd.Series) -> dict:
    """Fit OLS regression and return coefficients + residual std."""
    import statsmodels.api as sm

    common = X.index.intersection(y.index)
    X_fit = sm.add_constant(X.loc[common])
    y_fit = y.loc[common]

    try:
        model = sm.OLS(y_fit, X_fit)
        result = model.fit()

        coefficients = {}
        for name in X.columns:
            coefficients[name] = float(result.params.get(name, 0))
        intercept = float(result.params.get("const", 0))

        diagnostics = {
            "n_obs": int(len(y_fit)),
            "r_squared": float(result.rsquared),
            "adj_r_squared": float(result.rsquared_adj),
            "residual_std": float(np.sqrt(result.mse_resid)),
            "f_statistic": float(result.fvalue) if result.fvalue else 0,
            "aic": float(result.aic),
        }

        pvalues = {}
        for name in X.columns:
            pvalues[name] = float(result.pvalues.get(name, 1.0))

        return {
            "coefficients": coefficients,
            "intercept": intercept,
            "residual_std": float(np.sqrt(result.mse_resid)),
            "diagnostics": diagnostics,
            "pvalues": pvalues,
            "fitted_at": datetime.now().isoformat(),
        }

    except Exception as e:
        logger.error("OLS fitting failed: %s", e)
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------

def backtest_binary_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "logit",
    n_splits: int = 5,
) -> dict:
    """Walk-forward backtest of a binary classification model.

    Splits data chronologically, trains on earlier data, tests on later.
    Returns accuracy, Brier score, and calibration metrics.
    """
    import statsmodels.api as sm

    common = X.index.intersection(y.index)
    X_all = X.loc[common].sort_index()
    y_all = y.loc[common].sort_index()

    n = len(y_all)
    if n < 60:
        return {"error": "Insufficient data for backtesting", "n_obs": n}

    split_size = n // (n_splits + 1)
    results = []

    for i in range(n_splits):
        train_end = split_size * (i + 2)
        test_start = train_end
        test_end = min(test_start + split_size, n)

        if test_end <= test_start:
            continue

        X_train = sm.add_constant(X_all.iloc[:train_end])
        y_train = y_all.iloc[:train_end]
        X_test = sm.add_constant(X_all.iloc[test_start:test_end])
        y_test = y_all.iloc[test_start:test_end]

        try:
            if model_type == "logit":
                model = sm.Logit(y_train, X_train)
            else:
                model = sm.Probit(y_train, X_train)

            fit = model.fit(disp=0, maxiter=100)
            pred_probs = fit.predict(X_test)

            # Brier score: mean squared error of probability predictions
            brier = float(((pred_probs - y_test) ** 2).mean())

            # Accuracy at 0.5 threshold
            pred_labels = (pred_probs > 0.5).astype(float)
            accuracy = float((pred_labels == y_test).mean())

            # Calibration: actual rate in predicted probability bins
            results.append({
                "fold": i,
                "train_size": train_end,
                "test_size": test_end - test_start,
                "brier_score": brier,
                "accuracy": accuracy,
                "mean_predicted": float(pred_probs.mean()),
                "actual_rate": float(y_test.mean()),
            })

        except Exception as e:
            results.append({"fold": i, "error": str(e)})

    if not results:
        return {"error": "All folds failed"}

    valid = [r for r in results if "brier_score" in r]
    if valid:
        avg_brier = np.mean([r["brier_score"] for r in valid])
        avg_accuracy = np.mean([r["accuracy"] for r in valid])
        avg_calibration_error = np.mean([
            abs(r["mean_predicted"] - r["actual_rate"]) for r in valid
        ])
    else:
        avg_brier = avg_accuracy = avg_calibration_error = float("nan")

    return {
        "n_splits": n_splits,
        "avg_brier_score": float(avg_brier),
        "avg_accuracy": float(avg_accuracy),
        "avg_calibration_error": float(avg_calibration_error),
        "fold_results": results,
    }


# ---------------------------------------------------------------------------
# Full training pipeline
# ---------------------------------------------------------------------------

def train_all_models() -> dict:
    """Train all model templates from FRED historical data.

    Returns a summary of training results for each category.
    """
    from prededge.econometrics.data import build_feature_dataframe, get_fred_series

    results = {}

    # --- Fed Rates ---
    logger.info("Training fed_rates models...")
    try:
        fed_series = {
            "fed_funds": "FEDFUNDS",
            "treasury_2y": "GS2",
            "spread_10y2y": "T10Y2Y",
            "cpi": "CPIAUCSL",
            "unemployment": "UNRATE",
        }
        df = build_feature_dataframe(fed_series, periods=500)

        if not df.empty and len(df) > 60:
            X = build_fed_features(df)
            y_cut = build_fed_cut_outcomes(df)
            y_hike = build_fed_hike_outcomes(df)

            cut_fit = fit_logit(X, y_cut)
            hike_fit = fit_logit(X, y_hike)

            if "error" not in cut_fit:
                cut_bt = backtest_binary_model(X, y_cut, "logit")
                cut_fit["backtest"] = cut_bt
                save_coefficients("fed_rates_cut", cut_fit)

            if "error" not in hike_fit:
                hike_bt = backtest_binary_model(X, y_hike, "logit")
                hike_fit["backtest"] = hike_bt
                save_coefficients("fed_rates_hike", hike_fit)

            results["fed_rates"] = {
                "cut": cut_fit.get("diagnostics", cut_fit),
                "hike": hike_fit.get("diagnostics", hike_fit),
            }
        else:
            results["fed_rates"] = {"error": "Insufficient FRED data"}

    except Exception as e:
        results["fed_rates"] = {"error": str(e)}

    # --- Inflation ---
    logger.info("Training inflation model...")
    try:
        infl_series = {
            "cpi": "CPIAUCSL",
            "oil_wti": "DCOILWTICO",
            "avg_hourly_earnings": "CES0500000003",
        }
        df = build_feature_dataframe(infl_series, periods=500)

        if not df.empty and len(df) > 60:
            X = build_inflation_features(df)
            y = build_cpi_threshold_outcomes(df, threshold=3.0)

            fit = fit_probit(X, y)
            if "error" not in fit:
                bt = backtest_binary_model(X, y, "probit")
                fit["backtest"] = bt
                save_coefficients("inflation", fit)

            results["inflation"] = fit.get("diagnostics", fit)
        else:
            results["inflation"] = {"error": "Insufficient FRED data"}

    except Exception as e:
        results["inflation"] = {"error": str(e)}

    # --- Labor ---
    logger.info("Training labor model...")
    try:
        labor_series = {
            "unemployment": "UNRATE",
            "initial_claims": "ICSA",
            "nonfarm_payrolls": "PAYEMS",
            "jolts_openings": "JTSJOL",
            "labor_force_participation": "CIVPART",
        }
        df = build_feature_dataframe(labor_series, periods=500)

        if not df.empty and len(df) > 60:
            X = build_labor_features(df)
            y = build_unemployment_threshold_outcomes(df, threshold=5.0)

            fit = fit_probit(X, y)
            if "error" not in fit:
                bt = backtest_binary_model(X, y, "probit")
                fit["backtest"] = bt
                save_coefficients("labor", fit)

            results["labor"] = fit.get("diagnostics", fit)
        else:
            results["labor"] = {"error": "Insufficient FRED data"}

    except Exception as e:
        results["labor"] = {"error": str(e)}

    # --- GDP ---
    logger.info("Training GDP model...")
    try:
        gdp_series = {
            "gdp": "GDP",
            "industrial_production": "INDPRO",
            "retail_sales": "RSXFS",
            "initial_claims": "ICSA",
            "nonfarm_payrolls": "PAYEMS",
        }
        df = build_feature_dataframe(gdp_series, periods=500)

        if not df.empty and len(df) > 30:
            X = build_gdp_features(df)
            # For OLS: predict GDP growth directly
            if "gdp" in df.columns:
                y = df["gdp"].pct_change(periods=4) * 100  # QoQ annualized approx
                y = y.dropna()
                fit = fit_ols(X, y)
                if "error" not in fit:
                    save_coefficients("gdp", fit)
                results["gdp"] = fit.get("diagnostics", fit)
            else:
                results["gdp"] = {"error": "GDP series not available"}
        else:
            results["gdp"] = {"error": "Insufficient FRED data"}

    except Exception as e:
        results["gdp"] = {"error": str(e)}

    logger.info("Training complete.")
    return results
