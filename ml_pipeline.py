"""
ML Training, Evaluation, and Inference Engine for Stock Market Movement Prediction (^NSEI).

Reproduces the time-series-aware preprocessing and 6-model GridSearchCV pipeline
from Notebooks/main.ipynb, persists the trained models and metadata to
artifacts/model_bundle.joblib, and exposes clean inference & analytics helpers
for the web backend.
"""

from __future__ import annotations

import pathlib
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Notebooks" / "NSEI_Featured.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"

LEAK_COLUMNS = [
    "Target_Direction",
    "Return_3d_Future",
    "Return_5d_Future",
    "Target_Strong",
    "Target_Magnitude",
]

TEAM_MEMBERS = [
    {"name": "Abhay", "roll_number": "2410990972", "role": "ML Pipeline & Feature Engineering"},
    {"name": "Arshiya", "roll_number": "2410990861", "role": "Model Tuning & SVM Optimization"},
    {"name": "Amisha", "roll_number": "2410990829", "role": "Data Cleaning & Validation"},
    {"name": "Chetanya", "roll_number": "2410991020", "role": "Evaluation & Web Integration"},
]

MODEL_SPECS = [
    {
        "key": "svm",
        "name": "SVM (Tuned)",
        "family": "Kernel Based",
        "needs_scaling": True,
        "strength": "Best overall precision & balanced trading reliability",
        "estimator": SVC(probability=True, random_state=42),
        "param_grid": {
            "C": [0.1, 1, 10],
            "gamma": ["scale", 0.01, 0.001],
            "kernel": ["rbf"],
        },
        "scoring": "accuracy",
    },
    {
        "key": "xgb",
        "name": "XGBoost (Tuned)",
        "family": "Gradient Boosted Trees",
        "needs_scaling": False,
        "strength": "High recall — captures broad bullish opportunities",
        "estimator": XGBClassifier(eval_metric="logloss", random_state=42),
        "param_grid": {
            "n_estimators": [100, 200],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [2, 3, 4],
            "subsample": [0.8, 1.0],
        },
        "scoring": "f1",
    },
    {
        "key": "gb",
        "name": "Gradient Boosting (Tuned)",
        "family": "Ensemble Boosting",
        "needs_scaling": False,
        "strength": "Balanced non-linear pattern detection",
        "estimator": GradientBoostingClassifier(random_state=42),
        "param_grid": {
            "n_estimators": [100, 200],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [2, 3, 4],
            "subsample": [0.8, 1.0],
        },
        "scoring": "accuracy",
    },
    {
        "key": "knn",
        "name": "KNN (Tuned)",
        "family": "Distance Based",
        "needs_scaling": True,
        "strength": "Local similarity & regime matching",
        "estimator": KNeighborsClassifier(),
        "param_grid": {
            "n_neighbors": [5, 10, 15, 25],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"],
        },
        "scoring": "accuracy",
    },
    {
        "key": "lr",
        "name": "Logistic Regression (Tuned)",
        "family": "Linear Classifier",
        "needs_scaling": True,
        "strength": "Interpretable linear baseline with high recall",
        "estimator": LogisticRegression(max_iter=1000, random_state=42),
        "param_grid": {
            "C": [0.01, 0.1, 1, 10],
            "penalty": ["l2"],
            "solver": ["lbfgs"],
        },
        "scoring": "accuracy",
    },
    {
        "key": "rf",
        "name": "Random Forest (Tuned)",
        "family": "Bagging Ensemble",
        "needs_scaling": False,
        "strength": "Strong variance reduction & feature importance",
        "estimator": RandomForestClassifier(random_state=42),
        "param_grid": {
            "n_estimators": [100, 200],
            "max_depth": [3, 5, 7],
            "min_samples_split": [5, 10],
            "min_samples_leaf": [2, 5],
            "max_features": ["sqrt"],
        },
        "scoring": "accuracy",
    },
]


def load_dataset(csv_path: pathlib.Path = DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load NSEI_Featured.csv, remove leakage columns, and shift features by 1 day."""
    raw_df = pd.read_csv(csv_path)
    dates = pd.to_datetime(raw_df["Date"]).dt.strftime("%Y-%m-%d")

    feature_df = raw_df.drop(columns=["Date"] + LEAK_COLUMNS)
    target = raw_df["Target_Direction"].astype(int)

    # Shift features by 1 trading day to prevent lookahead leakage (matching main.ipynb)
    shifted_X = feature_df.shift(1).dropna()
    aligned_y = target.loc[shifted_X.index]
    aligned_dates = dates.loc[shifted_X.index]
    aligned_raw = raw_df.loc[shifted_X.index].copy()
    aligned_raw["DateStr"] = aligned_dates

    return aligned_raw, shifted_X, aligned_y, aligned_dates


def _compute_metrics(y_true: pd.Series, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    preds = (probs > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "mean_prob": round(float(np.mean(probs)), 4),
    }


def _compute_eda_summary(raw_df: pd.DataFrame, feature_names: list[str]) -> dict[str, Any]:
    """Compute real EDA metrics (RSI zones, correlations, dataset stats) from NSEI_Featured.csv."""
    rsi = raw_df["RSI_14"]
    target = raw_df["Target_Direction"]

    def _zone_rate(mask: pd.Series) -> dict[str, Any]:
        subset = target[mask]
        return {
            "count": int(len(subset)),
            "up_rate": round(float(subset.mean() * 100), 1) if len(subset) else 0.0,
        }

    rsi_zones = {
        "oversold": _zone_rate(rsi <= 30),
        "neutral": _zone_rate((rsi >= 40) & (rsi <= 60)),
        "overbought": _zone_rate(rsi >= 70),
    }

    corrs = (
        raw_df[feature_names]
        .corrwith(target)
        .dropna()
        .abs()
        .sort_values(ascending=False)
        .head(10)
    )
    top_correlations = [
        {"feature": feat, "abs_corr": round(float(val), 4)}
        for feat, val in corrs.items()
    ]

    return {
        "total_rows": int(len(raw_df)),
        "feature_count": len(feature_names),
        "date_start": str(raw_df["DateStr"].iloc[0]),
        "date_end": str(raw_df["DateStr"].iloc[-1]),
        "up_ratio": round(float(target.mean() * 100), 2),
        "rsi_zones": rsi_zones,
        "top_correlations": top_correlations,
    }


def train_and_save_bundle(force: bool = False) -> dict[str, Any]:
    """Train all 6 tuned models using TimeSeriesSplit GridSearchCV and persist bundle."""
    if BUNDLE_PATH.exists() and not force:
        return joblib.load(BUNDLE_PATH)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df, X, y, dates = load_dataset()
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    tscv = TimeSeriesSplit(n_splits=5)
    models: dict[str, Any] = {}
    leaderboard: list[dict[str, Any]] = []
    test_probs_by_model: dict[str, np.ndarray] = {}

    for spec in MODEL_SPECS:
        key = spec["key"]
        train_input = X_train_scaled if spec["needs_scaling"] else X_train
        test_input = X_test_scaled if spec["needs_scaling"] else X_test

        grid = GridSearchCV(
            spec["estimator"],
            spec["param_grid"],
            cv=tscv,
            scoring=spec["scoring"],
            n_jobs=-1,
        )
        grid.fit(train_input, y_train)
        best_model = grid.best_estimator_
        probs = best_model.predict_proba(test_input)[:, 1]
        metrics = _compute_metrics(y_test, probs)

        models[key] = {
            "estimator": best_model,
            "needs_scaling": spec["needs_scaling"],
            "name": spec["name"],
            "family": spec["family"],
            "strength": spec["strength"],
            "best_params": grid.best_params_,
            "metrics": metrics,
        }
        test_probs_by_model[key] = probs
        leaderboard.append({
            "key": key,
            "name": spec["name"],
            "family": spec["family"],
            "strength": spec["strength"],
            "best_params": grid.best_params_,
            **metrics,
        })

    # Sort leaderboard by precision descending (matching project's trading quality priority)
    leaderboard.sort(key=lambda item: (item["precision"], item["accuracy"]), reverse=True)

    # Feature importance from tuned Random Forest
    rf_model = models["rf"]["estimator"]
    rf_importances = sorted(
        [
            {"feature": feat, "importance": round(float(imp), 4)}
            for feat, imp in zip(feature_names, rf_model.feature_importances_)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )[:12]

    # Build test-period history records (last 180 test days) for interactive backtest chart
    test_indices = X_test.index
    test_raw = raw_df.loc[test_indices].copy()
    test_raw["svm_prob"] = test_probs_by_model["svm"]
    test_raw["xgb_prob"] = test_probs_by_model["xgb"]
    test_raw["gb_prob"] = test_probs_by_model["gb"]
    test_raw["rf_prob"] = test_probs_by_model["rf"]
    test_raw["knn_prob"] = test_probs_by_model["knn"]
    test_raw["lr_prob"] = test_probs_by_model["lr"]

    history_rows = []
    for _, row in test_raw.tail(200).iterrows():
        history_rows.append({
            "date": str(row["DateStr"]),
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]),
            "ma_5": round(float(row["MA_5"]), 2),
            "ma_20": round(float(row["MA_20"]), 2),
            "ma_50": round(float(row["MA_50"]), 2),
            "rsi_14": round(float(row["RSI_14"]), 2),
            "macd": round(float(row["MACD"]), 2),
            "macd_signal": round(float(row["MACD_Signal"]), 2),
            "volatility_10": round(float(row["Volatility_10"]), 2),
            "bb_position": round(float(row["BB_Position"]), 3),
            "roc_5": round(float(row["ROC_5"]), 2),
            "volume_spike": round(float(row["Volume_Spike"]), 3),
            "actual_direction": int(row["Target_Direction"]),
            "svm_prob": round(float(row["svm_prob"]), 4),
            "xgb_prob": round(float(row["xgb_prob"]), 4),
        })

    # Feature baseline medians and recent lookup by date
    feature_medians = {feat: float(X[feat].median()) for feat in feature_names}
    feature_stats = {
        feat: {
            "min": round(float(X[feat].quantile(0.02)), 4),
            "median": round(float(X[feat].median()), 4),
            "max": round(float(X[feat].quantile(0.98)), 4),
        }
        for feat in [
            "Close", "Open", "High", "Low", "Volume",
            "RSI_14", "MACD", "MACD_Signal", "MA_5", "MA_20", "MA_50",
            "Volatility_10", "Volume_Spike", "BB_Position", "ROC_5",
        ]
    }

    # Build lookup of recent 90 trading days (unshifted raw features matching prediction input)
    raw_full = pd.read_csv(DATA_PATH)
    raw_full["DateStr"] = pd.to_datetime(raw_full["Date"]).dt.strftime("%Y-%m-%d")
    recent_vectors = {}
    for _, row in raw_full.tail(90).iterrows():
        recent_vectors[str(row["DateStr"])] = {
            "date": str(row["DateStr"]),
            "actual_next_direction": int(row["Target_Direction"]),
            "features": {feat: float(row[feat]) for feat in feature_names},
        }

    bundle = {
        "scaler": scaler,
        "feature_names": feature_names,
        "models": models,
        "leaderboard": leaderboard,
        "feature_importances": rf_importances,
        "eda": _compute_eda_summary(raw_df, feature_names),
        "history": history_rows,
        "feature_medians": feature_medians,
        "feature_stats": feature_stats,
        "recent_vectors": recent_vectors,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "split_date_start": str(dates.loc[X_test.index[0]]),
        "split_date_end": str(dates.loc[X_test.index[-1]]),
    }

    joblib.dump(bundle, BUNDLE_PATH)
    return bundle


def get_bundle() -> dict[str, Any]:
    """Load persisted model bundle, training first if not yet saved."""
    return train_and_save_bundle(force=False)


def _apply_consistent_derived_features(vec: dict[str, float]) -> dict[str, float]:
    """Keep derived technical ratios consistent when user edits primary price/indicator sliders."""
    close = max(vec.get("Close", 24000.0), 1.0)
    open_p = max(vec.get("Open", close), 1.0)
    high_p = max(vec.get("High", close), close, open_p)
    low_p = max(min(vec.get("Low", close), close, open_p), 1.0)
    ma5 = max(vec.get("MA_5", close), 1.0)
    ma20 = max(vec.get("MA_20", close), 1.0)
    ma50 = max(vec.get("MA_50", close), 1.0)
    ma200 = max(vec.get("MA_200", close), 1.0)
    rsi = float(np.clip(vec.get("RSI_14", 50.0), 0.0, 100.0))
    macd = float(vec.get("MACD", 0.0))
    macd_signal = float(vec.get("MACD_Signal", 0.0))
    vol10 = max(vec.get("Volatility_10", 1.0), 0.01)
    vol30 = max(vec.get("Volatility_30", vol10), 0.01)

    vec["Close"] = close
    vec["Open"] = open_p
    vec["High"] = high_p
    vec["Low"] = low_p
    vec["RSI_14"] = rsi
    vec["RSI_Extreme"] = 1.0 if (rsi >= 70.0 or rsi <= 30.0) else 0.0
    vec["MACD"] = macd
    vec["MACD_Signal"] = macd_signal
    vec["MACD_Hist"] = macd - macd_signal
    vec["MACD_Positive"] = 1.0 if macd > 0 else 0.0
    vec["Trend_5_20"] = ma5 / ma20
    vec["Trend_20_50"] = ma20 / ma50
    vec["Trend_50_200"] = ma50 / ma200
    vec["Price_vs_MA20"] = close / ma20
    vec["Price_vs_MA50"] = close / ma50
    vec["Close_5_ratio"] = close / ma5
    vec["High_Low_Ratio"] = high_p / low_p
    vec["Open_Close"] = open_p / close
    vec["Range"] = (high_p - low_p) / close
    vec["Volatility_Ratio"] = vol10 / vol30
    vec["High_Vol_Regime"] = 1.0 if vec["Volatility_Ratio"] > 1.0 else 0.0
    return vec


def _explain_signals(vec: dict[str, float]) -> list[dict[str, str]]:
    """Generate human-readable quantitative signal drivers matching the project's EDA findings."""
    drivers = []
    rsi = vec["RSI_14"]
    macd = vec["MACD"]
    macd_hist = vec["MACD_Hist"]
    price_vs_ma20 = vec["Price_vs_MA20"]
    vol_ratio = vec["Volatility_Ratio"]

    if rsi <= 35:
        drivers.append({"indicator": "RSI (14)", "signal": "BULLISH", "detail": f"Oversold zone ({rsi:.1f}) — historical 57.7% upward reversal probability."})
    elif rsi >= 70:
        drivers.append({"indicator": "RSI (14)", "signal": "BEARISH", "detail": f"Overbought zone ({rsi:.1f}) — elevated pullback risk (47.7% UP rate)."})
    else:
        drivers.append({"indicator": "RSI (14)", "signal": "NEUTRAL", "detail": f"Neutral momentum ({rsi:.1f}) — no extreme overbought/oversold skew."})

    if macd_hist > 0:
        drivers.append({"indicator": "MACD Histogram", "signal": "BULLISH", "detail": f"Positive spread (+{macd_hist:.1f}) above signal line; MACD ({macd:.1f}) is strongest driver."})
    else:
        drivers.append({"indicator": "MACD Histogram", "signal": "BEARISH", "detail": f"Negative spread ({macd_hist:.1f}) below signal line; MACD ({macd:.1f}) signals weakening trend."})

    if price_vs_ma20 >= 1.0:
        drivers.append({"indicator": "Price vs MA20", "signal": "BULLISH", "detail": f"Trading {(price_vs_ma20 - 1) * 100:.2f}% above 20-day moving average."})
    else:
        drivers.append({"indicator": "Price vs MA20", "signal": "BEARISH", "detail": f"Trading {(1 - price_vs_ma20) * 100:.2f}% below 20-day moving average."})

    if vol_ratio > 1.15:
        drivers.append({"indicator": "Volatility Regime", "signal": "CAUTION", "detail": f"Short-term volatility elevated ({vol_ratio:.2f}x 30-day baseline)."})
    else:
        drivers.append({"indicator": "Volatility Regime", "signal": "STABLE", "detail": f"Contained volatility ratio ({vol_ratio:.2f}x 30-day baseline)."})

    return drivers


def predict_from_payload(bundle: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Run live inference across all 6 trained models for a date or custom indicator input."""
    feature_names: list[str] = bundle["feature_names"]
    selected_key = str(payload.get("model", "svm")).lower()
    if selected_key not in bundle["models"]:
        selected_key = "svm"

    threshold = float(payload.get("threshold", 0.50))
    threshold = float(np.clip(threshold, 0.1, 0.9))

    date_key = payload.get("date")
    recent_vectors = bundle["recent_vectors"]
    latest_date = sorted(recent_vectors.keys())[-1]

    if date_key and date_key in recent_vectors:
        base_features = dict(recent_vectors[date_key]["features"])
        actual_dir = recent_vectors[date_key]["actual_next_direction"]
        source_date = date_key
    else:
        base_features = dict(recent_vectors[latest_date]["features"])
        actual_dir = None
        source_date = None

    # Apply user overrides (supports direct feature names or friendly lowercase keys)
    friendly_map = {
        "close": "Close",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "volume": "Volume",
        "rsi_14": "RSI_14",
        "macd": "MACD",
        "macd_signal": "MACD_Signal",
        "ma_5": "MA_5",
        "ma_20": "MA_20",
        "ma_50": "MA_50",
        "volatility_10": "Volatility_10",
        "volume_spike": "Volume_Spike",
        "bb_position": "BB_Position",
        "roc_5": "ROC_5",
        "return_1d": "Return_1d",
    }

    overrides = payload.get("features", {})
    if isinstance(overrides, dict):
        for k, v in overrides.items():
            target_col = friendly_map.get(k, k)
            if target_col in base_features and v is not None:
                base_features[target_col] = float(v)

    for k, target_col in friendly_map.items():
        if k in payload and payload[k] is not None:
            base_features[target_col] = float(payload[k])

    if not (date_key and date_key in recent_vectors and not overrides and not any(k in payload for k in friendly_map)):
        base_features = _apply_consistent_derived_features(base_features)

    X_df = pd.DataFrame([[base_features[f] for f in feature_names]], columns=feature_names)
    X_scaled = bundle["scaler"].transform(X_df)

    model_votes = []
    up_probs = []
    for spec in MODEL_SPECS:
        key = spec["key"]
        m_info = bundle["models"][key]
        X_in = X_scaled if m_info["needs_scaling"] else X_df
        prob_up = float(m_info["estimator"].predict_proba(X_in)[0, 1])
        pred = 1 if prob_up > threshold else 0
        up_probs.append(prob_up)
        model_votes.append({
            "key": key,
            "name": m_info["name"],
            "family": m_info["family"],
            "prob_up": round(prob_up, 4),
            "prob_down": round(1.0 - prob_up, 4),
            "direction": "UP" if pred == 1 else "DOWN",
            "precision_benchmark": m_info["metrics"]["precision"],
        })

    selected_vote = next(v for v in model_votes if v["key"] == selected_key)
    consensus_prob = float(np.mean(up_probs))
    up_votes = sum(1 for v in model_votes if v["direction"] == "UP")

    prob_up = selected_vote["prob_up"]
    confidence = abs(prob_up - 0.5) * 2.0

    return {
        "selected_model": selected_key,
        "selected_model_name": selected_vote["name"],
        "direction": selected_vote["direction"],
        "prob_up": prob_up,
        "prob_down": selected_vote["prob_down"],
        "confidence_pct": round(confidence * 100, 1),
        "threshold": threshold,
        "consensus": {
            "up_votes": up_votes,
            "down_votes": len(model_votes) - up_votes,
            "mean_prob_up": round(consensus_prob, 4),
            "direction": "UP" if consensus_prob > threshold else "DOWN",
        },
        "model_votes": model_votes,
        "signals": _explain_signals(base_features),
        "source_date": source_date,
        "actual_next_direction": ("UP" if actual_dir == 1 else "DOWN") if actual_dir is not None else None,
        "used_features": {
            "close": round(base_features["Close"], 2),
            "open": round(base_features["Open"], 2),
            "high": round(base_features["High"], 2),
            "low": round(base_features["Low"], 2),
            "volume": int(base_features["Volume"]),
            "rsi_14": round(base_features["RSI_14"], 2),
            "macd": round(base_features["MACD"], 2),
            "macd_signal": round(base_features["MACD_Signal"], 2),
            "ma_5": round(base_features["MA_5"], 2),
            "ma_20": round(base_features["MA_20"], 2),
            "ma_50": round(base_features["MA_50"], 2),
            "volatility_10": round(base_features["Volatility_10"], 2),
            "volume_spike": round(base_features["Volume_Spike"], 3),
            "bb_position": round(base_features["BB_Position"], 3),
            "roc_5": round(base_features["ROC_5"], 2),
        },
    }


def get_scenarios(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Build preset scenarios plus recent dates from the dataset."""
    recent_dates = sorted(bundle["recent_vectors"].keys())
    latest = bundle["recent_vectors"][recent_dates[-1]]["features"]

    def _pick_vals(f: dict[str, float]) -> dict[str, float]:
        return {
            "close": round(f["Close"], 2),
            "open": round(f["Open"], 2),
            "high": round(f["High"], 2),
            "low": round(f["Low"], 2),
            "volume": int(f["Volume"]),
            "rsi_14": round(f["RSI_14"], 2),
            "macd": round(f["MACD"], 2),
            "macd_signal": round(f["MACD_Signal"], 2),
            "ma_5": round(f["MA_5"], 2),
            "ma_20": round(f["MA_20"], 2),
            "ma_50": round(f["MA_50"], 2),
            "volatility_10": round(f["Volatility_10"], 2),
            "volume_spike": round(f["Volume_Spike"], 2),
            "bb_position": round(f["BB_Position"], 2),
            "roc_5": round(f["ROC_5"], 2),
        }

    latest_vals = _pick_vals(latest)
    return [
        {
            "id": "latest",
            "label": f"Latest Session ({recent_dates[-1]})",
            "description": "Actual final trading session in NSEI_Featured.csv",
            "date": recent_dates[-1],
            "features": latest_vals,
        },
        {
            "id": "oversold_reversal",
            "label": "Oversold Reversal Setup",
            "description": "Low RSI (27.5) with improving MACD histogram — classic bounce profile",
            "features": {
                **latest_vals,
                "rsi_14": 27.5,
                "macd": -110.0,
                "macd_signal": -185.0,
                "bb_position": 0.12,
                "volatility_10": 1.45,
                "volume_spike": 1.35,
                "roc_5": -2.4,
            },
        },
        {
            "id": "bullish_breakout",
            "label": "Bullish Trend Breakout",
            "description": "Strong upward momentum above MA20/MA50 with positive MACD crossover",
            "features": {
                **latest_vals,
                "close": 24650.0,
                "open": 24420.0,
                "high": 24710.0,
                "low": 24390.0,
                "ma_5": 24480.0,
                "ma_20": 23950.0,
                "ma_50": 23600.0,
                "rsi_14": 61.5,
                "macd": 145.0,
                "macd_signal": 85.0,
                "bb_position": 0.84,
                "volatility_10": 0.95,
                "volume_spike": 1.42,
                "roc_5": 2.9,
            },
        },
        {
            "id": "overbought_exhaustion",
            "label": "Overbought Exhaustion",
            "description": "Extended RSI (78.0) and stretched MACD — elevated correction risk",
            "features": {
                **latest_vals,
                "rsi_14": 78.0,
                "macd": 265.0,
                "macd_signal": 290.0,
                "bb_position": 0.97,
                "volatility_10": 1.85,
                "volume_spike": 0.85,
                "roc_5": 4.6,
            },
        },
    ]


if __name__ == "__main__":
    print("Training all 6 tuned models on NSEI_Featured.csv...")
    trained = train_and_save_bundle(force=True)
    print(f"Saved bundle to {BUNDLE_PATH}")
    print(f"Train rows: {trained['train_size']} | Test rows: {trained['test_size']}")
    for row in trained["leaderboard"]:
        print(
            f"{row['name']:28s} Acc={row['accuracy']:.4f} Prec={row['precision']:.4f} "
            f"Rec={row['recall']:.4f} F1={row['f1']:.4f} Params={row['best_params']}"
        )
