import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor
from sklearn.metrics import mean_absolute_error, r2_score, precision_recall_fscore_support
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from plots import (
    evaluate_price_buckets,
    build_calibration_table,
    plot_calibration_curve,
    compute_rolling_metrics,
    hard_switch_predictions,
    cost_weighted_mae,
    spike_weighted_penalty,
    underprediction_penalty,
    compute_daily_procurement_costs,
    plot_cumulative_monetary_error,
    compute_daily_aggregate_errors,
    summarize_daily_aggregate_errors,
    plot_daily_totals,
    plot_regime_confusion_matrix,
    plot_regime_distribution_over_time,
    plot_spike_timeline,
)

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


@dataclass
class Config:
    input_csv: Path
    output_dir: Path
    datetime_col: str
    price_col: str
    buy_col: str
    sell_col: str
    solar_col: str
    weather_cols: list
    test_size: float
    n_splits: int
    gbm_backend: str
    quantile_backend: str
    tune_gbm: bool
    enable_spike_hybrid: bool
    spike_threshold: float
    spike_adjustment: float
    plot_points: int
    use_log_target: bool
    weight_quantile: float
    weight_multiplier: float
    debug_fold: int | None
    regime_quantile: float
    regime_extreme_quantile: float
    regime_prob_threshold: float
    regime_min_samples: int
    regime_spike_weight: float
    regime_strategy: str
    regime_classes: int
    compare_regime_strategies: bool
    rolling_window_days: int
    rolling_step_days: int
    calibration_bins: int
    spike_penalty_multiplier: float
    underprediction_multiplier: float


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Time-series MCP price prediction pipeline")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--output-dir", default="outputs", help="Directory for outputs")
    parser.add_argument("--datetime-col", default="datetime")
    parser.add_argument("--price-col", default="price")
    parser.add_argument("--buy-col", default="buy_mw")
    parser.add_argument("--sell-col", default="sell_mw")
    parser.add_argument("--solar-col", default="solar")
    parser.add_argument(
        "--weather-cols",
        default="temp,solar,cloud,wind,humidity,rain",
        help="Comma-separated list of weather columns to include",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--gbm-backend", choices=["lightgbm", "xgboost"], default="lightgbm")
    parser.add_argument("--quantile-backend", choices=["lightgbm", "sklearn"], default="lightgbm")
    parser.add_argument("--no-gbm-tuning", action="store_true")
    parser.add_argument("--enable-spike-hybrid", action="store_true")
    parser.add_argument("--spike-threshold", type=float, default=50.0)
    parser.add_argument("--spike-adjustment", type=float, default=0.3)
    parser.add_argument("--plot-points", type=int, default=500)
    parser.add_argument("--use-log-target", action="store_true")
    parser.add_argument("--weight-quantile", type=float, default=0.9)
    parser.add_argument("--weight-multiplier", type=float, default=3.0)
    parser.add_argument("--debug-fold", type=int, default=None)
    parser.add_argument("--regime-quantile", type=float, default=0.9)
    parser.add_argument("--regime-extreme-quantile", type=float, default=0.98)
    parser.add_argument("--regime-prob-threshold", type=float, default=0.3)
    parser.add_argument("--regime-min-samples", type=int, default=50)
    parser.add_argument("--regime-spike-weight", type=float, default=5.0)
    parser.add_argument(
        "--regime-strategy",
        default="global",
        choices=["global", "rolling", "daily", "zscore"],
    )
    parser.add_argument("--regime-classes", type=int, default=3)
    parser.add_argument("--compare-regime-strategies", action="store_true")
    parser.add_argument("--rolling-window-days", type=int, default=30)
    parser.add_argument("--rolling-step-days", type=int, default=7)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--spike-penalty-multiplier", type=float, default=2.0)
    parser.add_argument("--underprediction-multiplier", type=float, default=2.0)

    args = parser.parse_args()

    weather_cols = [c.strip() for c in args.weather_cols.split(",") if c.strip()]
    return Config(
        input_csv=Path(args.input),
        output_dir=Path(args.output_dir),
        datetime_col=args.datetime_col,
        price_col=args.price_col,
        buy_col=args.buy_col,
        sell_col=args.sell_col,
        solar_col=args.solar_col,
        weather_cols=weather_cols,
        test_size=args.test_size,
        n_splits=args.n_splits,
        gbm_backend=args.gbm_backend,
        quantile_backend=args.quantile_backend,
        tune_gbm=not args.no_gbm_tuning,
        enable_spike_hybrid=args.enable_spike_hybrid,
        spike_threshold=args.spike_threshold,
        spike_adjustment=args.spike_adjustment,
        plot_points=args.plot_points,
        use_log_target=args.use_log_target,
        weight_quantile=args.weight_quantile,
        weight_multiplier=args.weight_multiplier,
        debug_fold=args.debug_fold,
        regime_quantile=args.regime_quantile,
        regime_extreme_quantile=args.regime_extreme_quantile,
        regime_prob_threshold=args.regime_prob_threshold,
        regime_min_samples=args.regime_min_samples,
        regime_spike_weight=args.regime_spike_weight,
        regime_strategy=args.regime_strategy,
        regime_classes=args.regime_classes,
        compare_regime_strategies=args.compare_regime_strategies,
        rolling_window_days=args.rolling_window_days,
        rolling_step_days=args.rolling_step_days,
        calibration_bins=args.calibration_bins,
        spike_penalty_multiplier=args.spike_penalty_multiplier,
        underprediction_multiplier=args.underprediction_multiplier,
    )


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    # SMAPE: symmetric mean absolute percentage error (in percent)
    num = np.abs(y_pred - y_true)
    denom = (np.abs(y_true) + np.abs(y_pred)) + eps
    return float(np.mean(2.0 * num / denom) * 100)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "smape": smape(y_true, y_pred),
    }


def build_sample_weights(y_values: np.ndarray) -> np.ndarray:
    threshold = np.percentile(y_values, 90)
    return np.where(y_values > threshold, 3.0, 1.0)


def build_sample_weights_configured(
    y_values: np.ndarray,
    quantile: float,
    high_weight: float,
) -> np.ndarray:
    threshold = np.percentile(y_values, quantile * 100.0)
    return np.where(y_values > threshold, high_weight, 1.0)


def transform_target(y_values: np.ndarray, use_log_target: bool) -> np.ndarray:
    if not use_log_target:
        return y_values
    if np.any(y_values < 0):
        raise ValueError("Log target requested but negative values found.")
    return np.log1p(y_values)


def inverse_transform_target(y_values: np.ndarray, use_log_target: bool) -> np.ndarray:
    if not use_log_target:
        return y_values
    return np.expm1(y_values)


def fit_with_weights(model: object, X: pd.DataFrame, y: pd.Series, weights: np.ndarray) -> object:
    if isinstance(model, Pipeline):
        step_name = model.steps[-1][0]
        try:
            return model.fit(X, y, **{f"{step_name}__sample_weight": weights})
        except TypeError:
            return model.fit(X, y)
    try:
        return model.fit(X, y, sample_weight=weights)
    except TypeError:
        return model.fit(X, y)


def resolve_backend(preferred: str) -> str:
    if preferred == "lightgbm" and HAS_LGBM:
        return "lightgbm"
    if preferred == "xgboost" and HAS_XGB:
        return "xgboost"
    if HAS_LGBM:
        return "lightgbm"
    if HAS_XGB:
        return "xgboost"
    raise ImportError("Install lightgbm or xgboost to run the GBM model.")


def resolve_quantile_backend(preferred: str) -> str:
    if preferred == "lightgbm" and HAS_LGBM:
        return "lightgbm"
    return "sklearn"


def feature_engineering(
    df: pd.DataFrame,
    datetime_col: str,
    price_col: str,
    buy_col: str,
    sell_col: str,
    solar_col: str,
    weather_cols: list,
) -> tuple[pd.DataFrame, list]:
    required = [datetime_col, price_col, buy_col, sell_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df = df.sort_values(datetime_col).reset_index(drop=True)

    df["hour"] = df[datetime_col].dt.hour
    df["weekday"] = df[datetime_col].dt.weekday
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["price_lag_96"] = df[price_col].shift(96)
    df["price_lag_192"] = df[price_col].shift(192)
    # Shift by 1 to avoid using current price in rolling features.
    df["price_rolling_mean_96"] = df[price_col].shift(1).rolling(96).mean()
    df["price_rolling_std_96"] = df[price_col].shift(1).rolling(96).std()

    safe_sell = df[sell_col].replace(0, np.nan)
    df["demand_supply_ratio"] = df[buy_col] / (safe_sell + 1e-6)

    if solar_col in df.columns:
        df["solar_hour_interaction"] = df[solar_col] * df["hour_sin"]
    else:
        df["solar_hour_interaction"] = np.nan

    weather_features = [col for col in weather_cols if col in df.columns]

    feature_cols = [
        "hour",
        "weekday",
        "hour_sin",
        "hour_cos",
        "price_lag_96",
        "price_lag_192",
        "price_rolling_mean_96",
        "price_rolling_std_96",
        "demand_supply_ratio",
        "solar_hour_interaction",
    ]

    if buy_col in df.columns:
        feature_cols.append(buy_col)
    if sell_col in df.columns:
        feature_cols.append(sell_col)

    feature_cols.extend(weather_features)

    feature_cols = list(dict.fromkeys(feature_cols))
    if price_col in feature_cols:
        feature_cols.remove(price_col)

    df = df.dropna(subset=feature_cols + [price_col]).reset_index(drop=True)
    return df, feature_cols


def time_train_test_split(df: pd.DataFrame, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def build_huber_model() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("huber", HuberRegressor(max_iter=1000)),
        ]
    )


def build_gbm_model(backend: str, params: dict | None = None) -> object:
    params = params or {}
    if backend == "lightgbm":
        base = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "random_state": 42,
        }
        base.update(params)
        return lgb.LGBMRegressor(objective="regression", **base)
    if backend == "xgboost":
        base = {
            "n_estimators": 400,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "random_state": 42,
        }
        base.update(params)
        return xgb.XGBRegressor(objective="reg:squarederror", **base)
    raise ValueError(f"Unsupported backend: {backend}")


def build_quantile_model(backend: str, quantile: float) -> object:
    if backend == "lightgbm":
        return lgb.LGBMRegressor(
            objective="quantile",
            alpha=quantile,
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("quantile", QuantileRegressor(quantile=quantile, alpha=0.0)),
        ]
    )


def build_regime_classifier() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )



def compute_dynamic_labels(
    y_series: pd.Series,
    datetime_series: pd.Series | None = None,
    strategy: str = "global",
    q_med: float = 0.90,
    q_ext: float = 0.98,
    classes: int = 3,
    rolling_window_days: int = 30,
    rolling_min_periods: int | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    y_series = pd.Series(y_series.values, index=y_series.index)
    prices = y_series.values
    labels = np.zeros(len(prices), dtype=int)

    def estimate_rows_per_day(series: pd.Series | None) -> int:
        if series is None:
            return 1
        dt = pd.to_datetime(series)
        diffs = dt.sort_values().diff().dropna()
        if diffs.empty:
            return 1
        median = diffs.median()
        if pd.isna(median) or median <= pd.Timedelta(0):
            return 1
        rows = int(round(pd.Timedelta(days=1) / median))
        return max(1, rows)

    rows_per_day = estimate_rows_per_day(datetime_series)
    window_size = max(1, int(rolling_window_days * rows_per_day))
    min_periods = (
        rolling_min_periods
        if rolling_min_periods is not None
        else max(1, int(window_size * 0.25))
    )

    if strategy == "global":
        tmed = np.percentile(prices, q_med * 100)
        text = np.percentile(prices, q_ext * 100)
        thresh_med = pd.Series(tmed, index=y_series.index)
        thresh_ext = pd.Series(text, index=y_series.index)
    elif strategy == "daily":
        if datetime_series is None:
            raise ValueError("datetime_series is required for daily thresholds")
        dates = pd.to_datetime(datetime_series).dt.date
        df = pd.DataFrame({"price": prices, "date": dates}, index=y_series.index)
        thresh_med = df.groupby("date")["price"].transform(lambda s: s.quantile(q_med))
        thresh_ext = df.groupby("date")["price"].transform(lambda s: s.quantile(q_ext))
        tmed = thresh_med.values
        text = thresh_ext.values
    elif strategy == "rolling":
        roll = y_series.rolling(window=window_size, min_periods=min_periods)
        thresh_med = roll.quantile(q_med).bfill()
        thresh_ext = roll.quantile(q_ext).bfill()
        tmed = thresh_med.values
        text = thresh_ext.values
    elif strategy == "zscore":
        roll = y_series.rolling(window=window_size, min_periods=min_periods)
        mean_s = roll.mean().bfill()
        std_s = roll.std().bfill()
        thresh_med = mean_s + 1.28 * std_s
        thresh_ext = mean_s + 2.05 * std_s
        tmed = thresh_med.values
        text = thresh_ext.values
    else:
        raise ValueError(f"Unknown regime strategy: {strategy}")

    labels[prices > tmed] = 1
    if classes > 2:
        labels[prices > text] = 2

    return pd.Series(labels, index=y_series.index), thresh_med, thresh_ext



def blend_predictions(spike_prob: np.ndarray, normal_pred: np.ndarray, spike_pred: np.ndarray) -> np.ndarray:
    return (1.0 - spike_prob) * normal_pred + spike_prob * spike_pred


def compute_regime_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    spike_prob: np.ndarray,
    spike_threshold: float,
    prob_threshold: float,
) -> dict:
    threshold = np.asarray(spike_threshold)
    true_spike = (y_true > threshold).astype(int)
    pred_spike = (spike_prob > prob_threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_spike,
        pred_spike,
        average="binary",
        zero_division=0,
    )

    spike_rate = float(true_spike.mean())
    pred_spike_rate = float(pred_spike.mean())
    spike_prob_mean = float(np.mean(spike_prob))
    spike_prob_p90 = float(np.percentile(spike_prob, 90))
    spike_prob_p99 = float(np.percentile(spike_prob, 99))

    if true_spike.sum() == 0:
        mae_spike = np.nan
    else:
        mae_spike = float(mean_absolute_error(y_true[true_spike == 1], y_pred[true_spike == 1]))

    if true_spike.sum() == len(true_spike):
        mae_normal = np.nan
    else:
        mae_normal = float(mean_absolute_error(y_true[true_spike == 0], y_pred[true_spike == 0]))

    return {
        "spike_rate": spike_rate,
        "pred_spike_rate": pred_spike_rate,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mae_spike": mae_spike,
        "mae_normal": mae_normal,
        "spike_prob_mean": spike_prob_mean,
        "spike_prob_p90": spike_prob_p90,
        "spike_prob_p99": spike_prob_p99,
    }


def train_regime_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    datetime_series: pd.Series | None,
    backend: str,
    model_params: dict,
    use_log_target: bool,
    weight_quantile: float,
    weight_multiplier: float,
    regime_quantile: float,
    regime_extreme_quantile: float,
    min_spike_samples: int,
    regime_spike_weight: float,
    regime_strategy: str,
    regime_classes: int,
    rolling_window_days: int,
) -> tuple[Pipeline, object, object, object, pd.Series, pd.Series, bool]:
    spike_labels, thresh_med, thresh_ext = compute_dynamic_labels(
        y_train,
        datetime_series=datetime_series,
        strategy=regime_strategy,
        q_med=regime_quantile,
        q_ext=regime_extreme_quantile,
        classes=regime_classes,
        rolling_window_days=rolling_window_days,
    )
    
    classifier = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight='balanced')),
    ])
    classifier.fit(X_train, spike_labels)

    normal_mask = spike_labels == 0
    medium_mask = spike_labels == 1
    extreme_mask = spike_labels == 2

    normal_model = build_gbm_model(backend, model_params)
    medium_model = build_gbm_model(backend, model_params)
    extreme_model = build_gbm_model(backend, model_params)
    global_model = build_gbm_model(backend, model_params)

    def fit_subset(
        model: object,
        X_sub: pd.DataFrame,
        y_sub: pd.Series,
        weights_override: np.ndarray | None = None,
    ) -> None:
        if len(y_sub) == 0:
            return
        y_trans = pd.Series(
            transform_target(y_sub.values, use_log_target),
            index=y_sub.index,
        )
        if weights_override is None:
            weights = build_sample_weights_configured(
                y_sub.values,
                quantile=weight_quantile,
                high_weight=weight_multiplier,
            )
        else:
            weights = weights_override
        fit_with_weights(model, X_sub, y_trans, weights)

    global_weights = build_sample_weights_configured(
        y_train.values,
        quantile=weight_quantile,
        high_weight=weight_multiplier,
    )
    fit_subset(global_model, X_train, y_train, global_weights)

    if normal_mask.sum() < min_spike_samples:
        normal_model = global_model
    else:
        fit_subset(normal_model, X_train[normal_mask], y_train[normal_mask])

    spike_fallback = False
    if medium_mask.sum() < min_spike_samples:
        medium_model = normal_model
        spike_fallback = True
    else:
        med_weights = np.where(medium_mask, regime_spike_weight, 1.0)
        fit_subset(medium_model, X_train, y_train, med_weights)
        
    if extreme_mask.sum() < min_spike_samples:
        extreme_model = medium_model
    else:
        ext_weights = np.where(extreme_mask, regime_spike_weight * 2.0, 1.0)
        fit_subset(extreme_model, X_train, y_train, ext_weights)

    return (
        classifier,
        normal_model,
        medium_model,
        extreme_model,
        thresh_med,
        thresh_ext,
        spike_fallback,
    )


def predict_regime(
    X: pd.DataFrame,
    classifier: Pipeline,
    normal_model: object,
    medium_model: object,
    extreme_model: object,
    prob_threshold: float,
    use_log_target: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs = classifier.predict_proba(X)
    
    pred_normal = inverse_transform_target(normal_model.predict(X), use_log_target)
    pred_medium = inverse_transform_target(medium_model.predict(X), use_log_target)
    pred_extreme = inverse_transform_target(extreme_model.predict(X), use_log_target)
    
    preds = np.zeros_like(pred_normal)
    if probs.shape[1] == 1:
        preds = pred_normal
        spike_prob = np.zeros_like(pred_normal)
    elif probs.shape[1] == 2:
        spike_prob = probs[:, 1]
        preds = (1.0 - spike_prob) * pred_normal + spike_prob * pred_medium
    else:
        spike_prob = probs[:, 1] + probs[:, 2] # probability of any spike
        preds = probs[:, 0] * pred_normal + probs[:, 1] * pred_medium + probs[:, 2] * pred_extreme
        
    use_spike = spike_prob > prob_threshold
    return preds, spike_prob, use_spike


def time_series_cv_metrics(
    model: object,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    model_name: str,
    use_log_target: bool,
    weight_quantile: float,
    weight_multiplier: float,
    debug_fold: int | None = None,
) -> pd.DataFrame:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        model_clone = clone(model)
        y_train_raw = y.iloc[train_idx]
        y_val_raw = y.iloc[val_idx]
        weights = build_sample_weights_configured(
            y_train_raw.values,
            quantile=weight_quantile,
            high_weight=weight_multiplier,
        )
        y_train_trans = pd.Series(
            transform_target(y_train_raw.values, use_log_target),
            index=y_train_raw.index,
        )
        fit_with_weights(model_clone, X.iloc[train_idx], y_train_trans, weights)
        preds_trans = model_clone.predict(X.iloc[val_idx])
        preds = inverse_transform_target(preds_trans, use_log_target)
        metrics = evaluate_predictions(y_val_raw.values, preds)
        metrics["fold"] = fold
        metrics["model"] = model_name
        rows.append(metrics)

        if debug_fold is not None and fold == debug_fold:
            print("\nFold debug:")
            print(y_train_raw.describe())
            print("Weights summary:")
            print(pd.Series(weights).describe())
    return pd.DataFrame(rows)


def time_series_cv_regime_metrics(
    X: pd.DataFrame,
    y: pd.Series,
    timestamps: pd.Series,
    backend: str,
    model_params: dict,
    n_splits: int,
    use_log_target: bool,
    weight_quantile: float,
    weight_multiplier: float,
    regime_quantile: float,
    regime_extreme_quantile: float,
    regime_prob_threshold: float,
    regime_min_samples: int,
    regime_spike_weight: float,
    regime_strategy: str,
    regime_classes: int,
    rolling_window_days: int,
    debug_fold: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    diag_rows = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        classifier, normal_model, medium_model, extreme_model, thresh_med, thresh_ext, spike_fallback = train_regime_models(
            X_train,
            y_train,
            timestamps.iloc[train_idx],
            backend,
            model_params,
            use_log_target,
            weight_quantile,
            weight_multiplier,
            regime_quantile,
            regime_extreme_quantile,
            regime_min_samples,
            regime_spike_weight,
            regime_strategy,
            regime_classes,
            rolling_window_days,
        )

        preds, spike_prob, use_spike = predict_regime(
            X_val,
            classifier,
            normal_model,
            medium_model,
            extreme_model,
            regime_prob_threshold,
            use_log_target,
        )
        metrics = evaluate_predictions(y_val.values, preds)
        metrics["fold"] = fold
        metrics["model"] = "Regime"
        rows.append(metrics)

        _, thresh_med_val, _ = compute_dynamic_labels(
            y_val,
            datetime_series=timestamps.iloc[val_idx],
            strategy=regime_strategy,
            q_med=regime_quantile,
            q_ext=regime_extreme_quantile,
            classes=regime_classes,
            rolling_window_days=rolling_window_days,
        )
        diag = compute_regime_diagnostics(
            y_val.values,
            preds,
            spike_prob,
            thresh_med_val.values,
            regime_prob_threshold,
        )
        diag["fold"] = fold
        diag["spike_fallback"] = spike_fallback
        diag_rows.append(diag)

        if debug_fold is not None and fold == debug_fold:
            print("\nRegime fold debug:")
            print(y_train.describe())
            print("Spike prob summary:")
            print(pd.Series(spike_prob).describe())
            print("Spike model usage:", int(use_spike.sum()))

    return pd.DataFrame(rows), pd.DataFrame(diag_rows)


def tune_gbm_model(
    backend: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    use_log_target: bool,
    weight_quantile: float,
    weight_multiplier: float,
) -> dict:
    if backend == "lightgbm":
        grid = {
            "n_estimators": [200, 400],
            "learning_rate": [0.05, 0.1],
            "num_leaves": [31, 63],
        }
    else:
        grid = {
            "n_estimators": [200, 400],
            "learning_rate": [0.05, 0.1],
            "max_depth": [4, 6],
        }

    best_params = {}
    best_score = float("inf")

    for params in ParameterGrid(grid):
        model = build_gbm_model(backend, params)
        cv_df = time_series_cv_metrics(
            model,
            X,
            y,
            n_splits,
            "GBM",
            use_log_target,
            weight_quantile,
            weight_multiplier,
            debug_fold=None,
        )
        mae_mean = cv_df["mae"].mean()
        if mae_mean < best_score:
            best_score = mae_mean
            best_params = params

    return best_params


def train_quantile_models(
    backend: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    quantiles: list,
    use_log_target: bool,
    weight_quantile: float,
    weight_multiplier: float,
) -> dict:
    models = {}
    weights = build_sample_weights_configured(
        y_train.values,
        quantile=weight_quantile,
        high_weight=weight_multiplier,
    )
    y_train_trans = pd.Series(
        transform_target(y_train.values, use_log_target),
        index=y_train.index,
    )
    for q in quantiles:
        model = build_quantile_model(backend, q)
        fit_with_weights(model, X_train, y_train_trans, weights)
        models[q] = model
    return models


def train_spike_hybrid(
    X_train: pd.DataFrame,
    train_df: pd.DataFrame,
    X_test: pd.DataFrame,
    base_preds: np.ndarray,
    price_col: str,
    threshold: float,
    adjustment: float,
) -> tuple[np.ndarray, Pipeline]:
    spike_label = (train_df[price_col] > train_df["price_lag_96"] + threshold).astype(int)

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=1000)),
        ]
    )
    clf.fit(X_train, spike_label)
    spike_prob = clf.predict_proba(X_test)[:, 1]

    hybrid_preds = base_preds * (1 + spike_prob * adjustment)
    return hybrid_preds, clf


def plot_results(
    output_dir: Path,
    test_times: pd.Series,
    y_true: np.ndarray,
    preds: dict,
    p50: np.ndarray | None,
    p90: np.ndarray | None,
    plot_points: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    n = min(plot_points, len(y_true))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(test_times.iloc[:n], y_true[:n], label="Actual", color="black", linewidth=2)
    for name, series in preds.items():
        ax.plot(test_times.iloc[:n], series[:n], label=name)
    ax.set_title("Actual vs Predicted")
    ax.set_xlabel("Time")
    ax.set_ylabel("Price")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_pred.png")
    plt.close(fig)

    if "GBM" in preds:
        resid = y_true - preds["GBM"]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(preds["GBM"], resid, alpha=0.3, s=12)
        ax.axhline(0, linestyle="--", color="black")
        ax.set_title("Residuals vs Prediction (GBM)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual")
        fig.tight_layout()
        fig.savefig(output_dir / "residuals.png")
        plt.close(fig)

    if p50 is not None and p90 is not None:
        lower = np.minimum(p50, p90)
        upper = np.maximum(p50, p90)
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(test_times.iloc[:n], y_true[:n], label="Actual", color="black", linewidth=2)
        ax.plot(test_times.iloc[:n], p50[:n], label="P50", linestyle="--")
        ax.fill_between(test_times.iloc[:n], lower[:n], upper[:n], alpha=0.2, label="P50-P90")
        ax.set_title("Quantile Bands")
        ax.set_xlabel("Time")
        ax.set_ylabel("Price")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(output_dir / "quantile_bands.png")
        plt.close(fig)


def run_regime_strategy_comparison(
    output_dir: Path,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_times: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_times: pd.Series,
    backend: str,
    model_params: dict,
    use_log_target: bool,
    weight_quantile: float,
    weight_multiplier: float,
    regime_quantile: float,
    regime_extreme_quantile: float,
    regime_min_samples: int,
    regime_spike_weight: float,
    regime_classes: int,
    rolling_window_days: int,
) -> pd.DataFrame:
    strategies = ["global", "rolling", "daily", "zscore"]
    label_names = ["Normal", "Spike"] if regime_classes == 2 else ["Normal", "Medium", "Extreme"]
    rows = []

    for strategy in strategies:
        (
            clf,
            normal_model,
            medium_model,
            extreme_model,
            _,
            _,
            fallback,
        ) = train_regime_models(
            X_train,
            y_train,
            train_times,
            backend,
            model_params,
            use_log_target,
            weight_quantile,
            weight_multiplier,
            regime_quantile,
            regime_extreme_quantile,
            regime_min_samples,
            regime_spike_weight,
            strategy,
            regime_classes,
            rolling_window_days,
        )
        preds, spike_prob, _ = predict_regime(
            X_test,
            clf,
            normal_model,
            medium_model,
            extreme_model,
            prob_threshold=0.0,
            use_log_target=use_log_target,
        )
        true_labels, thresh_med, thresh_ext = compute_dynamic_labels(
            y_test,
            datetime_series=test_times,
            strategy=strategy,
            q_med=regime_quantile,
            q_ext=regime_extreme_quantile,
            classes=regime_classes,
            rolling_window_days=rolling_window_days,
        )
        pred_labels = clf.predict(X_test)

        metrics = evaluate_predictions(y_test.values, preds)
        metrics.update(
            {
                "strategy": strategy,
                "spike_rate": float((true_labels.values > 0).mean()),
                "pred_spike_rate": float((pred_labels > 0).mean()),
                "extreme_rate": float((true_labels.values == 2).mean())
                if regime_classes > 2
                else 0.0,
                "pred_extreme_rate": float((pred_labels == 2).mean())
                if regime_classes > 2
                else 0.0,
                "spike_prob_mean": float(np.mean(spike_prob)),
                "spike_fallback": bool(fallback),
            }
        )
        rows.append(metrics)

        strat_dir = output_dir / f"regime_strategy_{strategy}"
        plot_regime_confusion_matrix(
            strat_dir,
            true_labels.values,
            pred_labels,
            label_names=label_names,
            filename="confusion_matrix.png",
        )
        plot_regime_distribution_over_time(
            strat_dir,
            test_times,
            true_labels.values,
            label_names=label_names,
            filename="distribution_over_time.png",
        )
        plot_spike_timeline(
            strat_dir,
            test_times,
            y_test.values,
            true_labels.values,
            thresh_med.values,
            thresh_ext.values,
            filename="spike_timeline_true.png",
        )
        plot_spike_timeline(
            strat_dir,
            test_times,
            y_test.values,
            pred_labels,
            thresh_med.values,
            thresh_ext.values,
            filename="spike_timeline_pred.png",
        )

    return pd.DataFrame(rows)


def run_pipeline(config: Config) -> None:
    df = pd.read_csv(config.input_csv)
    df, feature_cols = feature_engineering(
        df,
        datetime_col=config.datetime_col,
        price_col=config.price_col,
        buy_col=config.buy_col,
        sell_col=config.sell_col,
        solar_col=config.solar_col,
        weather_cols=config.weather_cols,
    )

    train_df, test_df = time_train_test_split(df, config.test_size)

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train = train_df[feature_cols]
    y_train = train_df[config.price_col]
    X_test = test_df[feature_cols]
    y_test = test_df[config.price_col]

    huber_model = build_huber_model()
    cv_huber = time_series_cv_metrics(
        huber_model,
        X_train,
        y_train,
        config.n_splits,
        "Huber",
        config.use_log_target,
        config.weight_quantile,
        config.weight_multiplier,
        config.debug_fold,
    )

    gbm_backend = resolve_backend(config.gbm_backend)
    quantile_backend = resolve_quantile_backend(config.quantile_backend)
    gbm_params = (
        tune_gbm_model(
            gbm_backend,
            X_train,
            y_train,
            config.n_splits,
            config.use_log_target,
            config.weight_quantile,
            config.weight_multiplier,
        )
        if config.tune_gbm
        else {}
    )
    gbm_model = build_gbm_model(gbm_backend, gbm_params)
    gbm_model_unweighted = build_gbm_model(gbm_backend, gbm_params)
    cv_gbm = time_series_cv_metrics(
        gbm_model,
        X_train,
        y_train,
        config.n_splits,
        "GBM",
        config.use_log_target,
        config.weight_quantile,
        config.weight_multiplier,
        config.debug_fold,
    )

    cv_p50 = time_series_cv_metrics(
        build_quantile_model(quantile_backend, 0.5),
        X_train,
        y_train,
        config.n_splits,
        "P50",
        config.use_log_target,
        config.weight_quantile,
        config.weight_multiplier,
        config.debug_fold,
    )

    cv_regime, regime_diag_cv = time_series_cv_regime_metrics(
        X_train,
        y_train,
        train_df[config.datetime_col],
        gbm_backend,
        gbm_params,
        config.n_splits,
        config.use_log_target,
        config.weight_quantile,
        config.weight_multiplier,
        config.regime_quantile,
        config.regime_extreme_quantile,
        config.regime_prob_threshold,
        config.regime_min_samples,
        config.regime_spike_weight,
        config.regime_strategy,
        config.regime_classes,
        config.rolling_window_days,
        config.debug_fold,
    )

    weights = build_sample_weights_configured(
        y_train.values,
        quantile=config.weight_quantile,
        high_weight=config.weight_multiplier,
    )
    y_train_trans = pd.Series(
        transform_target(y_train.values, config.use_log_target),
        index=y_train.index,
    )
    fit_with_weights(huber_model, X_train, y_train_trans, weights)
    fit_with_weights(gbm_model, X_train, y_train_trans, weights)
    gbm_model_unweighted.fit(X_train, y_train_trans)

    preds_huber = inverse_transform_target(huber_model.predict(X_test), config.use_log_target)
    preds_gbm = inverse_transform_target(gbm_model.predict(X_test), config.use_log_target)
    preds_gbm_unweighted = inverse_transform_target(
        gbm_model_unweighted.predict(X_test),
        config.use_log_target,
    )

    preds = {
        "Huber": preds_huber,
        "GBM": preds_gbm,
        "GBM_Unweighted": preds_gbm_unweighted,
    }

    hybrid_preds = None
    if config.enable_spike_hybrid:
        hybrid_preds, _ = train_spike_hybrid(
            X_train,
            train_df,
            X_test,
            preds_gbm,
            config.price_col,
            config.spike_threshold,
            config.spike_adjustment,
        )
        preds["Hybrid"] = hybrid_preds

    (
        classifier,
        normal_model,
        medium_model,
        extreme_model,
        _,
        _,
        regime_fallback,
    ) = train_regime_models(
        X_train,
        y_train,
        train_df[config.datetime_col],
        gbm_backend,
        gbm_params,
        config.use_log_target,
        config.weight_quantile,
        config.weight_multiplier,
        config.regime_quantile,
        config.regime_extreme_quantile,
        config.regime_min_samples,
        config.regime_spike_weight,
        config.regime_strategy,
        config.regime_classes,
        config.rolling_window_days,
    )
    regime_preds, regime_prob, regime_use_spike = predict_regime(
        X_test,
        classifier,
        normal_model,
        medium_model,
        extreme_model,
        config.regime_prob_threshold,
        config.use_log_target,
    )
    preds["Regime"] = regime_preds
    pred_normal = inverse_transform_target(normal_model.predict(X_test), config.use_log_target)
    pred_medium = inverse_transform_target(medium_model.predict(X_test), config.use_log_target)
    pred_extreme = inverse_transform_target(extreme_model.predict(X_test), config.use_log_target)
    regime_label_pred = classifier.predict(X_test)
    regime_hard_preds = np.select(
        [regime_label_pred == 0, regime_label_pred == 1, regime_label_pred == 2],
        [pred_normal, pred_medium, pred_extreme],
        default=pred_normal,
    )
    preds["Regime_Hard"] = regime_hard_preds
    regime_label_true, regime_thresh_med, regime_thresh_ext = compute_dynamic_labels(
        y_test,
        datetime_series=test_df[config.datetime_col],
        strategy=config.regime_strategy,
        q_med=config.regime_quantile,
        q_ext=config.regime_extreme_quantile,
        classes=config.regime_classes,
        rolling_window_days=config.rolling_window_days,
    )
    regime_holdout_diag = compute_regime_diagnostics(
        y_test.values,
        regime_preds,
        regime_prob,
        regime_thresh_med.values,
        config.regime_prob_threshold,
    )
    label_names = ["Normal", "Spike"] if config.regime_classes == 2 else ["Normal", "Medium", "Extreme"]
    plot_regime_confusion_matrix(
        output_dir,
        regime_label_true.values,
        regime_label_pred,
        label_names=label_names,
        filename=f"regime_confusion_matrix_{config.regime_strategy}.png",
    )
    plot_regime_distribution_over_time(
        output_dir,
        test_df[config.datetime_col],
        regime_label_true.values,
        label_names=label_names,
        filename=f"regime_distribution_{config.regime_strategy}.png",
    )
    plot_spike_timeline(
        output_dir,
        test_df[config.datetime_col],
        y_test.values,
        regime_label_true.values,
        regime_thresh_med.values,
        regime_thresh_ext.values,
        filename=f"spike_timeline_true_{config.regime_strategy}.png",
    )
    plot_spike_timeline(
        output_dir,
        test_df[config.datetime_col],
        y_test.values,
        regime_label_pred,
        regime_thresh_med.values,
        regime_thresh_ext.values,
        filename=f"spike_timeline_pred_{config.regime_strategy}.png",
    )

    quantile_models = train_quantile_models(
        quantile_backend,
        X_train,
        y_train,
        [0.5, 0.9],
        config.use_log_target,
        config.weight_quantile,
        config.weight_multiplier,
    )
    p50 = inverse_transform_target(quantile_models[0.5].predict(X_test), config.use_log_target)
    p90 = inverse_transform_target(quantile_models[0.9].predict(X_test), config.use_log_target)
    preds["P50"] = p50

    holdout_rows = []
    for name, series in preds.items():
        metrics = evaluate_predictions(y_test.values, series)
        metrics["model"] = name
        metrics["dataset"] = "holdout"
        holdout_rows.append(metrics)

    cv_summary = []
    for name, cv_df in [("Huber", cv_huber), ("GBM", cv_gbm), ("P50", cv_p50), ("Regime", cv_regime)]:
        cv_summary.append(
            {
                "model": name,
                "dataset": "cv_mean",
                "mae": cv_df["mae"].mean(),
                "r2": cv_df["r2"].mean(),
                "smape": cv_df["smape"].mean(),
                "mae_std": cv_df["mae"].std(),
                "r2_std": cv_df["r2"].std(),
                "smape_std": cv_df["smape"].std(),
            }
        )

    comparison_table = pd.DataFrame(cv_summary + holdout_rows)

    cv_huber.to_csv(output_dir / "cv_metrics_huber.csv", index=False)
    cv_gbm.to_csv(output_dir / "cv_metrics_gbm.csv", index=False)
    cv_p50.to_csv(output_dir / "cv_metrics_p50.csv", index=False)
    cv_regime.to_csv(output_dir / "cv_metrics_regime.csv", index=False)
    comparison_table.to_csv(output_dir / "comparison_table.csv", index=False)
    if regime_diag_cv is not None:
        regime_diag_cv.to_csv(output_dir / "regime_diagnostics_cv.csv", index=False)
    pd.DataFrame([regime_holdout_diag]).to_csv(
        output_dir / "regime_diagnostics_holdout.csv",
        index=False,
    )

    # Bucketed evaluation on holdout
    q90 = float(np.percentile(y_test.values, 90))
    q95 = float(np.percentile(y_test.values, 95))
    bucket_rows = []
    for name, series in preds.items():
        rows = evaluate_price_buckets(y_test.values, series, q90, q95)
        for row in rows:
            row["model"] = name
            row["dataset"] = "holdout"
            bucket_rows.append(row)
    pd.DataFrame(bucket_rows).to_csv(output_dir / "price_bucket_metrics.csv", index=False)

    # Regime threshold sweep on holdout
    sweep_rows = []
    sweep_diag_rows = []
    for rq in [0.85, 0.9, 0.95]:
        (
            clf_s,
            norm_s,
            med_s,
            ext_s,
            thresh_med_s,
            _,
            fallback_s,
        ) = train_regime_models(
            X_train,
            y_train,
            train_df[config.datetime_col],
            gbm_backend,
            gbm_params,
            config.use_log_target,
            config.weight_quantile,
            config.weight_multiplier,
            rq,
            config.regime_extreme_quantile,
            config.regime_min_samples,
            config.regime_spike_weight,
            config.regime_strategy,
            config.regime_classes,
            config.rolling_window_days,
        )
        preds_s, prob_s, _ = predict_regime(
            X_test,
            clf_s,
            norm_s,
            med_s,
            ext_s,
            config.regime_prob_threshold,
            config.use_log_target,
        )
        metrics = evaluate_predictions(y_test.values, preds_s)
        metrics.update(
            {
                "regime_quantile": rq,
                "regime_strategy": config.regime_strategy,
                "model": "Regime_Soft",
            }
        )
        sweep_rows.append(metrics)
        # compute thresholds aligned to the holdout (test) period before diagnostics
        _, thresh_med_test, thresh_ext_test = compute_dynamic_labels(
            y_test,
            datetime_series=test_df[config.datetime_col],
            strategy=config.regime_strategy,
            q_med=rq,
            q_ext=config.regime_extreme_quantile,
            classes=config.regime_classes,
            rolling_window_days=config.rolling_window_days,
        )
        diag = compute_regime_diagnostics(
            y_test.values,
            preds_s,
            prob_s,
            thresh_med_test.values,
            config.regime_prob_threshold,
        )
        diag.update(
            {
                "regime_quantile": rq,
                "regime_strategy": config.regime_strategy,
                "spike_fallback": fallback_s,
            }
        )
        sweep_diag_rows.append(diag)
    pd.DataFrame(sweep_rows).to_csv(output_dir / "regime_threshold_sweep.csv", index=False)
    pd.DataFrame(sweep_diag_rows).to_csv(
        output_dir / "regime_threshold_sweep_diagnostics.csv",
        index=False,
    )

    pred_df = pd.DataFrame(
        {
            config.datetime_col: test_df[config.datetime_col].values,
            "actual": y_test.values,
            "pred_huber": preds_huber,
            "pred_gbm": preds_gbm,
            "pred_gbm_unweighted": preds_gbm_unweighted,
            "pred_p50": p50,
            "pred_p90": p90,
            "pred_regime": regime_preds,
            "pred_regime_hard": regime_hard_preds,
            "regime_spike_prob": regime_prob,
            "regime_use_spike": regime_use_spike.astype(int),
            "regime_label_true": regime_label_true.values,
            "regime_label_pred": regime_label_pred,
            "regime_threshold_med": regime_thresh_med.values,
            "regime_threshold_ext": regime_thresh_ext.values,
        }
    )
    if hybrid_preds is not None:
        pred_df["pred_hybrid"] = hybrid_preds

    pred_df.to_csv(output_dir / "predictions.csv", index=False)

    model_cols = [
        "pred_huber",
        "pred_gbm",
        "pred_gbm_unweighted",
        "pred_p50",
        "pred_p90",
        "pred_regime",
        "pred_regime_hard",
    ]
    if hybrid_preds is not None:
        model_cols.append("pred_hybrid")

    pricing_rows = []
    for name, series in preds.items():
        metrics = evaluate_predictions(y_test.values, series)
        pricing_rows.append(
            {
                "model": name,
                "mae": metrics["mae"],
                "smape": metrics["smape"],
                "cost_weighted_error": cost_weighted_mae(y_test.values, series),
                "spike_weighted_penalty": spike_weighted_penalty(
                    y_test.values,
                    series,
                    spike_quantile=0.9,
                    spike_multiplier=config.spike_penalty_multiplier,
                ),
                "underprediction_penalty": underprediction_penalty(
                    y_test.values,
                    series,
                    spike_quantile=0.9,
                    underprediction_multiplier=config.underprediction_multiplier,
                ),
            }
        )
    pricing_df = pd.DataFrame(pricing_rows)
    pricing_df[["model", "mae", "smape", "cost_weighted_error"]].to_csv(
        output_dir / "pricing_comparison_table.csv",
        index=False,
    )
    pricing_df.to_csv(output_dir / "pricing_metrics.csv", index=False)

    daily_cost_df = compute_daily_procurement_costs(
        pred_df,
        config.datetime_col,
        "actual",
        model_cols,
    )
    daily_cost_df.to_csv(output_dir / "daily_procurement_cost.csv", index=False)
    plot_cumulative_monetary_error(output_dir, daily_cost_df)

    daily_agg_df = compute_daily_aggregate_errors(
        pred_df,
        config.datetime_col,
        "actual",
        model_cols,
    )
    daily_agg_df.to_csv(output_dir / "daily_aggregate_errors.csv", index=False)
    daily_agg_summary = summarize_daily_aggregate_errors(daily_agg_df)
    daily_agg_summary.to_csv(output_dir / "daily_aggregate_summary.csv", index=False)
    plot_daily_totals(output_dir, daily_agg_df)

    model_to_col = {
        "Huber": "pred_huber",
        "GBM": "pred_gbm",
        "GBM_Unweighted": "pred_gbm_unweighted",
        "P50": "pred_p50",
        "Regime": "pred_regime",
        "Regime_Hard": "pred_regime_hard",
    }
    if hybrid_preds is not None:
        model_to_col["Hybrid"] = "pred_hybrid"

    daily_compare_rows = []
    for name, series in preds.items():
        metrics = evaluate_predictions(y_test.values, series)
        model_col = model_to_col.get(name)
        daily_error = np.nan
        if model_col is not None:
            match = daily_agg_summary.loc[daily_agg_summary["model"] == model_col, "mean_daily_aggregate_error"]
            if not match.empty:
                daily_error = float(match.iloc[0])
        daily_compare_rows.append(
            {
                "model": name,
                "mae": metrics["mae"],
                "smape": metrics["smape"],
                "daily_aggregate_error": daily_error,
            }
        )
    pd.DataFrame(daily_compare_rows).to_csv(
        output_dir / "daily_aggregate_comparison_table.csv",
        index=False,
    )

    # Calibration output
    true_spike = (regime_label_true.values > 0).astype(int)
    calib_df = build_calibration_table(regime_prob, true_spike, config.calibration_bins)
    calib_df.to_csv(output_dir / "calibration_curve.csv", index=False)
    plot_calibration_curve(output_dir, calib_df)

    # Rolling-window evaluation
    rolling_df = compute_rolling_metrics(
        pred_df,
        config.datetime_col,
        model_cols,
        config.rolling_window_days,
        config.rolling_step_days,
    )
    rolling_df.to_csv(output_dir / "rolling_metrics.csv", index=False)

    if config.compare_regime_strategies:
        comparison_df = run_regime_strategy_comparison(
            output_dir,
            X_train,
            y_train,
            train_df[config.datetime_col],
            X_test,
            y_test,
            test_df[config.datetime_col],
            gbm_backend,
            gbm_params,
            config.use_log_target,
            config.weight_quantile,
            config.weight_multiplier,
            config.regime_quantile,
            config.regime_extreme_quantile,
            config.regime_min_samples,
            config.regime_spike_weight,
            config.regime_classes,
            config.rolling_window_days,
        )
        comparison_df.to_csv(output_dir / "regime_strategy_comparison.csv", index=False)

    # Feature importances
    # Robustly get the fitted classifier inside the pipeline (support different step names)
    clf = None
    for step_name in ("logreg", "clf", "model"):
        if step_name in classifier.named_steps:
            clf = classifier.named_steps[step_name]
            break
    if clf is None:
        # fallback to last step in pipeline
        clf = classifier.steps[-1][1]

    # Extract coefficients if available, otherwise create an empty table
    coef = getattr(clf, "coef_", None)
    if coef is None:
        clf_imp = pd.DataFrame({"feature": feature_cols})
        clf_imp["abs_mean_coef"] = 0.0
    else:
        coef = np.atleast_2d(coef)
        clf_imp = pd.DataFrame({"feature": feature_cols})
        for idx in range(coef.shape[0]):
            clf_imp[f"class_{idx}_coef"] = coef[idx]
        clf_imp["abs_mean_coef"] = np.mean(np.abs(coef), axis=0)
        clf_imp = clf_imp.sort_values("abs_mean_coef", ascending=False)
    clf_imp.to_csv(output_dir / "feature_importance_regime_classifier.csv", index=False)

    for name, model in [
        ("normal", normal_model),
        ("medium", medium_model),
        ("extreme", extreme_model),
    ]:
        if hasattr(model, "feature_importances_"):
            pd.DataFrame(
                {
                    "feature": feature_cols,
                    "importance": model.feature_importances_,
                }
            ).sort_values("importance", ascending=False).to_csv(
                output_dir / f"feature_importance_regime_{name}_model.csv",
                index=False,
            )

    plot_results(
        output_dir,
        test_df[config.datetime_col],
        y_test.values,
        preds,
        p50,
        p90,
        config.plot_points,
    )

    print("Saved outputs to:", output_dir)
    print(comparison_table)
    print("Regime spike usage:", int(regime_use_spike.sum()))
    print("Regime spike fallback:", bool(regime_fallback))
    print("Regime holdout diagnostics:", regime_holdout_diag)


if __name__ == "__main__":
    run_pipeline(parse_args())
