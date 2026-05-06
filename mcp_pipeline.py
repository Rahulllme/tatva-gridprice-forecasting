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
    regime_prob_threshold: float
    regime_min_samples: int
    regime_spike_weight: float
    rolling_windows: list[int]
    rolling_step: int | None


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
    parser.add_argument("--regime-prob-threshold", type=float, default=0.3)
    parser.add_argument("--regime-min-samples", type=int, default=50)
    parser.add_argument("--regime-spike-weight", type=float, default=5.0)
    parser.add_argument("--rolling-windows", default="672,2880")
    parser.add_argument("--rolling-step", type=int, default=None)

    args = parser.parse_args()

    weather_cols = [c.strip() for c in args.weather_cols.split(",") if c.strip()]
    rolling_windows = [int(x) for x in args.rolling_windows.split(",") if x.strip()]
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
        regime_prob_threshold=args.regime_prob_threshold,
        regime_min_samples=args.regime_min_samples,
        regime_spike_weight=args.regime_spike_weight,
        rolling_windows=rolling_windows,
        rolling_step=args.rolling_step,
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


def compute_spike_labels(y_values: np.ndarray, quantile: float) -> tuple[float, np.ndarray]:
    threshold = np.percentile(y_values, quantile * 100.0)
    return threshold, (y_values > threshold).astype(int)


def blend_predictions(spike_prob: np.ndarray, normal_pred: np.ndarray, spike_pred: np.ndarray) -> np.ndarray:
    return (1.0 - spike_prob) * normal_pred + spike_prob * spike_pred


def compute_spike_segments(y_values: np.ndarray) -> dict:
    top_10_threshold = np.percentile(y_values, 90)
    top_5_threshold = np.percentile(y_values, 95)
    return {
        "top_10": (y_values >= top_10_threshold, top_10_threshold),
        "top_5": (y_values >= top_5_threshold, top_5_threshold),
        "normal": (y_values < top_10_threshold, top_10_threshold),
    }


def compute_segment_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> list[dict]:
    segments = compute_spike_segments(y_true)
    rows = []
    for label, (mask, threshold) in segments.items():
        if mask.sum() == 0:
            rows.append(
                {
                    "model": model_name,
                    "segment": label,
                    "count": 0,
                    "threshold": float(threshold),
                    "mae": np.nan,
                    "r2": np.nan,
                    "smape": np.nan,
                }
            )
            continue
        metrics = evaluate_predictions(y_true[mask], y_pred[mask])
        rows.append(
            {
                "model": model_name,
                "segment": label,
                "count": int(mask.sum()),
                "threshold": float(threshold),
                **metrics,
            }
        )
    return rows


def compute_calibration_curve(
    spike_prob: np.ndarray,
    y_true: np.ndarray,
    spike_threshold: float,
    n_bins: int = 10,
) -> pd.DataFrame:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    true_spike = (y_true > spike_threshold).astype(int)
    rows = []
    for idx in range(n_bins):
        left = bins[idx]
        right = bins[idx + 1]
        mask = (spike_prob >= left) & (spike_prob < right)
        if mask.sum() == 0:
            rows.append(
                {
                    "bin_left": float(left),
                    "bin_right": float(right),
                    "mean_prob": np.nan,
                    "actual_rate": np.nan,
                    "count": 0,
                }
            )
            continue
        rows.append(
            {
                "bin_left": float(left),
                "bin_right": float(right),
                "mean_prob": float(np.mean(spike_prob[mask])),
                "actual_rate": float(np.mean(true_spike[mask])),
                "count": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)


def plot_calibration_curve(calibration_df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal")
    plt.plot(calibration_df["mean_prob"], calibration_df["actual_rate"], marker="o")
    plt.xlabel("Predicted spike probability")
    plt.ylabel("Actual spike rate")
    plt.title("Spike Probability Calibration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def rolling_window_metrics(
    times: pd.Series,
    y_true: np.ndarray,
    preds_dict: dict,
    window_sizes: list[int],
    step_size: int | None = None,
) -> pd.DataFrame:
    rows = []
    n = len(y_true)
    for window in window_sizes:
        if window <= 0:
            continue
        step = window if step_size is None else step_size
        for start in range(0, n - window + 1, step):
            end = start + window
            window_times = times.iloc[start:end]
            for model_name, preds in preds_dict.items():
                metrics = evaluate_predictions(y_true[start:end], preds[start:end])
                rows.append(
                    {
                        "model": model_name,
                        "window": int(window),
                        "start_time": window_times.iloc[0],
                        "end_time": window_times.iloc[-1],
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def extract_logreg_importance(classifier: Pipeline, feature_cols: list) -> pd.DataFrame:
    model = classifier.steps[-1][1]
    coef = model.coef_.ravel()
    return pd.DataFrame(
        {
            "feature": feature_cols,
            "coefficient": coef,
            "importance": np.abs(coef),
        }
    ).sort_values("importance", ascending=False)


def extract_lgb_importance(model: object, feature_cols: list) -> pd.DataFrame | None:
    if model is None:
        return None
    if hasattr(model, "feature_importances_"):
        return pd.DataFrame(
            {
                "feature": feature_cols,
                "importance": model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
    return None


def compute_regime_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    spike_prob: np.ndarray,
    spike_threshold: float,
    prob_threshold: float,
) -> dict:
    true_spike = (y_true > spike_threshold).astype(int)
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
    spike_prob_p50 = float(np.percentile(spike_prob, 50))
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
        "spike_prob_p50": spike_prob_p50,
        "spike_prob_p90": spike_prob_p90,
        "spike_prob_p99": spike_prob_p99,
    }


def train_regime_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    backend: str,
    model_params: dict,
    use_log_target: bool,
    weight_quantile: float,
    weight_multiplier: float,
    regime_quantile: float,
    min_spike_samples: int,
    regime_spike_weight: float,
) -> tuple[Pipeline, object, object, float, bool]:
    threshold, spike_labels = compute_spike_labels(y_train.values, regime_quantile)
    classifier = build_regime_classifier()
    classifier.fit(X_train, spike_labels)

    normal_mask = spike_labels == 0
    spike_mask = spike_labels == 1

    normal_model = build_gbm_model(backend, model_params)
    spike_model = build_gbm_model(backend, model_params)
    global_model = build_gbm_model(backend, model_params)

    def fit_subset(
        model: object,
        X_sub: pd.DataFrame,
        y_sub: pd.Series,
        weights_override: np.ndarray | None = None,
    ) -> None:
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

    if normal_mask.sum() == 0:
        normal_model = global_model
    else:
        fit_subset(normal_model, X_train[normal_mask], y_train[normal_mask])

    spike_fallback = False
    if spike_mask.sum() < min_spike_samples:
        normal_model = global_model
        spike_model = global_model
        spike_fallback = True
    else:
        spike_weights = np.where(spike_labels == 1, regime_spike_weight, 1.0)
        fit_subset(spike_model, X_train, y_train, spike_weights)

    return classifier, normal_model, spike_model, threshold, spike_fallback


def predict_regime(
    X: pd.DataFrame,
    classifier: Pipeline,
    normal_model: object,
    spike_model: object,
    prob_threshold: float,
    use_log_target: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_blend, _, spike_prob, use_spike, _, _ = predict_regime_components(
        X,
        classifier,
        normal_model,
        spike_model,
        prob_threshold,
        use_log_target,
    )
    return pred_blend, spike_prob, use_spike


def predict_regime_components(
    X: pd.DataFrame,
    classifier: Pipeline,
    normal_model: object,
    spike_model: object,
    prob_threshold: float,
    use_log_target: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spike_prob = classifier.predict_proba(X)[:, 1]
    pred_normal = inverse_transform_target(normal_model.predict(X), use_log_target)
    pred_spike = inverse_transform_target(spike_model.predict(X), use_log_target)
    pred_blend = blend_predictions(spike_prob, pred_normal, pred_spike)
    pred_hard = np.where(spike_prob > prob_threshold, pred_spike, pred_normal)
    use_spike = spike_prob > prob_threshold
    return pred_blend, pred_hard, spike_prob, use_spike, pred_normal, pred_spike


def time_series_cv_metrics(
    model: object,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    model_name: str,
    use_log_target: bool,
    weight_quantile: float,
    weight_multiplier: float,
    debug_fold: int | None,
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
    backend: str,
    model_params: dict,
    n_splits: int,
    use_log_target: bool,
    weight_quantile: float,
    weight_multiplier: float,
    regime_quantile: float,
    regime_prob_threshold: float,
    regime_min_samples: int,
    regime_spike_weight: float,
    debug_fold: int | None,
) -> pd.DataFrame:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    diag_rows = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        classifier, normal_model, spike_model, threshold, spike_fallback = train_regime_models(
            X_train,
            y_train,
            backend,
            model_params,
            use_log_target,
            weight_quantile,
            weight_multiplier,
            regime_quantile,
            regime_min_samples,
            regime_spike_weight,
        )

        pred_blend, pred_hard, spike_prob, use_spike, _, _ = predict_regime_components(
            X_val,
            classifier,
            normal_model,
            spike_model,
            regime_prob_threshold,
            use_log_target,
        )
        metrics_blend = evaluate_predictions(y_val.values, pred_blend)
        metrics_blend["fold"] = fold
        metrics_blend["model"] = "Regime"
        rows.append(metrics_blend)

        metrics_hard = evaluate_predictions(y_val.values, pred_hard)
        metrics_hard["fold"] = fold
        metrics_hard["model"] = "RegimeHard"
        rows.append(metrics_hard)

        diag = compute_regime_diagnostics(
            y_val.values,
            pred_blend,
            spike_prob,
            threshold,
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
        gbm_backend,
        gbm_params,
        config.n_splits,
        config.use_log_target,
        config.weight_quantile,
        config.weight_multiplier,
        config.regime_quantile,
        config.regime_prob_threshold,
        config.regime_min_samples,
        config.regime_spike_weight,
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

    preds_huber = inverse_transform_target(huber_model.predict(X_test), config.use_log_target)
    preds_gbm = inverse_transform_target(gbm_model.predict(X_test), config.use_log_target)

    preds = {
        "Huber": preds_huber,
        "GBM": preds_gbm,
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

    classifier, normal_model, spike_model, regime_threshold, regime_fallback = train_regime_models(
        X_train,
        y_train,
        gbm_backend,
        gbm_params,
        config.use_log_target,
        config.weight_quantile,
        config.weight_multiplier,
        config.regime_quantile,
        config.regime_min_samples,
        config.regime_spike_weight,
    )
    regime_preds, regime_pred_hard, regime_prob, regime_use_spike, _, _ = predict_regime_components(
        X_test,
        classifier,
        normal_model,
        spike_model,
        config.regime_prob_threshold,
        config.use_log_target,
    )
    preds["Regime"] = regime_preds
    preds["RegimeHard"] = regime_pred_hard
    regime_holdout_diag = compute_regime_diagnostics(
        y_test.values,
        regime_preds,
        regime_prob,
        regime_threshold,
        config.regime_prob_threshold,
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

    segment_rows = []
    for name, series in preds.items():
        segment_rows.extend(compute_segment_metrics(y_test.values, series, name))
    segment_df = pd.DataFrame(segment_rows)

    calibration_df = compute_calibration_curve(
        regime_prob,
        y_test.values,
        regime_threshold,
    )

    threshold_eval_rows = []
    threshold_diag_rows = []
    for quantile in [0.85, 0.9, 0.95]:
        classifier_q, normal_model_q, spike_model_q, threshold_q, spike_fallback_q = (
            train_regime_models(
                X_train,
                y_train,
                gbm_backend,
                gbm_params,
                config.use_log_target,
                config.weight_quantile,
                config.weight_multiplier,
                quantile,
                config.regime_min_samples,
                config.regime_spike_weight,
            )
        )
        pred_blend_q, pred_hard_q, prob_q, _, _, _ = predict_regime_components(
            X_test,
            classifier_q,
            normal_model_q,
            spike_model_q,
            config.regime_prob_threshold,
            config.use_log_target,
        )
        metrics_blend = evaluate_predictions(y_test.values, pred_blend_q)
        metrics_blend.update({"model": "Regime", "regime_quantile": quantile})
        threshold_eval_rows.append(metrics_blend)

        metrics_hard = evaluate_predictions(y_test.values, pred_hard_q)
        metrics_hard.update({"model": "RegimeHard", "regime_quantile": quantile})
        threshold_eval_rows.append(metrics_hard)

        diag = compute_regime_diagnostics(
            y_test.values,
            pred_blend_q,
            prob_q,
            threshold_q,
            config.regime_prob_threshold,
        )
        diag.update({"regime_quantile": quantile, "spike_fallback": spike_fallback_q})
        threshold_diag_rows.append(diag)

    threshold_eval_df = pd.DataFrame(threshold_eval_rows)
    threshold_diag_df = pd.DataFrame(threshold_diag_rows)

    cv_metrics_all = pd.concat([cv_huber, cv_gbm, cv_p50, cv_regime], ignore_index=True)
    cv_summary = []
    for name, group in cv_metrics_all.groupby("model"):
        cv_summary.append(
            {
                "model": name,
                "dataset": "cv_mean",
                "mae": group["mae"].mean(),
                "r2": group["r2"].mean(),
                "smape": group["smape"].mean(),
                "mae_std": group["mae"].std(),
                "r2_std": group["r2"].std(),
                "smape_std": group["smape"].std(),
            }
        )

    comparison_table = pd.DataFrame(cv_summary + holdout_rows)

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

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
    segment_df.to_csv(output_dir / "segment_metrics_holdout.csv", index=False)
    calibration_df.to_csv(output_dir / "regime_calibration.csv", index=False)
    plot_calibration_curve(calibration_df, output_dir / "regime_calibration.png")
    threshold_eval_df.to_csv(output_dir / "regime_threshold_eval.csv", index=False)
    threshold_diag_df.to_csv(output_dir / "regime_threshold_diag.csv", index=False)

    pred_df = pd.DataFrame(
        {
            config.datetime_col: test_df[config.datetime_col].values,
            "actual": y_test.values,
            "pred_huber": preds_huber,
            "pred_gbm": preds_gbm,
            "pred_p50": p50,
            "pred_p90": p90,
            "pred_regime": regime_preds,
            "pred_regime_hard": regime_pred_hard,
            "regime_spike_prob": regime_prob,
            "regime_use_spike": regime_use_spike.astype(int),
        }
    )
    if hybrid_preds is not None:
        pred_df["pred_hybrid"] = hybrid_preds

    pred_df.to_csv(output_dir / "predictions.csv", index=False)

    rolling_df = rolling_window_metrics(
        test_df[config.datetime_col],
        y_test.values,
        {k: v for k, v in preds.items() if k != "P90"},
        config.rolling_windows,
        config.rolling_step,
    )
    rolling_df.to_csv(output_dir / "rolling_metrics_holdout.csv", index=False)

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

    classifier_importance = extract_logreg_importance(classifier, feature_cols)
    classifier_importance.to_csv(
        output_dir / "regime_classifier_importance.csv",
        index=False,
    )

    spike_importance = extract_lgb_importance(spike_model, feature_cols)
    if spike_importance is not None:
        spike_importance.to_csv(
            output_dir / "regime_spike_model_importance.csv",
            index=False,
        )


if __name__ == "__main__":
    run_pipeline(parse_args())
