import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor
from sklearn.metrics import mean_absolute_error, r2_score, precision_recall_fscore_support
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None


DEFAULT_WEATHER_COLS = ["temp", "solar", "cloud", "wind", "humidity", "rain"]


def smape(y_true, y_pred, epsilon=1e-6):
    num = np.abs(y_pred - y_true)
    denom = (np.abs(y_true) + np.abs(y_pred)) + epsilon
    return float(np.mean(2.0 * num / denom) * 100.0)


def build_sample_weights(y_values, quantile=0.9, high_weight=3.0):
    threshold = np.percentile(y_values, quantile * 100.0)
    return np.where(y_values > threshold, high_weight, 1.0)


def transform_target(y_values, use_log_target):
    if not use_log_target:
        return y_values
    if np.any(y_values < 0):
        raise ValueError("Log target requested but negative values found.")
    return np.log1p(y_values)


def inverse_transform_target(y_values, use_log_target):
    if not use_log_target:
        return y_values
    return np.expm1(y_values)


def fit_with_weights(model, X, y, weights):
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


def feature_engineering(
    df,
    datetime_col="datetime",
    price_col="price",
    buy_col="buy_mw",
    sell_col="sell_mw",
    weather_cols=None,
    lags=(96, 192),
    rolling_window=96,
):
    df = df.copy()
    missing = [c for c in [datetime_col, price_col, buy_col, sell_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df = df.sort_values(datetime_col)

    df["hour"] = df[datetime_col].dt.hour
    df["weekday"] = df[datetime_col].dt.weekday
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["demand_supply_ratio"] = df[buy_col] / (df[sell_col] + 1e-6)

    for lag in lags:
        df[f"price_lag_{lag}"] = df[price_col].shift(lag)

    # Shift before rolling to avoid leakage from the current price.
    df[f"price_rolling_mean_{rolling_window}"] = (
        df[price_col].shift(1).rolling(rolling_window).mean()
    )
    df[f"price_rolling_std_{rolling_window}"] = (
        df[price_col].shift(1).rolling(rolling_window).std()
    )

    if "solar" in df.columns:
        df["solar_hour_interaction"] = df["solar"] * df["hour_sin"]

    if weather_cols is None:
        weather_cols = [col for col in DEFAULT_WEATHER_COLS if col in df.columns]
    else:
        weather_cols = [col for col in weather_cols if col in df.columns]

    feature_cols = [
        "hour",
        "weekday",
        "hour_sin",
        "hour_cos",
        f"price_lag_{lags[0]}",
        f"price_lag_{lags[1]}",
        f"price_rolling_mean_{rolling_window}",
        f"price_rolling_std_{rolling_window}",
        "demand_supply_ratio",
    ]

    if "solar_hour_interaction" in df.columns:
        feature_cols.append("solar_hour_interaction")

    feature_cols.extend(weather_cols)

    df = df.dropna(subset=feature_cols + [price_col])
    return df, feature_cols


def time_based_split(df, test_size=0.2):
    split_index = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()
    return train_df, test_df


def build_huber_model():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", HuberRegressor(max_iter=1000)),
        ]
    )


def build_spike_model():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def build_regime_classifier():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def compute_spike_labels(y_values, quantile):
    threshold = np.percentile(y_values, quantile * 100.0)
    return threshold, (y_values > threshold).astype(int)


def blend_predictions(spike_prob, normal_pred, spike_pred):
    return (1.0 - spike_prob) * normal_pred + spike_prob * spike_pred


def compute_spike_segments(y_values):
    top_10_threshold = np.percentile(y_values, 90)
    top_5_threshold = np.percentile(y_values, 95)
    return {
        "top_10": (y_values >= top_10_threshold, top_10_threshold),
        "top_5": (y_values >= top_5_threshold, top_5_threshold),
        "normal": (y_values < top_10_threshold, top_10_threshold),
    }


def compute_segment_metrics(y_true, y_pred, model_name):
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
        metrics = evaluate(y_true[mask], y_pred[mask])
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


def compute_calibration_curve(spike_prob, y_true, spike_threshold, n_bins=10):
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


def plot_calibration_curve(calibration_df, output_path):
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


def rolling_window_metrics(times, y_true, preds_dict, window_sizes, step_size=None):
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
                metrics = evaluate(y_true[start:end], preds[start:end])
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


def extract_logreg_importance(classifier, feature_cols):
    if isinstance(classifier, Pipeline):
        model = classifier.steps[-1][1]
    else:
        model = classifier
    coef = model.coef_.ravel()
    return pd.DataFrame(
        {
            "feature": feature_cols,
            "coefficient": coef,
            "importance": np.abs(coef),
        }
    ).sort_values("importance", ascending=False)


def extract_lgb_importance(model, feature_cols):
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
    y_true,
    y_pred,
    spike_prob,
    spike_threshold,
    prob_threshold,
):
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


def build_boosting_model(model_type, params):
    if model_type == "lightgbm":
        return lgb.LGBMRegressor(
            objective="regression",
            random_state=42,
            n_jobs=-1,
            **params,
        )
    if model_type == "xgboost":
        return xgb.XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
            **params,
        )
    raise ValueError(f"Unsupported model_type: {model_type}")


def build_quantile_model(model_type, quantile, params):
    if model_type == "lightgbm":
        return lgb.LGBMRegressor(
            objective="quantile",
            alpha=quantile,
            random_state=42,
            n_jobs=-1,
            **params,
        )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", QuantileRegressor(quantile=quantile, alpha=0.0, solver="highs")),
        ]
    )


def train_regime_models(
    X_train,
    y_train,
    model_type,
    model_params,
    use_log_target,
    weight_quantile,
    weight_multiplier,
    regime_quantile,
    min_spike_samples,
    regime_spike_weight,
):
    threshold, spike_labels = compute_spike_labels(y_train.values, regime_quantile)
    classifier = build_regime_classifier()
    classifier.fit(X_train, spike_labels)

    normal_mask = spike_labels == 0
    spike_mask = spike_labels == 1

    normal_model = build_boosting_model(model_type, model_params)
    spike_model = build_boosting_model(model_type, model_params)
    global_model = build_boosting_model(model_type, model_params)

    def fit_subset(model, X_sub, y_sub, weights_override=None):
        y_trans = pd.Series(
            transform_target(y_sub.values, use_log_target),
            index=y_sub.index,
        )
        if weights_override is None:
            weights = build_sample_weights(
                y_sub.values,
                quantile=weight_quantile,
                high_weight=weight_multiplier,
            )
        else:
            weights = weights_override
        fit_with_weights(model, X_sub, y_trans, weights)

    global_weights = build_sample_weights(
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
    X,
    classifier,
    normal_model,
    spike_model,
    prob_threshold,
    use_log_target,
):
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
    X,
    classifier,
    normal_model,
    spike_model,
    prob_threshold,
    use_log_target,
):
    spike_prob = classifier.predict_proba(X)[:, 1]
    pred_normal = inverse_transform_target(normal_model.predict(X), use_log_target)
    pred_spike = inverse_transform_target(spike_model.predict(X), use_log_target)
    pred_blend = blend_predictions(spike_prob, pred_normal, pred_spike)
    pred_hard = np.where(spike_prob > prob_threshold, pred_spike, pred_normal)
    use_spike = spike_prob > prob_threshold
    return pred_blend, pred_hard, spike_prob, use_spike, pred_normal, pred_spike


def evaluate(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "smape": smape(y_true, y_pred),
    }


def cross_validate_model(
    build_model_fn,
    X,
    y,
    n_splits,
    use_log_target,
    weight_quantile,
    weight_multiplier,
    debug_fold,
):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        model = build_model_fn()
        y_train_raw = y.iloc[train_idx]
        y_val_raw = y.iloc[val_idx]
        weights = build_sample_weights(
            y_train_raw.values,
            quantile=weight_quantile,
            high_weight=weight_multiplier,
        )
        y_train_trans = pd.Series(
            transform_target(y_train_raw.values, use_log_target),
            index=y_train_raw.index,
        )
        fit_with_weights(model, X.iloc[train_idx], y_train_trans, weights)
        preds_trans = model.predict(X.iloc[val_idx])
        preds = inverse_transform_target(preds_trans, use_log_target)
        metrics = evaluate(y_val_raw, preds)
        metrics["fold"] = fold
        rows.append(metrics)

        if debug_fold is not None and fold == debug_fold:
            print("\nFold debug:")
            print(y_train_raw.describe())
            print("Weights summary:")
            print(pd.Series(weights).describe())
    return pd.DataFrame(rows)


def cross_validate_regime_model(
    X,
    y,
    model_type,
    model_params,
    n_splits,
    use_log_target,
    weight_quantile,
    weight_multiplier,
    regime_quantile,
    regime_prob_threshold,
    min_spike_samples,
    regime_spike_weight,
    debug_fold,
):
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
            model_type,
            model_params,
            use_log_target,
            weight_quantile,
            weight_multiplier,
            regime_quantile,
            min_spike_samples,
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
        metrics_blend = evaluate(y_val, pred_blend)
        metrics_blend["fold"] = fold
        metrics_blend["model"] = "Regime"
        rows.append(metrics_blend)

        metrics_hard = evaluate(y_val, pred_hard)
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


def candidate_param_grid(model_type):
    if model_type == "lightgbm":
        return [
            {
                "n_estimators": 400,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "max_depth": -1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
            {
                "n_estimators": 300,
                "learning_rate": 0.1,
                "num_leaves": 63,
                "max_depth": -1,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
            },
        ]
    return [
        {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        {
            "n_estimators": 300,
            "learning_rate": 0.1,
            "max_depth": 5,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
        },
    ]


def tune_boosting_model(
    model_type,
    X,
    y,
    n_splits,
    use_log_target,
    weight_quantile,
    weight_multiplier,
):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    best_params = None
    best_mae = np.inf

    for params in candidate_param_grid(model_type):
        fold_mae = []
        for train_idx, val_idx in tscv.split(X):
            model = build_boosting_model(model_type, params)
            y_train_raw = y.iloc[train_idx]
            y_val_raw = y.iloc[val_idx]
            weights = build_sample_weights(
                y_train_raw.values,
                quantile=weight_quantile,
                high_weight=weight_multiplier,
            )
            y_train_trans = pd.Series(
                transform_target(y_train_raw.values, use_log_target),
                index=y_train_raw.index,
            )
            fit_with_weights(model, X.iloc[train_idx], y_train_trans, weights)
            preds_trans = model.predict(X.iloc[val_idx])
            preds = inverse_transform_target(preds_trans, use_log_target)
            fold_mae.append(mean_absolute_error(y_val_raw, preds))
        avg_mae = float(np.mean(fold_mae))
        if avg_mae < best_mae:
            best_mae = avg_mae
            best_params = params

    return best_params, best_mae


def select_boosting_backend(preferred="auto"):
    if preferred == "lightgbm":
        if lgb is None:
            raise ImportError("lightgbm is not installed.")
        return "lightgbm"
    if preferred == "xgboost":
        if xgb is None:
            raise ImportError("xgboost is not installed.")
        return "xgboost"

    if lgb is not None:
        return "lightgbm"
    if xgb is not None:
        return "xgboost"
    raise ImportError("Install lightgbm or xgboost to use the boosting model.")


def apply_spike_adjustment(base_pred, spike_prob, spike_uplift):
    return base_pred * (1.0 + spike_uplift * spike_prob)


def train_models(
    train_df,
    test_df,
    feature_cols,
    price_col,
    model_type,
    n_splits,
    spike_threshold,
    spike_uplift,
    use_spike_model,
    use_log_target,
    weight_quantile,
    weight_multiplier,
    debug_fold,
    regime_quantile,
    regime_prob_threshold,
    regime_min_samples,
    regime_spike_weight,
):
    X_train = train_df[feature_cols]
    y_train = train_df[price_col]
    X_test = test_df[feature_cols]
    y_test = test_df[price_col]

    y_train_trans = pd.Series(
        transform_target(y_train.values, use_log_target),
        index=y_train.index,
    )
    weights = build_sample_weights(
        y_train.values,
        quantile=weight_quantile,
        high_weight=weight_multiplier,
    )

    huber_model = build_huber_model()
    fit_with_weights(huber_model, X_train, y_train_trans, weights)
    huber_pred = inverse_transform_target(huber_model.predict(X_test), use_log_target)

    best_params, best_mae = tune_boosting_model(
        model_type,
        X_train,
        y_train,
        n_splits,
        use_log_target,
        weight_quantile,
        weight_multiplier,
    )
    boost_model = build_boosting_model(model_type, best_params)
    fit_with_weights(boost_model, X_train, y_train_trans, weights)
    boost_pred = inverse_transform_target(boost_model.predict(X_test), use_log_target)

    p50_model = build_quantile_model(model_type, 0.5, best_params)
    p90_model = build_quantile_model(model_type, 0.9, best_params)
    fit_with_weights(p50_model, X_train, y_train_trans, weights)
    fit_with_weights(p90_model, X_train, y_train_trans, weights)
    p50_pred = inverse_transform_target(p50_model.predict(X_test), use_log_target)
    p90_pred = inverse_transform_target(p90_model.predict(X_test), use_log_target)

    predictions = {
        "Huber": huber_pred,
        model_type.upper(): boost_pred,
        "P50": p50_pred,
        "P90": p90_pred,
    }

    models = {
        "Huber": huber_model,
        model_type.upper(): boost_model,
        "P50": p50_model,
        "P90": p90_model,
        "boosting_params": best_params,
        "boosting_cv_mae": best_mae,
    }

    regime_outputs = None
    classifier, normal_model, spike_model, threshold, spike_fallback = train_regime_models(
        X_train,
        y_train,
        model_type,
        best_params,
        use_log_target,
        weight_quantile,
        weight_multiplier,
        regime_quantile,
        regime_min_samples,
        regime_spike_weight,
    )
    regime_pred, regime_pred_hard, spike_prob, use_spike, pred_normal, pred_spike = (
        predict_regime_components(
            X_test,
            classifier,
            normal_model,
            spike_model,
            regime_prob_threshold,
            use_log_target,
        )
    )
    predictions["Regime"] = regime_pred
    predictions["RegimeHard"] = regime_pred_hard
    models["Regime_classifier"] = classifier
    models["Regime_normal"] = normal_model
    models["Regime_spike"] = spike_model
    models["Regime_threshold"] = threshold
    models["Regime_spike_fallback"] = spike_fallback
    regime_outputs = {
        "spike_prob": spike_prob,
        "use_spike": use_spike,
        "threshold": threshold,
        "spike_fallback": spike_fallback,
        "holdout_diag": compute_regime_diagnostics(
            y_test.values,
            regime_pred,
            spike_prob,
            threshold,
            regime_prob_threshold,
        ),
    }

    if use_spike_model:
        lag_col = "price_lag_96"
        if lag_col not in train_df.columns:
            raise ValueError("price_lag_96 is required for spike detection.")

        spike_label = (train_df[price_col] > train_df[lag_col] + spike_threshold).astype(int)
        spike_model = build_spike_model()
        spike_model.fit(X_train, spike_label)
        spike_prob = spike_model.predict_proba(X_test)[:, 1]

        predictions["Huber_Hybrid"] = apply_spike_adjustment(
            huber_pred, spike_prob, spike_uplift
        )
        predictions[f"{model_type.upper()}_Hybrid"] = apply_spike_adjustment(
            boost_pred, spike_prob, spike_uplift
        )
        models["Spike"] = spike_model

    huber_cv = cross_validate_model(
        build_huber_model,
        X_train,
        y_train,
        n_splits,
        use_log_target,
        weight_quantile,
        weight_multiplier,
        debug_fold,
    )
    huber_cv["model"] = "Huber"

    boost_cv = cross_validate_model(
        lambda: build_boosting_model(model_type, best_params),
        X_train,
        y_train,
        n_splits,
        use_log_target,
        weight_quantile,
        weight_multiplier,
        debug_fold,
    )
    boost_cv["model"] = model_type.upper()

    p50_cv = cross_validate_model(
        lambda: build_quantile_model(model_type, 0.5, best_params),
        X_train,
        y_train,
        n_splits,
        use_log_target,
        weight_quantile,
        weight_multiplier,
        debug_fold,
    )
    p50_cv["model"] = "P50"

    regime_cv, regime_diag_cv = cross_validate_regime_model(
        X_train,
        y_train,
        model_type,
        best_params,
        n_splits,
        use_log_target,
        weight_quantile,
        weight_multiplier,
        regime_quantile,
        regime_prob_threshold,
        regime_min_samples,
        regime_spike_weight,
        debug_fold,
    )

    cv_metrics = pd.concat([huber_cv, boost_cv, p50_cv, regime_cv], ignore_index=True)
    return models, predictions, cv_metrics, y_test, regime_outputs, regime_diag_cv


def plot_results(pred_df, output_dir, plot_points=500, boost_label="BOOST"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_df = pred_df.tail(plot_points) if len(pred_df) > plot_points else pred_df

    plt.figure(figsize=(12, 6))
    plt.plot(plot_df["datetime"], plot_df["actual"], label="Actual", color="black")
    if "Huber" in plot_df.columns:
        plt.plot(plot_df["datetime"], plot_df["Huber"], label="Huber", alpha=0.8)
    if boost_label in plot_df.columns:
        plt.plot(plot_df["datetime"], plot_df[boost_label], label=boost_label, alpha=0.8)
    plt.title("Actual vs Predicted")
    plt.xlabel("Datetime")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "actual_vs_predicted.png")
    plt.close()

    if boost_label in pred_df.columns:
        residuals = pred_df["actual"] - pred_df[boost_label]
        plt.figure(figsize=(10, 5))
        plt.scatter(pred_df[boost_label], residuals, alpha=0.4)
        plt.axhline(0, linestyle="--", color="black")
        plt.title("Residuals vs Predicted (Boosting)")
        plt.xlabel("Predicted")
        plt.ylabel("Residual")
        plt.tight_layout()
        plt.savefig(output_dir / "residuals.png")
        plt.close()

    if "P50" in pred_df.columns and "P90" in pred_df.columns:
        plt.figure(figsize=(12, 6))
        plt.plot(plot_df["datetime"], plot_df["actual"], label="Actual", color="black")
        plt.plot(plot_df["datetime"], plot_df["P50"], label="P50", alpha=0.8)
        plt.plot(plot_df["datetime"], plot_df["P90"], label="P90", alpha=0.8)
        plt.fill_between(
            plot_df["datetime"],
            plot_df["P50"],
            plot_df["P90"],
            alpha=0.2,
            label="P50-P90",
        )
        plt.title("Quantile Bands")
        plt.xlabel("Datetime")
        plt.ylabel("Price")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "quantile_bands.png")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Time-series pipeline for MCP prediction")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--output-dir", default="outputs", help="Directory for outputs")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout test size")
    parser.add_argument("--cv-splits", type=int, default=5, help="TimeSeriesSplit folds")
    parser.add_argument(
        "--weather-cols",
        default=None,
        help="Comma-separated weather columns (default: auto-detect)",
    )
    parser.add_argument(
        "--boosting",
        default="auto",
        choices=["auto", "lightgbm", "xgboost"],
        help="Boosting backend",
    )
    parser.add_argument("--plot-points", type=int, default=500, help="Points to plot")
    parser.add_argument(
        "--use-log-target",
        action="store_true",
        help="Train on log1p(price) and inverse-transform predictions",
    )
    parser.add_argument(
        "--weight-quantile",
        type=float,
        default=0.9,
        help="Quantile for spike weighting (default: 0.9)",
    )
    parser.add_argument(
        "--weight-multiplier",
        type=float,
        default=3.0,
        help="High-price sample weight (default: 3.0)",
    )
    parser.add_argument(
        "--regime-quantile",
        type=float,
        default=0.9,
        help="Quantile threshold for spike regime (default: 0.9)",
    )
    parser.add_argument(
        "--regime-prob-threshold",
        type=float,
        default=0.3,
        help="Spike probability cutoff for regime switching (default: 0.3)",
    )
    parser.add_argument(
        "--regime-min-samples",
        type=int,
        default=50,
        help="Minimum spike samples required to train spike model (default: 50)",
    )
    parser.add_argument(
        "--regime-spike-weight",
        type=float,
        default=5.0,
        help="Spike weight used when training spike model on all data (default: 5.0)",
    )
    parser.add_argument(
        "--rolling-windows",
        default="672,2880",
        help="Comma-separated rolling window sizes (default: 672,2880)",
    )
    parser.add_argument(
        "--rolling-step",
        type=int,
        default=None,
        help="Step size for rolling evaluation (default: window size)",
    )
    parser.add_argument(
        "--debug-fold",
        type=int,
        default=None,
        help="Print diagnostics for a specific CV fold (1-based)",
    )
    parser.add_argument(
        "--use-spike-model",
        action="store_true",
        help="Enable spike-aware hybrid adjustment",
    )
    parser.add_argument(
        "--spike-threshold",
        type=float,
        default=50.0,
        help="Spike threshold for price > lag96 + threshold",
    )
    parser.add_argument(
        "--spike-uplift",
        type=float,
        default=0.2,
        help="Multiplicative uplift for spike probability",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    weather_cols = None
    if args.weather_cols:
        weather_cols = [col.strip() for col in args.weather_cols.split(",") if col.strip()]

    df, feature_cols = feature_engineering(
        df,
        weather_cols=weather_cols,
    )

    train_df, test_df = time_based_split(df, test_size=args.test_size)
    model_type = select_boosting_backend(args.boosting)

    models, predictions, cv_metrics, y_test, regime_outputs, regime_diag_cv = train_models(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
        price_col="price",
        model_type=model_type,
        n_splits=args.cv_splits,
        spike_threshold=args.spike_threshold,
        spike_uplift=args.spike_uplift,
        use_spike_model=args.use_spike_model,
        use_log_target=args.use_log_target,
        weight_quantile=args.weight_quantile,
        weight_multiplier=args.weight_multiplier,
        debug_fold=args.debug_fold,
        regime_quantile=args.regime_quantile,
        regime_prob_threshold=args.regime_prob_threshold,
        regime_min_samples=args.regime_min_samples,
        regime_spike_weight=args.regime_spike_weight,
    )

    pred_df = pd.DataFrame({
        "datetime": test_df["datetime"].values,
        "actual": y_test.values,
    })
    for name, preds in predictions.items():
        pred_df[name] = preds
    if regime_outputs is not None:
        pred_df["Regime_spike_prob"] = regime_outputs["spike_prob"]
        pred_df["Regime_use_spike"] = regime_outputs["use_spike"].astype(int)

    summary_rows = []
    for model_name, preds in predictions.items():
        if model_name == "P90":
            continue
        metrics = evaluate(y_test, preds)
        metrics["model"] = model_name
        summary_rows.append(metrics)

    comparison_df = pd.DataFrame(summary_rows)
    comparison_df = comparison_df[["model", "mae", "r2", "smape"]]

    segment_rows = []
    for model_name, preds in predictions.items():
        segment_rows.extend(compute_segment_metrics(y_test.values, preds, model_name))
    segment_df = pd.DataFrame(segment_rows)

    calibration_df = None
    if regime_outputs is not None:
        calibration_df = compute_calibration_curve(
            regime_outputs["spike_prob"],
            y_test.values,
            regime_outputs["threshold"],
        )

    threshold_eval_rows = []
    threshold_diag_rows = []
    for quantile in [0.85, 0.9, 0.95]:
        classifier, normal_model, spike_model, threshold, spike_fallback = train_regime_models(
            X_train,
            y_train,
            model_type,
            models["boosting_params"],
            args.use_log_target,
            args.weight_quantile,
            args.weight_multiplier,
            quantile,
            args.regime_min_samples,
            args.regime_spike_weight,
        )
        pred_blend, pred_hard, spike_prob, _, _, _ = predict_regime_components(
            X_test,
            classifier,
            normal_model,
            spike_model,
            args.regime_prob_threshold,
            args.use_log_target,
        )
        metrics_blend = evaluate(y_test.values, pred_blend)
        metrics_blend.update({"model": "Regime", "regime_quantile": quantile})
        threshold_eval_rows.append(metrics_blend)

        metrics_hard = evaluate(y_test.values, pred_hard)
        metrics_hard.update({"model": "RegimeHard", "regime_quantile": quantile})
        threshold_eval_rows.append(metrics_hard)

        diag = compute_regime_diagnostics(
            y_test.values,
            pred_blend,
            spike_prob,
            threshold,
            args.regime_prob_threshold,
        )
        diag.update({"regime_quantile": quantile, "spike_fallback": spike_fallback})
        threshold_diag_rows.append(diag)

    threshold_eval_df = pd.DataFrame(threshold_eval_rows)
    threshold_diag_df = pd.DataFrame(threshold_diag_rows)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(output_dir / "predictions.csv", index=False)
    comparison_df.to_csv(output_dir / "comparison_table.csv", index=False)
    cv_metrics.to_csv(output_dir / "metrics_cv.csv", index=False)
    segment_df.to_csv(output_dir / "segment_metrics_holdout.csv", index=False)
    threshold_eval_df.to_csv(output_dir / "regime_threshold_eval.csv", index=False)
    threshold_diag_df.to_csv(output_dir / "regime_threshold_diag.csv", index=False)
    if regime_outputs is not None:
        holdout_diag = pd.DataFrame([regime_outputs["holdout_diag"]])
        holdout_diag.to_csv(output_dir / "regime_diagnostics_holdout.csv", index=False)
    if regime_diag_cv is not None:
        regime_diag_cv.to_csv(output_dir / "regime_diagnostics_cv.csv", index=False)
    if calibration_df is not None:
        calibration_df.to_csv(output_dir / "regime_calibration.csv", index=False)
        plot_calibration_curve(calibration_df, output_dir / "regime_calibration.png")

    window_sizes = [int(x) for x in args.rolling_windows.split(",") if x.strip()]
    rolling_df = rolling_window_metrics(
        test_df["datetime"],
        y_test.values,
        {k: v for k, v in predictions.items() if k != "P90"},
        window_sizes,
        args.rolling_step,
    )
    rolling_df.to_csv(output_dir / "rolling_metrics_holdout.csv", index=False)

    plot_results(pred_df, output_dir, plot_points=args.plot_points, boost_label=model_type.upper())

    print("\nComparison Table (Holdout):")
    print(comparison_df.to_string(index=False))
    print("\nCV Metrics (per fold):")
    print(cv_metrics.to_string(index=False))
    if regime_outputs is not None:
        print("\nRegime spike usage:", int(regime_outputs["use_spike"].sum()))
        print("Regime spike fallback:", bool(regime_outputs["spike_fallback"]))
        print("Regime holdout diagnostics:", regime_outputs["holdout_diag"])
    print("\nBoosting params:")
    print(models["boosting_params"])

    classifier_importance = extract_logreg_importance(
        models["Regime_classifier"],
        feature_cols,
    )
    classifier_importance.to_csv(
        output_dir / "regime_classifier_importance.csv",
        index=False,
    )

    spike_importance = extract_lgb_importance(models["Regime_spike"], feature_cols)
    if spike_importance is not None:
        spike_importance.to_csv(
            output_dir / "regime_spike_model_importance.csv",
            index=False,
        )


if __name__ == "__main__":
    main()