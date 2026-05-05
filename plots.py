import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor
from sklearn.metrics import mean_absolute_error, r2_score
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


def mean_absolute_percentage_error(y_true, y_pred, epsilon=1e-6):
    denom = np.maximum(np.abs(y_true), epsilon)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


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


def evaluate(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": mean_absolute_percentage_error(y_true, y_pred),
    }


def cross_validate_model(build_model_fn, X, y, n_splits):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        model = build_model_fn()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = model.predict(X.iloc[val_idx])
        metrics = evaluate(y.iloc[val_idx], preds)
        metrics["fold"] = fold
        rows.append(metrics)
    return pd.DataFrame(rows)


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


def tune_boosting_model(model_type, X, y, n_splits):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    best_params = None
    best_mae = np.inf

    for params in candidate_param_grid(model_type):
        fold_mae = []
        for train_idx, val_idx in tscv.split(X):
            model = build_boosting_model(model_type, params)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds = model.predict(X.iloc[val_idx])
            fold_mae.append(mean_absolute_error(y.iloc[val_idx], preds))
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
):
    X_train = train_df[feature_cols]
    y_train = train_df[price_col]
    X_test = test_df[feature_cols]
    y_test = test_df[price_col]

    huber_model = build_huber_model()
    huber_model.fit(X_train, y_train)
    huber_pred = huber_model.predict(X_test)

    best_params, best_mae = tune_boosting_model(model_type, X_train, y_train, n_splits)
    boost_model = build_boosting_model(model_type, best_params)
    boost_model.fit(X_train, y_train)
    boost_pred = boost_model.predict(X_test)

    p50_model = build_quantile_model(model_type, 0.5, best_params)
    p90_model = build_quantile_model(model_type, 0.9, best_params)
    p50_model.fit(X_train, y_train)
    p90_model.fit(X_train, y_train)
    p50_pred = p50_model.predict(X_test)
    p90_pred = p90_model.predict(X_test)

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

    huber_cv = cross_validate_model(build_huber_model, X_train, y_train, n_splits)
    huber_cv["model"] = "Huber"

    boost_cv = cross_validate_model(
        lambda: build_boosting_model(model_type, best_params),
        X_train,
        y_train,
        n_splits,
    )
    boost_cv["model"] = model_type.upper()

    cv_metrics = pd.concat([huber_cv, boost_cv], ignore_index=True)
    return models, predictions, cv_metrics, y_test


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

    models, predictions, cv_metrics, y_test = train_models(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
        price_col="price",
        model_type=model_type,
        n_splits=args.cv_splits,
        spike_threshold=args.spike_threshold,
        spike_uplift=args.spike_uplift,
        use_spike_model=args.use_spike_model,
    )

    pred_df = pd.DataFrame({
        "datetime": test_df["datetime"].values,
        "actual": y_test.values,
    })
    for name, preds in predictions.items():
        pred_df[name] = preds

    summary_rows = []
    for model_name, preds in predictions.items():
        if model_name == "P90":
            continue
        metrics = evaluate(y_test, preds)
        metrics["model"] = model_name
        summary_rows.append(metrics)

    comparison_df = pd.DataFrame(summary_rows)
    comparison_df = comparison_df[["model", "mae", "r2", "mape"]]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(output_dir / "predictions.csv", index=False)
    comparison_df.to_csv(output_dir / "comparison_table.csv", index=False)
    cv_metrics.to_csv(output_dir / "metrics_cv.csv", index=False)

    plot_results(pred_df, output_dir, plot_points=args.plot_points, boost_label=model_type.upper())

    print("\nComparison Table (Holdout):")
    print(comparison_df.to_string(index=False))
    print("\nCV Metrics (per fold):")
    print(cv_metrics.to_string(index=False))
    print("\nBoosting params:")
    print(models["boosting_params"])


if __name__ == "__main__":
    main()