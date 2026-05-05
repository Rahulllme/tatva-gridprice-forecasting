import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor
from sklearn.metrics import mean_absolute_error, r2_score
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
    )


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }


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


def time_series_cv_metrics(
    model: object,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    model_name: str,
) -> pd.DataFrame:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        model_clone = clone(model)
        model_clone.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = model_clone.predict(X.iloc[val_idx])
        metrics = evaluate_predictions(y.iloc[val_idx].values, preds)
        metrics["fold"] = fold
        metrics["model"] = model_name
        rows.append(metrics)
    return pd.DataFrame(rows)


def tune_gbm_model(
    backend: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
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
        cv_df = time_series_cv_metrics(model, X, y, n_splits, "GBM")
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
) -> dict:
    models = {}
    for q in quantiles:
        model = build_quantile_model(backend, q)
        model.fit(X_train, y_train)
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
    cv_huber = time_series_cv_metrics(huber_model, X_train, y_train, config.n_splits, "Huber")

    gbm_backend = resolve_backend(config.gbm_backend)
    gbm_params = tune_gbm_model(gbm_backend, X_train, y_train, config.n_splits) if config.tune_gbm else {}
    gbm_model = build_gbm_model(gbm_backend, gbm_params)
    cv_gbm = time_series_cv_metrics(gbm_model, X_train, y_train, config.n_splits, "GBM")

    huber_model.fit(X_train, y_train)
    gbm_model.fit(X_train, y_train)

    preds_huber = huber_model.predict(X_test)
    preds_gbm = gbm_model.predict(X_test)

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

    holdout_rows = []
    for name, series in preds.items():
        metrics = evaluate_predictions(y_test.values, series)
        metrics["model"] = name
        metrics["dataset"] = "holdout"
        holdout_rows.append(metrics)

    cv_summary = []
    for name, cv_df in [("Huber", cv_huber), ("GBM", cv_gbm)]:
        cv_summary.append(
            {
                "model": name,
                "dataset": "cv_mean",
                "mae": cv_df["mae"].mean(),
                "r2": cv_df["r2"].mean(),
                "mape": cv_df["mape"].mean(),
                "mae_std": cv_df["mae"].std(),
                "r2_std": cv_df["r2"].std(),
                "mape_std": cv_df["mape"].std(),
            }
        )

    comparison_table = pd.DataFrame(cv_summary + holdout_rows)

    quantile_backend = resolve_quantile_backend(config.quantile_backend)
    quantile_models = train_quantile_models(quantile_backend, X_train, y_train, [0.5, 0.9])
    p50 = quantile_models[0.5].predict(X_test)
    p90 = quantile_models[0.9].predict(X_test)

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    cv_huber.to_csv(output_dir / "cv_metrics_huber.csv", index=False)
    cv_gbm.to_csv(output_dir / "cv_metrics_gbm.csv", index=False)
    comparison_table.to_csv(output_dir / "comparison_table.csv", index=False)

    pred_df = pd.DataFrame(
        {
            config.datetime_col: test_df[config.datetime_col].values,
            "actual": y_test.values,
            "pred_huber": preds_huber,
            "pred_gbm": preds_gbm,
            "pred_p50": p50,
            "pred_p90": p90,
        }
    )
    if hybrid_preds is not None:
        pred_df["pred_hybrid"] = hybrid_preds

    pred_df.to_csv(output_dir / "predictions.csv", index=False)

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


if __name__ == "__main__":
    run_pipeline(parse_args())
