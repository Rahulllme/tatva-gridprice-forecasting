import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor
from sklearn.metrics import mean_absolute_error, r2_score, precision_recall_fscore_support
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
try:
    from .evaluation.plots import (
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
except ImportError:
    from evaluation.plots import (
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


@dataclass(frozen=True)
class MarketSpec:
    lead_steps: int
    target_lags: list[int]
    rolling_windows: list[int]
    cross_market_lags: list[int]
    spike_baseline_lag: int


@dataclass(frozen=True)
class MarketPolicy:
    allowed_groups: set[str]
    allowed_cross_markets: set[str]


MARKET_SPECS = {
    "DAM": MarketSpec(
        lead_steps=96,
        target_lags=[96, 192],
        rolling_windows=[96],
        cross_market_lags=[96, 192],
        spike_baseline_lag=96,
    ),
    "GDAM": MarketSpec(
        lead_steps=96,
        target_lags=[96, 192],
        rolling_windows=[96],
        cross_market_lags=[96, 192],
        spike_baseline_lag=96,
    ),
    "RTM": MarketSpec(
        lead_steps=4,
        target_lags=[4, 8, 12, 96],
        rolling_windows=[16, 96],
        cross_market_lags=[4, 8, 12, 96],
        spike_baseline_lag=4,
    ),
}

FEATURE_GROUP_TEMPORAL = "temporal"
FEATURE_GROUP_TARGET_LAG = "target_lag"
FEATURE_GROUP_TARGET_ROLL = "target_roll"
FEATURE_GROUP_MARKET_STATE = "market_state"
FEATURE_GROUP_RENEWABLE = "renewable"
FEATURE_GROUP_WEATHER = "weather"
FEATURE_GROUP_CROSS_LAG = "cross_market_lag"
FEATURE_GROUP_CROSS_SPREAD = "cross_market_spread"
FEATURE_GROUP_CROSS_VOL = "cross_market_vol"

MARKET_POLICIES = {
    "DAM": MarketPolicy(
        allowed_groups={
            FEATURE_GROUP_TEMPORAL,
            FEATURE_GROUP_TARGET_LAG,
            FEATURE_GROUP_TARGET_ROLL,
            FEATURE_GROUP_MARKET_STATE,
            FEATURE_GROUP_WEATHER,
            FEATURE_GROUP_CROSS_LAG,
            FEATURE_GROUP_CROSS_SPREAD,
            FEATURE_GROUP_CROSS_VOL,
        },
        allowed_cross_markets={"GDAM", "RTM"},
    ),
    "GDAM": MarketPolicy(
        allowed_groups={
            FEATURE_GROUP_TEMPORAL,
            FEATURE_GROUP_TARGET_LAG,
            FEATURE_GROUP_TARGET_ROLL,
            FEATURE_GROUP_MARKET_STATE,
            FEATURE_GROUP_RENEWABLE,
            FEATURE_GROUP_WEATHER,
            FEATURE_GROUP_CROSS_LAG,
            FEATURE_GROUP_CROSS_SPREAD,
            FEATURE_GROUP_CROSS_VOL,
        },
        allowed_cross_markets={"DAM", "RTM"},
    ),
    "RTM": MarketPolicy(
        allowed_groups={
            FEATURE_GROUP_TEMPORAL,
            FEATURE_GROUP_TARGET_LAG,
            FEATURE_GROUP_TARGET_ROLL,
            FEATURE_GROUP_WEATHER,
            FEATURE_GROUP_CROSS_LAG,
            FEATURE_GROUP_CROSS_SPREAD,
            FEATURE_GROUP_CROSS_VOL,
        },
        allowed_cross_markets={"DAM", "GDAM"},
    ),
}


@dataclass
class Config:
    input_csv: Path
    output_dir: Path
    datetime_col: str
    target_market: str
    target_col: str
    market_columns: dict[str, str]
    lead_steps: int
    target_lags: list[int]
    rolling_windows: list[int]
    cross_market_lags: list[int]
    spike_baseline_lag: int
    renewable_cols: list[str]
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
    target_transform: str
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
    regime_zscore_threshold: float
    regime_vol_multiplier: float
    regime_baseline_lag: int
    regime_bidirectional: bool
    regime_valley_quantile: float | None
    compare_regime_strategies: bool
    rolling_window_days: int
    rolling_step_days: int
    calibration_bins: int
    spike_penalty_multiplier: float
    underprediction_multiplier: float


def parse_int_list(value: str | None) -> list[int]:
    if value is None:
        return []
    items = [item.strip() for item in value.split(",") if item.strip()]
    return [int(item) for item in items]


def parse_str_list(value: str | None) -> list[str]:
    if value is None:
        return []
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items


def parse_market_columns(value: str | None) -> dict[str, str]:
    if not value:
        return {}
    mapping: dict[str, str] = {}
    for chunk in value.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" in chunk:
            key, col = chunk.split("=", 1)
        elif ":" in chunk:
            key, col = chunk.split(":", 1)
        else:
            raise ValueError(
                f"Invalid market column mapping '{chunk}'. Use DAM=col,GDAM=col,RTM=col."
            )
        mapping[key.strip().upper()] = col.strip()
    return mapping


def infer_market_column(columns: list[str], market: str) -> str | None:
    candidates = [
        f"{market.lower()}_price",
        f"price_{market.lower()}",
        f"{market.lower()}_mcp",
        f"mcp_{market.lower()}",
    ]
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def infer_renewable_columns(columns: list[str]) -> list[str]:
    renewable_tokens = ("solar", "wind", "hydro", "renewable", "bio")
    unit_tokens = ("mw", "mwh", "gen", "generation", "output")
    inferred = []
    for col in columns:
        lower = col.lower()
        if any(token in lower for token in renewable_tokens) and any(
            token in lower for token in unit_tokens
        ):
            inferred.append(col)
    return inferred


def sanitize_feature_name(name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", name.strip().lower())
    return cleaned.strip("_")


def resolve_market_columns(
    columns: list[str],
    target_market: str,
    target_col: str,
    market_columns: dict[str, str],
) -> dict[str, str]:
    resolved = {key.upper(): value for key, value in market_columns.items()}
    resolved[target_market] = target_col
    for market in MARKET_SPECS.keys():
        if market not in resolved:
            inferred = infer_market_column(columns, market)
            if inferred:
                resolved[market] = inferred
    if target_market not in resolved or resolved[target_market] not in columns:
        raise ValueError(
            f"Target column '{target_col}' not found for market {target_market}."
        )
    return {market: col for market, col in resolved.items() if col in columns}


def resolve_market_policy(target_market: str) -> MarketPolicy:
    policy = MARKET_POLICIES.get(target_market.upper())
    if policy is None:
        raise ValueError(f"Unknown market policy for target {target_market}.")
    return policy


def normalize_lags(lags: list[int], min_lag: int) -> list[int]:
    if not lags:
        return [min_lag]
    normalized = {max(int(lag), min_lag) for lag in lags}
    return sorted(normalized)


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Multi-market MCP price prediction pipeline"
    )
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--output-dir", default="outputs", help="Directory for outputs")
    parser.add_argument("--datetime-col", default="datetime")
    parser.add_argument(
        "--target-market",
        choices=sorted(MARKET_SPECS.keys()),
        default="GDAM",
        help="Target market for forecasting (DAM, GDAM, RTM)",
    )
    parser.add_argument(
        "--target-col",
        "--price-col",
        dest="target_col",
        default=None,
        help="Target price column for the selected market",
    )
    parser.add_argument(
        "--market-columns",
        default="",
        help="Comma-separated market mappings, e.g. DAM=dam_price,GDAM=gdam_price,RTM=rtm_price",
    )
    parser.add_argument(
        "--lead-steps",
        type=int,
        default=None,
        help="Minimum lookback steps enforced for leakage-safe features",
    )
    parser.add_argument(
        "--target-lags",
        default=None,
        help="Comma-separated lag steps for target market features",
    )
    parser.add_argument(
        "--rolling-windows",
        default=None,
        help="Comma-separated rolling window sizes for target market features",
    )
    parser.add_argument(
        "--cross-market-lags",
        default=None,
        help="Comma-separated lag steps for cross-market features",
    )
    parser.add_argument(
        "--spike-baseline-lag",
        type=int,
        default=None,
        help="Lag step used as the baseline for spike hybrid labels",
    )
    parser.add_argument(
        "--renewable-cols",
        default="",
        help="Comma-separated renewable generation columns for mix ratios",
    )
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
    parser.add_argument(
        "--target-transform",
        choices=["none", "log1p", "asinh"],
        default="none",
        help="Target transform mode (none, log1p, asinh)",
    )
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
        default="rolling_quantile",
        choices=[
            "global",
            "daily",
            "rolling",
            "rolling_quantile",
            "zscore",
            "vol_adj",
            "hybrid",
        ],
    )
    parser.add_argument(
        "--regime-zscore-threshold",
        type=float,
        default=1.28,
        help="Z-score threshold for spike regime (default: 1.28)",
    )
    parser.add_argument(
        "--regime-vol-multiplier",
        type=float,
        default=2.0,
        help="Volatility multiplier for spike regime (default: 2.0)",
    )
    parser.add_argument(
        "--regime-baseline-lag",
        type=int,
        default=None,
        help="Lag used as baseline for volatility-adjusted thresholds",
    )
    parser.add_argument(
        "--regime-bidirectional",
        action="store_true",
        help="Enable bidirectional regimes (valley, normal, spike)",
    )
    parser.add_argument(
        "--regime-valley-quantile",
        type=float,
        default=None,
        help="Lower quantile threshold for valleys (default: 1 - regime_quantile)",
    )
    parser.add_argument("--regime-classes", type=int, default=3)
    parser.add_argument("--compare-regime-strategies", action="store_true")
    parser.add_argument("--rolling-window-days", type=int, default=30)
    parser.add_argument("--rolling-step-days", type=int, default=7)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--spike-penalty-multiplier", type=float, default=2.0)
    parser.add_argument("--underprediction-multiplier", type=float, default=2.0)

    args = parser.parse_args()
    if args.use_log_target and args.target_transform == "none":
        args.target_transform = "log1p"
    if args.regime_bidirectional:
        if args.regime_valley_quantile is None:
            args.regime_valley_quantile = 1.0 - args.regime_quantile
        args.regime_classes = 3

    target_market = args.target_market.upper()
    market_spec = MARKET_SPECS[target_market]
    weather_cols = [c.strip() for c in args.weather_cols.split(",") if c.strip()]
    target_lags = (
        parse_int_list(args.target_lags) if args.target_lags else market_spec.target_lags
    )
    rolling_windows = (
        parse_int_list(args.rolling_windows)
        if args.rolling_windows
        else market_spec.rolling_windows
    )
    cross_market_lags = (
        parse_int_list(args.cross_market_lags)
        if args.cross_market_lags
        else market_spec.cross_market_lags
    )
    lead_steps = (
        args.lead_steps if args.lead_steps is not None else market_spec.lead_steps
    )
    spike_baseline_lag = (
        args.spike_baseline_lag
        if args.spike_baseline_lag is not None
        else market_spec.spike_baseline_lag
    )
    spike_baseline_lag = max(spike_baseline_lag, lead_steps)
    if spike_baseline_lag not in target_lags:
        target_lags = sorted(set(target_lags + [spike_baseline_lag]))
    market_columns = parse_market_columns(args.market_columns)
    target_col = args.target_col or market_columns.get(target_market) or "price"
    renewable_cols = parse_str_list(args.renewable_cols)
    return Config(
        input_csv=Path(args.input),
        output_dir=Path(args.output_dir),
        datetime_col=args.datetime_col,
        target_market=target_market,
        target_col=target_col,
        market_columns=market_columns,
        lead_steps=lead_steps,
        target_lags=target_lags,
        rolling_windows=rolling_windows,
        cross_market_lags=cross_market_lags,
        spike_baseline_lag=spike_baseline_lag,
        renewable_cols=renewable_cols,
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
        target_transform=args.target_transform,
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
        regime_zscore_threshold=args.regime_zscore_threshold,
        regime_vol_multiplier=args.regime_vol_multiplier,
        regime_baseline_lag=(
            args.regime_baseline_lag
            if args.regime_baseline_lag is not None
            else spike_baseline_lag
        ),
        regime_bidirectional=args.regime_bidirectional,
        regime_valley_quantile=args.regime_valley_quantile,
        compare_regime_strategies=args.compare_regime_strategies,
        rolling_window_days=args.rolling_window_days,
        rolling_step_days=args.rolling_step_days,
        calibration_bins=args.calibration_bins,
        spike_penalty_multiplier=args.spike_penalty_multiplier,
        underprediction_multiplier=args.underprediction_multiplier,
    )


def _coerce_list(value: object) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
        return items
    return [value]


def config_from_dict(data: dict) -> Config:
    if not data or "input_csv" not in data:
        raise ValueError("Config must include input_csv.")

    target_market = str(data.get("target_market", "GDAM")).upper()
    market_spec = MARKET_SPECS[target_market]
    market_columns = {
        str(key).upper(): str(val)
        for key, val in (data.get("market_columns") or {}).items()
    }
    target_col = data.get("target_col") or market_columns.get(target_market) or "price"
    weather_cols = _coerce_list(data.get("weather_cols", "temp,solar,cloud,wind,humidity,rain"))
    weather_cols = [str(col) for col in weather_cols]

    target_lags = _coerce_list(data.get("target_lags", market_spec.target_lags))
    target_lags = [int(lag) for lag in target_lags]
    rolling_windows = _coerce_list(data.get("rolling_windows", market_spec.rolling_windows))
    rolling_windows = [int(window) for window in rolling_windows]
    cross_market_lags = _coerce_list(data.get("cross_market_lags", market_spec.cross_market_lags))
    cross_market_lags = [int(lag) for lag in cross_market_lags]

    lead_steps = int(data.get("lead_steps", market_spec.lead_steps))
    spike_baseline_lag = int(data.get("spike_baseline_lag", market_spec.spike_baseline_lag))
    spike_baseline_lag = max(spike_baseline_lag, lead_steps)
    if spike_baseline_lag not in target_lags:
        target_lags = sorted(set(target_lags + [spike_baseline_lag]))

    renewable_cols = _coerce_list(data.get("renewable_cols", []))
    renewable_cols = [str(col) for col in renewable_cols]

    regime_baseline_lag = int(data.get("regime_baseline_lag", spike_baseline_lag))
    regime_bidirectional = bool(data.get("regime_bidirectional", False))
    regime_valley_quantile_raw = data.get("regime_valley_quantile")
    target_transform = str(data.get("target_transform", "none")).lower()
    if target_transform == "none" and bool(data.get("use_log_target", False)):
        target_transform = "log1p"
    if target_transform not in {"none", "log1p", "asinh"}:
        raise ValueError(
            "target_transform must be one of: none, log1p, asinh"
        )

    regime_quantile = float(data.get("regime_quantile", 0.9))
    regime_extreme_quantile = float(data.get("regime_extreme_quantile", 0.98))
    regime_classes = int(data.get("regime_classes", 3))
    if regime_bidirectional:
        if regime_valley_quantile_raw is None:
            regime_valley_quantile = 1.0 - regime_quantile
        else:
            regime_valley_quantile = float(regime_valley_quantile_raw)
        regime_classes = 3
    else:
        regime_valley_quantile = (
            float(regime_valley_quantile_raw)
            if regime_valley_quantile_raw is not None
            else None
        )

    return Config(
        input_csv=Path(str(data["input_csv"])),
        output_dir=Path(str(data.get("output_dir", "outputs"))),
        datetime_col=str(data.get("datetime_col", "datetime")),
        target_market=target_market,
        target_col=str(target_col),
        market_columns=market_columns,
        lead_steps=lead_steps,
        target_lags=target_lags,
        rolling_windows=rolling_windows,
        cross_market_lags=cross_market_lags,
        spike_baseline_lag=spike_baseline_lag,
        renewable_cols=renewable_cols,
        buy_col=str(data.get("buy_col", "buy_mw")),
        sell_col=str(data.get("sell_col", "sell_mw")),
        solar_col=str(data.get("solar_col", "solar")),
        weather_cols=weather_cols,
        test_size=float(data.get("test_size", 0.2)),
        n_splits=int(data.get("n_splits", 5)),
        gbm_backend=str(data.get("gbm_backend", "lightgbm")),
        quantile_backend=str(data.get("quantile_backend", "lightgbm")),
        tune_gbm=bool(data.get("tune_gbm", True)),
        enable_spike_hybrid=bool(data.get("enable_spike_hybrid", False)),
        spike_threshold=float(data.get("spike_threshold", 50.0)),
        spike_adjustment=float(data.get("spike_adjustment", 0.3)),
        plot_points=int(data.get("plot_points", 500)),
        target_transform=target_transform,
        weight_quantile=float(data.get("weight_quantile", 0.9)),
        weight_multiplier=float(data.get("weight_multiplier", 3.0)),
        debug_fold=data.get("debug_fold"),
        regime_quantile=regime_quantile,
        regime_extreme_quantile=regime_extreme_quantile,
        regime_prob_threshold=float(data.get("regime_prob_threshold", 0.3)),
        regime_min_samples=int(data.get("regime_min_samples", 50)),
        regime_spike_weight=float(data.get("regime_spike_weight", 5.0)),
        regime_strategy=str(data.get("regime_strategy", "rolling_quantile")),
        regime_classes=regime_classes,
        regime_zscore_threshold=float(data.get("regime_zscore_threshold", 1.28)),
        regime_vol_multiplier=float(data.get("regime_vol_multiplier", 2.0)),
        regime_baseline_lag=regime_baseline_lag,
        regime_bidirectional=regime_bidirectional,
        regime_valley_quantile=regime_valley_quantile,
        compare_regime_strategies=bool(data.get("compare_regime_strategies", False)),
        rolling_window_days=int(data.get("rolling_window_days", 30)),
        rolling_step_days=int(data.get("rolling_step_days", 7)),
        calibration_bins=int(data.get("calibration_bins", 10)),
        spike_penalty_multiplier=float(data.get("spike_penalty_multiplier", 2.0)),
        underprediction_multiplier=float(data.get("underprediction_multiplier", 2.0)),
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


def transform_target(y_values: np.ndarray, target_transform: str) -> np.ndarray:
    if target_transform == "none":
        return y_values
    if target_transform == "log1p":
        if np.any(y_values < 0):
            raise ValueError("log1p target requested but negative values found.")
        return np.log1p(y_values)
    if target_transform == "asinh":
        return np.arcsinh(y_values)
    raise ValueError(f"Unsupported target_transform: {target_transform}")


def inverse_transform_target(y_values: np.ndarray, target_transform: str) -> np.ndarray:
    if target_transform == "none":
        return y_values
    if target_transform == "log1p":
        return np.expm1(y_values)
    if target_transform == "asinh":
        return np.sinh(y_values)
    raise ValueError(f"Unsupported target_transform: {target_transform}")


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
    target_market: str,
    target_col: str,
    market_columns: dict[str, str],
    lead_steps: int,
    target_lags: list[int],
    rolling_windows: list[int],
    cross_market_lags: list[int],
    renewable_cols: list[str],
    buy_col: str,
    sell_col: str,
    solar_col: str,
    weather_cols: list,
    market_policy: MarketPolicy,
) -> tuple[pd.DataFrame, list, dict[str, str]]:
    required = [datetime_col, target_col]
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

    target_lags = normalize_lags(target_lags, lead_steps)
    cross_market_lags = normalize_lags(cross_market_lags, lead_steps)

    safe_cols: dict[str, str] = {}
    feature_groups: dict[str, str] = {}

    def register_feature(name: str, group: str) -> None:
        feature_groups[name] = group

    def add_safe(col: str) -> None:
        safe_name = f"{col}_safe"
        df[safe_name] = df[col].shift(lead_steps)
        safe_cols[col] = safe_name

    if not renewable_cols:
        renewable_cols = infer_renewable_columns(df.columns.tolist())
    renewable_cols = [col for col in renewable_cols if col in df.columns]

    for col in [target_col, buy_col, sell_col, solar_col, *renewable_cols]:
        if col and col in df.columns:
            add_safe(col)

    weather_features = [col for col in weather_cols if col in df.columns]
    for col in weather_features:
        add_safe(col)

    cross_market_cols = {
        market: col
        for market, col in market_columns.items()
        if market != target_market
        and market in market_policy.allowed_cross_markets
        and col in df.columns
    }
    for col in cross_market_cols.values():
        add_safe(col)

    for lag in target_lags:
        df[f"price_lag_{lag}"] = df[target_col].shift(lag)
        register_feature(f"price_lag_{lag}", FEATURE_GROUP_TARGET_LAG)

    safe_price = df[safe_cols[target_col]]
    for window in rolling_windows:
        df[f"price_rolling_mean_{window}"] = safe_price.rolling(window).mean()
        df[f"price_rolling_std_{window}"] = safe_price.rolling(window).std()
        register_feature(f"price_rolling_mean_{window}", FEATURE_GROUP_TARGET_ROLL)
        register_feature(f"price_rolling_std_{window}", FEATURE_GROUP_TARGET_ROLL)

    if buy_col in safe_cols and sell_col in safe_cols:
        safe_sell = df[safe_cols[sell_col]].replace(0, np.nan)
        df["demand_supply_ratio"] = df[safe_cols[buy_col]] / (safe_sell + 1e-6)
        register_feature("demand_supply_ratio", FEATURE_GROUP_MARKET_STATE)

    if solar_col in safe_cols:
        df["solar_hour_interaction"] = df[safe_cols[solar_col]] * df["hour_sin"]
        register_feature("solar_hour_interaction", FEATURE_GROUP_RENEWABLE)

    cross_market_feature_cols = []
    for market, col in cross_market_cols.items():
        for lag in cross_market_lags:
            feature_name = f"{market.lower()}_price_lag_{lag}"
            df[feature_name] = df[col].shift(lag)
            cross_market_feature_cols.append(feature_name)
            register_feature(feature_name, FEATURE_GROUP_CROSS_LAG)

    spread_feature_cols = []
    spread_roll_feature_cols = []
    cross_market_vol_cols = []

    allowed_markets = {target_market} | set(market_policy.allowed_cross_markets)
    safe_market_cols = {
        market: safe_cols[col]
        for market, col in market_columns.items()
        if market in allowed_markets and col in safe_cols
    }
    markets = sorted(safe_market_cols.keys())
    for idx, market_a in enumerate(markets):
        for market_b in markets[idx + 1 :]:
            safe_a = df[safe_market_cols[market_a]]
            safe_b = df[safe_market_cols[market_b]]
            spread_name = f"{market_a.lower()}_{market_b.lower()}_spread"
            df[spread_name] = safe_a - safe_b
            spread_feature_cols.append(spread_name)
            register_feature(spread_name, FEATURE_GROUP_CROSS_SPREAD)
            for window in rolling_windows:
                mean_name = f"{spread_name}_roll_mean_{window}"
                std_name = f"{spread_name}_roll_std_{window}"
                df[mean_name] = df[spread_name].rolling(window).mean()
                df[std_name] = df[spread_name].rolling(window).std()
                spread_roll_feature_cols.extend([mean_name, std_name])
                register_feature(mean_name, FEATURE_GROUP_CROSS_SPREAD)
                register_feature(std_name, FEATURE_GROUP_CROSS_SPREAD)

    for market, safe_col in safe_market_cols.items():
        for window in rolling_windows:
            vol_name = f"{market.lower()}_vol_{window}"
            df[vol_name] = df[safe_col].rolling(window).std()
            cross_market_vol_cols.append(vol_name)
            register_feature(vol_name, FEATURE_GROUP_CROSS_VOL)

    renewable_feature_cols = []
    if renewable_cols:
        safe_renewables = [safe_cols[col] for col in renewable_cols if col in safe_cols]
        total_renewable = df[safe_renewables].sum(axis=1)
        df["renewable_total"] = total_renewable
        renewable_feature_cols.append("renewable_total")
        register_feature("renewable_total", FEATURE_GROUP_RENEWABLE)
        for col in renewable_cols:
            safe_col = safe_cols.get(col)
            if safe_col:
                ratio_name = f"{sanitize_feature_name(col)}_mix_ratio"
                df[ratio_name] = df[safe_col] / (total_renewable + 1e-6)
                renewable_feature_cols.append(ratio_name)
                register_feature(ratio_name, FEATURE_GROUP_RENEWABLE)
        if sell_col in safe_cols:
            df["renewable_supply_ratio"] = total_renewable / (df[safe_cols[sell_col]] + 1e-6)
            renewable_feature_cols.append("renewable_supply_ratio")
            register_feature("renewable_supply_ratio", FEATURE_GROUP_RENEWABLE)

    imbalance_feature_cols = []
    if buy_col in safe_cols and sell_col in safe_cols:
        df["market_imbalance"] = df[safe_cols[buy_col]] - df[safe_cols[sell_col]]
        df["market_imbalance_abs"] = df["market_imbalance"].abs()
        imbalance_feature_cols.extend(["market_imbalance", "market_imbalance_abs"])
        register_feature("market_imbalance", FEATURE_GROUP_MARKET_STATE)
        register_feature("market_imbalance_abs", FEATURE_GROUP_MARKET_STATE)
        for window in rolling_windows:
            mean_name = f"market_imbalance_roll_mean_{window}"
            std_name = f"market_imbalance_roll_std_{window}"
            df[mean_name] = df["market_imbalance"].rolling(window).mean()
            df[std_name] = df["market_imbalance"].rolling(window).std()
            imbalance_feature_cols.extend([mean_name, std_name])
            register_feature(mean_name, FEATURE_GROUP_MARKET_STATE)
            register_feature(std_name, FEATURE_GROUP_MARKET_STATE)
            ratio_mean = f"demand_supply_ratio_roll_mean_{window}"
            ratio_std = f"demand_supply_ratio_roll_std_{window}"
            df[ratio_mean] = df["demand_supply_ratio"].rolling(window).mean()
            df[ratio_std] = df["demand_supply_ratio"].rolling(window).std()
            imbalance_feature_cols.extend([ratio_mean, ratio_std])
            register_feature(ratio_mean, FEATURE_GROUP_MARKET_STATE)
            register_feature(ratio_std, FEATURE_GROUP_MARKET_STATE)

    feature_cols = [
        "hour",
        "weekday",
        "hour_sin",
        "hour_cos",
        *[f"price_lag_{lag}" for lag in target_lags],
        *[f"price_rolling_mean_{window}" for window in rolling_windows],
        *[f"price_rolling_std_{window}" for window in rolling_windows],
    ]
    for name in ["hour", "weekday", "hour_sin", "hour_cos"]:
        register_feature(name, FEATURE_GROUP_TEMPORAL)

    if buy_col in safe_cols:
        feature_cols.append(safe_cols[buy_col])
        register_feature(safe_cols[buy_col], FEATURE_GROUP_MARKET_STATE)
    if sell_col in safe_cols:
        feature_cols.append(safe_cols[sell_col])
        register_feature(safe_cols[sell_col], FEATURE_GROUP_MARKET_STATE)
    if "demand_supply_ratio" in df.columns:
        feature_cols.append("demand_supply_ratio")
    if "solar_hour_interaction" in df.columns:
        feature_cols.append("solar_hour_interaction")

    weather_safe = [safe_cols[col] for col in weather_features]
    feature_cols.extend(weather_safe)
    for col in weather_safe:
        register_feature(col, FEATURE_GROUP_WEATHER)
    feature_cols.extend(cross_market_feature_cols)
    feature_cols.extend(spread_feature_cols)
    feature_cols.extend(spread_roll_feature_cols)
    feature_cols.extend(cross_market_vol_cols)
    feature_cols.extend(renewable_feature_cols)
    feature_cols.extend(imbalance_feature_cols)

    feature_cols = list(dict.fromkeys(feature_cols))
    if target_col in feature_cols:
        feature_cols.remove(target_col)

    feature_cols = [
        col
        for col in feature_cols
        if feature_groups.get(col, FEATURE_GROUP_TARGET_LAG)
        in market_policy.allowed_groups
    ]

    df = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    return df, feature_cols, feature_groups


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
            # Small alpha improves convergence stability for QuantileRegressor.
            ("quantile", QuantileRegressor(quantile=quantile, alpha=1e-4)),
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
    zscore_threshold: float = 1.28,
    vol_multiplier: float = 2.0,
    baseline_lag: int = 1,
    bidirectional: bool = False,
    valley_quantile: float | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    if not bidirectional and q_ext <= q_med:
        raise ValueError("regime_extreme_quantile must be greater than regime_quantile")
    if bidirectional:
        if valley_quantile is None:
            valley_quantile = 1.0 - q_med
        if not 0.0 < valley_quantile < 1.0:
            raise ValueError("regime_valley_quantile must be between 0 and 1")
        if not 0.0 < q_med < 1.0:
            raise ValueError("regime_quantile must be between 0 and 1")
        if valley_quantile >= q_med:
            raise ValueError("regime_valley_quantile must be less than regime_quantile")
    y_series = pd.Series(y_series.values, index=y_series.index)
    prices = y_series.values
    labels = np.ones(len(prices), dtype=int) if bidirectional else np.zeros(len(prices), dtype=int)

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

    if strategy == "rolling":
        strategy = "rolling_quantile"

    # Use history-only rolling windows; never backward-fill to avoid leakage.
    history = y_series.shift(1)

    if strategy == "global":
        if bidirectional:
            t_low = np.percentile(prices, valley_quantile * 100)
            t_high = np.percentile(prices, q_med * 100)
            thresh_low = pd.Series(t_low, index=y_series.index)
            thresh_high = pd.Series(t_high, index=y_series.index)
        else:
            tmed = np.percentile(prices, q_med * 100)
            text = np.percentile(prices, q_ext * 100)
            thresh_med = pd.Series(tmed, index=y_series.index)
            thresh_ext = pd.Series(text, index=y_series.index)
    elif strategy == "daily":
        if datetime_series is None:
            raise ValueError("datetime_series is required for daily thresholds")
        dates = pd.to_datetime(datetime_series).dt.date
        df = pd.DataFrame({"price": prices, "date": dates}, index=y_series.index)
        if bidirectional:
            thresh_low = df.groupby("date")["price"].transform(
                lambda s: s.quantile(valley_quantile)
            )
            thresh_high = df.groupby("date")["price"].transform(lambda s: s.quantile(q_med))
        else:
            thresh_med = df.groupby("date")["price"].transform(lambda s: s.quantile(q_med))
            thresh_ext = df.groupby("date")["price"].transform(lambda s: s.quantile(q_ext))
            tmed = thresh_med.values
            text = thresh_ext.values
    elif strategy == "rolling_quantile":
        roll = history.rolling(window=window_size, min_periods=min_periods)
        if bidirectional:
            thresh_low = roll.quantile(valley_quantile)
            thresh_high = roll.quantile(q_med)
        else:
            thresh_med = roll.quantile(q_med)
            thresh_ext = roll.quantile(q_ext)
            tmed = thresh_med.values
            text = thresh_ext.values
    elif strategy == "zscore":
        roll = history.rolling(window=window_size, min_periods=min_periods)
        mean_s = roll.mean()
        std_s = roll.std()
        if bidirectional:
            thresh_low = mean_s - zscore_threshold * std_s
            thresh_high = mean_s + zscore_threshold * std_s
        else:
            z_ext = max(zscore_threshold * 1.6, zscore_threshold + 0.5)
            thresh_med = mean_s + zscore_threshold * std_s
            thresh_ext = mean_s + z_ext * std_s
            tmed = thresh_med.values
            text = thresh_ext.values
    elif strategy == "vol_adj":
        roll = history.rolling(window=window_size, min_periods=min_periods)
        std_s = roll.std()
        baseline = y_series.shift(max(1, int(baseline_lag)))
        if bidirectional:
            thresh_low = baseline - vol_multiplier * std_s
            thresh_high = baseline + vol_multiplier * std_s
        else:
            vol_ext = max(vol_multiplier * 1.6, vol_multiplier + 0.5)
            thresh_med = baseline + vol_multiplier * std_s
            thresh_ext = baseline + vol_ext * std_s
            tmed = thresh_med.values
            text = thresh_ext.values
    elif strategy == "hybrid":
        roll = history.rolling(window=window_size, min_periods=min_periods)
        quant_med = roll.quantile(q_med)
        quant_ext = roll.quantile(q_ext)
        quant_low = roll.quantile(valley_quantile) if bidirectional else None
        mean_s = roll.mean()
        std_s = roll.std()
        z_ext = max(zscore_threshold * 1.6, zscore_threshold + 0.5)
        z_med = mean_s + zscore_threshold * std_s
        z_high = mean_s + z_ext * std_s
        z_low = mean_s - zscore_threshold * std_s if bidirectional else None
        baseline = y_series.shift(max(1, int(baseline_lag)))
        vol_ext = max(vol_multiplier * 1.6, vol_multiplier + 0.5)
        vol_med = baseline + vol_multiplier * std_s
        vol_high = baseline + vol_ext * std_s
        if bidirectional:
            vol_low = baseline - vol_multiplier * std_s
            thresh_low = pd.concat([quant_low, z_low, vol_low], axis=1).max(axis=1)
            thresh_high = pd.concat([quant_med, z_med, vol_med], axis=1).min(axis=1)
        else:
            thresh_med = pd.concat([quant_med, z_med, vol_med], axis=1).min(axis=1)
            thresh_ext = pd.concat([quant_ext, z_high, vol_high], axis=1).min(axis=1)
            tmed = thresh_med.values
            text = thresh_ext.values
    else:
        raise ValueError(f"Unknown regime strategy: {strategy}")

    if bidirectional:
        if isinstance(thresh_low, pd.Series) and isinstance(thresh_high, pd.Series):
            aligned = thresh_low.notna() & thresh_high.notna()
            low_vals = thresh_low[aligned].values
            high_vals = thresh_high[aligned].values
            thresh_low = thresh_low.copy()
            thresh_high = thresh_high.copy()
            thresh_low[aligned] = np.minimum(low_vals, high_vals)
            thresh_high[aligned] = np.maximum(low_vals, high_vals)
        t_low = thresh_low.values
        t_high = thresh_high.values
        valid_low = ~np.isnan(t_low)
        valid_high = ~np.isnan(t_high)
        labels[valid_low & (prices < t_low)] = 0
        labels[valid_high & (prices > t_high)] = 2
        return pd.Series(labels, index=y_series.index), thresh_low, thresh_high

    if isinstance(thresh_med, pd.Series) and isinstance(thresh_ext, pd.Series):
        monotonic_mask = thresh_med.notna() & thresh_ext.notna()
        thresh_ext = thresh_ext.copy()
        thresh_ext[monotonic_mask] = np.maximum(
            thresh_ext[monotonic_mask], thresh_med[monotonic_mask]
        )
        tmed = thresh_med.values
        text = thresh_ext.values

    valid_med = ~np.isnan(tmed)
    labels[valid_med & (prices > tmed)] = 1
    if classes > 2:
        valid_ext = ~np.isnan(text)
        labels[valid_ext & (prices > text)] = 2

    return pd.Series(labels, index=y_series.index), thresh_med, thresh_ext


def resolve_regime_label_names(regime_bidirectional: bool, regime_classes: int) -> list[str]:
    if regime_bidirectional:
        return ["Valley", "Normal", "Spike"]
    return ["Normal", "Spike"] if regime_classes == 2 else ["Normal", "Medium", "Extreme"]



def blend_predictions(spike_prob: np.ndarray, normal_pred: np.ndarray, spike_pred: np.ndarray) -> np.ndarray:
    return (1.0 - spike_prob) * normal_pred + spike_prob * spike_pred


def compute_regime_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    spike_prob: np.ndarray,
    spike_threshold: float,
    prob_threshold: float,
    valley_threshold: np.ndarray | None = None,
    pred_labels: np.ndarray | None = None,
    bidirectional: bool = False,
) -> dict:
    def subset_metrics(name: str, mask: np.ndarray) -> dict:
        if mask.sum() == 0:
            return {
                f"mae_{name}": np.nan,
                f"smape_{name}": np.nan,
                f"r2_{name}": np.nan,
                f"count_{name}": int(mask.sum()),
            }
        mae = float(mean_absolute_error(y_true[mask], y_pred[mask]))
        smape_val = float(smape(y_true[mask], y_pred[mask]))
        r2_val = float(r2_score(y_true[mask], y_pred[mask])) if mask.sum() > 1 else np.nan
        return {
            f"mae_{name}": mae,
            f"smape_{name}": smape_val,
            f"r2_{name}": r2_val,
            f"count_{name}": int(mask.sum()),
        }

    threshold_high = np.asarray(spike_threshold, dtype=float)
    threshold_high = np.where(np.isnan(threshold_high), np.inf, threshold_high)
    true_spike = y_true > threshold_high

    if valley_threshold is not None:
        threshold_low = np.asarray(valley_threshold, dtype=float)
        threshold_low = np.where(np.isnan(threshold_low), -np.inf, threshold_low)
        true_valley = y_true < threshold_low
        true_normal = ~(true_spike | true_valley)
    else:
        true_valley = None
        true_normal = ~true_spike

    pred_spike = spike_prob > prob_threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_spike.astype(int),
        pred_spike.astype(int),
        average="binary",
        zero_division=0,
    )

    spike_rate = float(true_spike.mean())
    pred_spike_rate = float(pred_spike.mean())
    spike_prob_mean = float(np.mean(spike_prob))
    spike_prob_p90 = float(np.percentile(spike_prob, 90))
    spike_prob_p99 = float(np.percentile(spike_prob, 99))

    metrics = {
        "spike_rate": spike_rate,
        "pred_spike_rate": pred_spike_rate,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "spike_prob_mean": spike_prob_mean,
        "spike_prob_p90": spike_prob_p90,
        "spike_prob_p99": spike_prob_p99,
    }
    metrics.update(subset_metrics("spike", true_spike))
    metrics.update(subset_metrics("normal", true_normal))

    if true_valley is not None:
        metrics.update(subset_metrics("valley", true_valley))
        if pred_labels is not None and bidirectional:
            pred_valley = pred_labels == 0
            v_prec, v_rec, v_f1, _ = precision_recall_fscore_support(
                true_valley.astype(int),
                pred_valley.astype(int),
                average="binary",
                zero_division=0,
            )
            metrics["valley_precision"] = float(v_prec)
            metrics["valley_recall"] = float(v_rec)
            metrics["valley_f1"] = float(v_f1)
    return metrics


def train_regime_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    datetime_series: pd.Series | None,
    backend: str,
    model_params: dict,
    target_transform: str,
    weight_quantile: float,
    weight_multiplier: float,
    regime_quantile: float,
    regime_extreme_quantile: float,
    min_spike_samples: int,
    regime_spike_weight: float,
    regime_strategy: str,
    regime_classes: int,
    rolling_window_days: int,
    regime_zscore_threshold: float,
    regime_vol_multiplier: float,
    regime_baseline_lag: int,
    regime_bidirectional: bool,
    regime_valley_quantile: float | None,
) -> tuple[Pipeline, object, object, object, pd.Series, pd.Series, bool]:
    regime_labels, thresh_low, thresh_high = compute_dynamic_labels(
        y_train,
        datetime_series=datetime_series,
        strategy=regime_strategy,
        q_med=regime_quantile,
        q_ext=regime_extreme_quantile,
        classes=regime_classes,
        rolling_window_days=rolling_window_days,
        zscore_threshold=regime_zscore_threshold,
        vol_multiplier=regime_vol_multiplier,
        baseline_lag=regime_baseline_lag,
        bidirectional=regime_bidirectional,
        valley_quantile=regime_valley_quantile,
    )

    if pd.Series(regime_labels).nunique() < 2:
        classifier = DummyClassifier(strategy="most_frequent")
        classifier.fit(X_train, regime_labels)
    else:
        classifier = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])
        classifier.fit(X_train, regime_labels)

    low_mask = regime_labels == 0
    mid_mask = regime_labels == 1
    high_mask = regime_labels == 2

    low_model = build_gbm_model(backend, model_params)
    mid_model = build_gbm_model(backend, model_params)
    high_model = build_gbm_model(backend, model_params)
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
            transform_target(y_sub.values, target_transform),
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

    spike_fallback = False
    if regime_bidirectional:
        if mid_mask.sum() < min_spike_samples:
            mid_model = copy.deepcopy(global_model)
        else:
            fit_subset(mid_model, X_train[mid_mask], y_train[mid_mask])

        if low_mask.sum() < min_spike_samples:
            low_model = copy.deepcopy(mid_model)
            spike_fallback = True
        else:
            low_weights = np.where(low_mask, regime_spike_weight, 1.0)
            fit_subset(low_model, X_train, y_train, low_weights)

        if high_mask.sum() < min_spike_samples:
            high_model = copy.deepcopy(mid_model)
            spike_fallback = True
        else:
            high_weights = np.where(high_mask, regime_spike_weight, 1.0)
            fit_subset(high_model, X_train, y_train, high_weights)
    else:
        if low_mask.sum() < min_spike_samples:
            low_model = copy.deepcopy(global_model)
        else:
            fit_subset(low_model, X_train[low_mask], y_train[low_mask])

        if mid_mask.sum() < min_spike_samples:
            mid_model = copy.deepcopy(low_model)
            spike_fallback = True
        else:
            mid_weights = np.where(mid_mask, regime_spike_weight, 1.0)
            fit_subset(mid_model, X_train, y_train, mid_weights)

        if high_mask.sum() < min_spike_samples:
            high_model = copy.deepcopy(mid_model)
        else:
            high_weights = np.where(high_mask, regime_spike_weight * 2.0, 1.0)
            fit_subset(high_model, X_train, y_train, high_weights)

    return (
        classifier,
        low_model,
        mid_model,
        high_model,
        thresh_low,
        thresh_high,
        spike_fallback,
    )


def predict_regime(
    X: pd.DataFrame,
    classifier: Pipeline,
    low_model: object,
    mid_model: object,
    high_model: object,
    prob_threshold: float,
    target_transform: str,
    regime_bidirectional: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs = classifier.predict_proba(X)
    classes = getattr(classifier, "classes_", np.array([0]))

    pred_low = inverse_transform_target(low_model.predict(X), target_transform)
    pred_mid = inverse_transform_target(mid_model.predict(X), target_transform)
    pred_high = inverse_transform_target(high_model.predict(X), target_transform)

    def class_prob(target: int) -> np.ndarray:
        if probs.shape[1] == 1:
            if target in classes and classes[0] == target:
                return np.ones_like(pred_low)
            return np.zeros_like(pred_low)
        if target not in classes:
            return np.zeros_like(pred_low)
        idx = int(np.where(classes == target)[0][0])
        return probs[:, idx]

    if regime_bidirectional:
        low_prob = class_prob(0)
        mid_prob = class_prob(1)
        spike_prob = class_prob(2)
        preds = low_prob * pred_low + mid_prob * pred_mid + spike_prob * pred_high
    else:
        normal_prob = class_prob(0)
        med_prob = class_prob(1)
        ext_prob = class_prob(2)
        spike_prob = med_prob + ext_prob
        preds = normal_prob * pred_low + med_prob * pred_mid + ext_prob * pred_high

    use_spike = spike_prob > prob_threshold
    return preds, spike_prob, use_spike


def time_series_cv_metrics(
    model: object,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    model_name: str,
    target_transform: str,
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
            transform_target(y_train_raw.values, target_transform),
            index=y_train_raw.index,
        )
        fit_with_weights(model_clone, X.iloc[train_idx], y_train_trans, weights)
        preds_trans = model_clone.predict(X.iloc[val_idx])
        preds = inverse_transform_target(preds_trans, target_transform)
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
    target_transform: str,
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
    regime_zscore_threshold: float,
    regime_vol_multiplier: float,
    regime_baseline_lag: int,
    regime_bidirectional: bool,
    regime_valley_quantile: float | None,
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

        classifier, low_model, mid_model, high_model, thresh_low, thresh_high, spike_fallback = train_regime_models(
            X_train,
            y_train,
            timestamps.iloc[train_idx],
            backend,
            model_params,
            target_transform,
            weight_quantile,
            weight_multiplier,
            regime_quantile,
            regime_extreme_quantile,
            regime_min_samples,
            regime_spike_weight,
            regime_strategy,
            regime_classes,
            rolling_window_days,
            regime_zscore_threshold,
            regime_vol_multiplier,
            regime_baseline_lag,
            regime_bidirectional,
            regime_valley_quantile,
        )

        preds, spike_prob, use_spike = predict_regime(
            X_val,
            classifier,
            low_model,
            mid_model,
            high_model,
            regime_prob_threshold,
            target_transform,
            regime_bidirectional,
        )
        metrics = evaluate_predictions(y_val.values, preds)
        metrics["fold"] = fold
        metrics["model"] = "Regime"
        rows.append(metrics)

        _, thresh_low_val, thresh_high_val = compute_dynamic_labels(
            y_val,
            datetime_series=timestamps.iloc[val_idx],
            strategy=regime_strategy,
            q_med=regime_quantile,
            q_ext=regime_extreme_quantile,
            classes=regime_classes,
            rolling_window_days=rolling_window_days,
            zscore_threshold=regime_zscore_threshold,
            vol_multiplier=regime_vol_multiplier,
            baseline_lag=regime_baseline_lag,
            bidirectional=regime_bidirectional,
            valley_quantile=regime_valley_quantile,
        )
        pred_labels = classifier.predict(X_val)
        diag = compute_regime_diagnostics(
            y_val.values,
            preds,
            spike_prob,
            thresh_high_val.values,
            regime_prob_threshold,
            valley_threshold=thresh_low_val.values if regime_bidirectional else None,
            pred_labels=pred_labels,
            bidirectional=regime_bidirectional,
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
    target_transform: str,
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
            target_transform,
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
    target_transform: str,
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
        transform_target(y_train.values, target_transform),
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
    target_col: str,
    spike_baseline_lag: int,
    threshold: float,
    adjustment: float,
) -> tuple[np.ndarray, Pipeline]:
    baseline_col = f"price_lag_{spike_baseline_lag}"
    if baseline_col not in train_df.columns:
        raise ValueError(
            f"Missing baseline lag feature '{baseline_col}' for spike hybrid."
        )
    spike_label = (
        train_df[target_col] > train_df[baseline_col] + threshold
    ).astype(int)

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
    target_transform: str,
    weight_quantile: float,
    weight_multiplier: float,
    regime_quantile: float,
    regime_extreme_quantile: float,
    regime_min_samples: int,
    regime_spike_weight: float,
    regime_classes: int,
    rolling_window_days: int,
    regime_zscore_threshold: float,
    regime_vol_multiplier: float,
    regime_baseline_lag: int,
    regime_bidirectional: bool,
    regime_valley_quantile: float | None,
) -> pd.DataFrame:
    strategies = ["rolling_quantile", "zscore", "vol_adj", "hybrid"]
    label_names = resolve_regime_label_names(regime_bidirectional, regime_classes)
    rows = []

    for strategy in strategies:
        (
            clf,
            low_model,
            mid_model,
            high_model,
            _,
            _,
            fallback,
        ) = train_regime_models(
            X_train,
            y_train,
            train_times,
            backend,
            model_params,
            target_transform,
            weight_quantile,
            weight_multiplier,
            regime_quantile,
            regime_extreme_quantile,
            regime_min_samples,
            regime_spike_weight,
            strategy,
            regime_classes,
            rolling_window_days,
            regime_zscore_threshold,
            regime_vol_multiplier,
            regime_baseline_lag,
            regime_bidirectional,
            regime_valley_quantile,
        )
        preds, spike_prob, _ = predict_regime(
            X_test,
            clf,
            low_model,
            mid_model,
            high_model,
            prob_threshold=0.0,
            target_transform=target_transform,
            regime_bidirectional=regime_bidirectional,
        )
        true_labels, thresh_low, thresh_high = compute_dynamic_labels(
            y_test,
            datetime_series=test_times,
            strategy=strategy,
            q_med=regime_quantile,
            q_ext=regime_extreme_quantile,
            classes=regime_classes,
            rolling_window_days=rolling_window_days,
            zscore_threshold=regime_zscore_threshold,
            vol_multiplier=regime_vol_multiplier,
            baseline_lag=regime_baseline_lag,
            bidirectional=regime_bidirectional,
            valley_quantile=regime_valley_quantile,
        )
        pred_labels = clf.predict(X_test)

        metrics = evaluate_predictions(y_test.values, preds)
        if regime_bidirectional:
            spike_rate = float((true_labels.values == 2).mean())
            pred_spike_rate = float((pred_labels == 2).mean())
            valley_rate = float((true_labels.values == 0).mean())
            pred_valley_rate = float((pred_labels == 0).mean())
            metrics.update(
                {
                    "strategy": strategy,
                    "spike_rate": spike_rate,
                    "pred_spike_rate": pred_spike_rate,
                    "valley_rate": valley_rate,
                    "pred_valley_rate": pred_valley_rate,
                    "spike_prob_mean": float(np.mean(spike_prob)),
                    "spike_fallback": bool(fallback),
                }
            )
        else:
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
            thresh_low.values,
            thresh_high.values,
            label_names=label_names,
            filename="spike_timeline_true.png",
        )
        plot_spike_timeline(
            strat_dir,
            test_times,
            y_test.values,
            pred_labels,
            thresh_low.values,
            thresh_high.values,
            label_names=label_names,
            filename="spike_timeline_pred.png",
        )

    return pd.DataFrame(rows)


def run_pipeline(config: Config) -> None:
    df = pd.read_csv(config.input_csv)
    market_policy = resolve_market_policy(config.target_market)
    market_columns = resolve_market_columns(
        df.columns.tolist(),
        config.target_market,
        config.target_col,
        config.market_columns,
    )
    target_col = market_columns[config.target_market]
    df, feature_cols, feature_groups = feature_engineering(
        df,
        datetime_col=config.datetime_col,
        target_market=config.target_market,
        target_col=target_col,
        market_columns=market_columns,
        lead_steps=config.lead_steps,
        target_lags=config.target_lags,
        rolling_windows=config.rolling_windows,
        cross_market_lags=config.cross_market_lags,
        renewable_cols=config.renewable_cols,
        buy_col=config.buy_col,
        sell_col=config.sell_col,
        solar_col=config.solar_col,
        weather_cols=config.weather_cols,
        market_policy=market_policy,
    )

    train_df, test_df = time_train_test_split(df, config.test_size)

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_catalog = pd.DataFrame(
        [
            {
                "feature": name,
                "group": feature_groups.get(name, FEATURE_GROUP_TARGET_LAG),
                "allowed": name in feature_cols,
            }
            for name in sorted(feature_groups.keys())
        ]
    )
    feature_catalog.to_csv(output_dir / "feature_catalog.csv", index=False)

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    huber_model = build_huber_model()
    cv_huber = time_series_cv_metrics(
        huber_model,
        X_train,
        y_train,
        config.n_splits,
        "Huber",
        config.target_transform,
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
            config.target_transform,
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
        config.target_transform,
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
        config.target_transform,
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
        config.target_transform,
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
        config.regime_zscore_threshold,
        config.regime_vol_multiplier,
        config.regime_baseline_lag,
        config.regime_bidirectional,
        config.regime_valley_quantile,
        config.debug_fold,
    )

    weights = build_sample_weights_configured(
        y_train.values,
        quantile=config.weight_quantile,
        high_weight=config.weight_multiplier,
    )
    y_train_trans = pd.Series(
        transform_target(y_train.values, config.target_transform),
        index=y_train.index,
    )
    fit_with_weights(huber_model, X_train, y_train_trans, weights)
    fit_with_weights(gbm_model, X_train, y_train_trans, weights)
    gbm_model_unweighted.fit(X_train, y_train_trans)

    preds_huber = inverse_transform_target(huber_model.predict(X_test), config.target_transform)
    preds_gbm = inverse_transform_target(gbm_model.predict(X_test), config.target_transform)
    preds_gbm_unweighted = inverse_transform_target(
        gbm_model_unweighted.predict(X_test),
        config.target_transform,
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
            target_col,
            config.spike_baseline_lag,
            config.spike_threshold,
            config.spike_adjustment,
        )
        preds["Hybrid"] = hybrid_preds

    (
        classifier,
        low_model,
        mid_model,
        high_model,
        _,
        _,
        regime_fallback,
    ) = train_regime_models(
        X_train,
        y_train,
        train_df[config.datetime_col],
        gbm_backend,
        gbm_params,
        config.target_transform,
        config.weight_quantile,
        config.weight_multiplier,
        config.regime_quantile,
        config.regime_extreme_quantile,
        config.regime_min_samples,
        config.regime_spike_weight,
        config.regime_strategy,
        config.regime_classes,
        config.rolling_window_days,
        config.regime_zscore_threshold,
        config.regime_vol_multiplier,
        config.regime_baseline_lag,
        config.regime_bidirectional,
        config.regime_valley_quantile,
    )
    regime_preds, regime_prob, regime_use_spike = predict_regime(
        X_test,
        classifier,
        low_model,
        mid_model,
        high_model,
        config.regime_prob_threshold,
        config.target_transform,
        config.regime_bidirectional,
    )
    preds["Regime"] = regime_preds
    pred_low = inverse_transform_target(low_model.predict(X_test), config.target_transform)
    pred_mid = inverse_transform_target(mid_model.predict(X_test), config.target_transform)
    pred_high = inverse_transform_target(high_model.predict(X_test), config.target_transform)
    regime_label_pred = classifier.predict(X_test)
    regime_hard_preds = np.select(
        [regime_label_pred == 0, regime_label_pred == 1, regime_label_pred == 2],
        [pred_low, pred_mid, pred_high],
        default=pred_low,
    )
    preds["Regime_Hard"] = regime_hard_preds
    regime_label_true, regime_thresh_low, regime_thresh_high = compute_dynamic_labels(
        y_test,
        datetime_series=test_df[config.datetime_col],
        strategy=config.regime_strategy,
        q_med=config.regime_quantile,
        q_ext=config.regime_extreme_quantile,
        classes=config.regime_classes,
        rolling_window_days=config.rolling_window_days,
        zscore_threshold=config.regime_zscore_threshold,
        vol_multiplier=config.regime_vol_multiplier,
        baseline_lag=config.regime_baseline_lag,
        bidirectional=config.regime_bidirectional,
        valley_quantile=config.regime_valley_quantile,
    )
    regime_holdout_diag = compute_regime_diagnostics(
        y_test.values,
        regime_preds,
        regime_prob,
        regime_thresh_high.values,
        config.regime_prob_threshold,
        valley_threshold=regime_thresh_low.values if config.regime_bidirectional else None,
        pred_labels=regime_label_pred,
        bidirectional=config.regime_bidirectional,
    )
    label_names = resolve_regime_label_names(config.regime_bidirectional, config.regime_classes)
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
        regime_thresh_low.values,
        regime_thresh_high.values,
        label_names=label_names,
        filename=f"spike_timeline_true_{config.regime_strategy}.png",
    )
    plot_spike_timeline(
        output_dir,
        test_df[config.datetime_col],
        y_test.values,
        regime_label_pred,
        regime_thresh_low.values,
        regime_thresh_high.values,
        label_names=label_names,
        filename=f"spike_timeline_pred_{config.regime_strategy}.png",
    )

    quantile_models = train_quantile_models(
        quantile_backend,
        X_train,
        y_train,
        [0.5, 0.9],
        config.target_transform,
        config.weight_quantile,
        config.weight_multiplier,
    )
    p50 = inverse_transform_target(quantile_models[0.5].predict(X_test), config.target_transform)
    p90 = inverse_transform_target(quantile_models[0.9].predict(X_test), config.target_transform)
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
        if not config.regime_bidirectional and config.regime_extreme_quantile <= rq:
            raise ValueError(
                "regime_extreme_quantile must be greater than regime_quantile in sweep"
            )
        sweep_valley_quantile = (
            config.regime_valley_quantile
            if config.regime_valley_quantile is not None
            else 1.0 - rq
        )
        (
            clf_s,
            low_s,
            mid_s,
            high_s,
            thresh_low_s,
            _,
            fallback_s,
        ) = train_regime_models(
            X_train,
            y_train,
            train_df[config.datetime_col],
            gbm_backend,
            gbm_params,
            config.target_transform,
            config.weight_quantile,
            config.weight_multiplier,
            rq,
            config.regime_extreme_quantile,
            config.regime_min_samples,
            config.regime_spike_weight,
            config.regime_strategy,
            config.regime_classes,
            config.rolling_window_days,
            config.regime_zscore_threshold,
            config.regime_vol_multiplier,
            config.regime_baseline_lag,
            config.regime_bidirectional,
            sweep_valley_quantile,
        )
        preds_s, prob_s, _ = predict_regime(
            X_test,
            clf_s,
            low_s,
            mid_s,
            high_s,
            config.regime_prob_threshold,
            config.target_transform,
            config.regime_bidirectional,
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
        _, thresh_low_test, thresh_high_test = compute_dynamic_labels(
            y_test,
            datetime_series=test_df[config.datetime_col],
            strategy=config.regime_strategy,
            q_med=rq,
            q_ext=config.regime_extreme_quantile,
            classes=config.regime_classes,
            rolling_window_days=config.rolling_window_days,
            zscore_threshold=config.regime_zscore_threshold,
            vol_multiplier=config.regime_vol_multiplier,
            baseline_lag=config.regime_baseline_lag,
            bidirectional=config.regime_bidirectional,
            valley_quantile=sweep_valley_quantile,
        )
        pred_labels_s = clf_s.predict(X_test)
        diag = compute_regime_diagnostics(
            y_test.values,
            preds_s,
            prob_s,
            thresh_high_test.values,
            config.regime_prob_threshold,
            valley_threshold=thresh_low_test.values if config.regime_bidirectional else None,
            pred_labels=pred_labels_s,
            bidirectional=config.regime_bidirectional,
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
            "regime_threshold_med": regime_thresh_low.values,
            "regime_threshold_ext": regime_thresh_high.values,
            "regime_threshold_low": regime_thresh_low.values,
            "regime_threshold_high": regime_thresh_high.values,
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
    true_spike = (
        (regime_label_true.values == 2)
        if config.regime_bidirectional
        else (regime_label_true.values > 0)
    ).astype(int)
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
            config.target_transform,
            config.weight_quantile,
            config.weight_multiplier,
            config.regime_quantile,
            config.regime_extreme_quantile,
            config.regime_min_samples,
            config.regime_spike_weight,
            config.regime_classes,
            config.rolling_window_days,
            config.regime_zscore_threshold,
            config.regime_vol_multiplier,
            config.regime_baseline_lag,
            config.regime_bidirectional,
            config.regime_valley_quantile,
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
