# IEX Electricity Price Forecasting

Machine learning pipeline for short-term electricity price forecasting across the Indian Energy Exchange (IEX) Day-Ahead Market (DAM), Green Day-Ahead Market (GDAM), and Real-Time Market (RTM).

## Overview

This project builds and evaluates market-specific forecasting models using XGBoost and LightGBM. Each market is trained independently using a chronological split to preserve time order and avoid look-ahead bias.

The pipeline includes:
- Historical IEX price analysis across DAM, GDAM, and RTM
- Time-based, lag, rolling, weather, bid/demand, and cyclical features
- XGBoost and LightGBM model training
- Hyperparameter tuning and early stopping
- Baseline comparison
- Error, residual, and feature-importance analysis
- Confidence intervals using quantile regression

## Dataset & Training Setup

| Item | Configuration |
|---|---|
| Markets | DAM, GDAM, RTM |
| Data Split | 70% Train / 15% Validation / 15% Test |
| Features | 24 per market |
| Training Samples | ~100,000 per market |
| Validation Samples | ~21,000 per market |
| Test Samples | ~21,000 per market |
| Models | XGBoost, LightGBM |
| Hyperparameter Search | Optuna |
| Early Stopping | 50 rounds |
| Forecast Horizon | 96 lead steps |

## Model Performance

| Market | Best Model | MAE | RMSE | MAPE | R² |
|---|---|---:|---:|---:|---:|
| DAM | LightGBM | 464.41 | 872.81 | 15.60% | 0.8533 |
| GDAM | LightGBM | 452.64 | 865.12 | 14.88% | 0.8558 |
| RTM | XGBoost | **400.83** | **762.39** | **11.91%** | **0.8886** |

## Best Overall Model

The best-performing model was **XGBoost on RTM**, achieving:
- **R² = 0.8886**
- **MAPE = 11.91%**
- **MAE = 400.83/MWh**
- **RMSE = 762.39/MWh**

The RTM model also improved MAE over the previous-day baseline from **497.75/MWh to 400.83/MWh**.

## Methodology

### 1. Data Preparation
- Preserve chronological ordering
- Split into train, validation, and test sets
- Prepare market-specific datasets for DAM, GDAM, and RTM

### 2. Feature Engineering
- Price lag features
- Rolling statistics
- Cyclical time features
- Weather variables
- Market bid and demand features

### 3. Model Training
- Train XGBoost and LightGBM independently for each market
- Use validation performance for model selection
- Apply early stopping to reduce overfitting

### 4. Hyperparameter Tuning
Hyperparameters are tuned using **Optuna**, with validation MAE as the optimization objective.

### 5. Evaluation
Models are evaluated using:
- MAE
- RMSE
- MAPE
- R²
- Residual analysis
- Error distribution
- Feature importance
- Baseline comparison

## Baseline Comparison

Two simple baselines are used:
- **Previous-Day Baseline** — price from the same 15-minute block on the previous day
- **Rolling-Mean Baseline** — 7-day rolling average for each block

For RTM, the previous-day baseline recorded an MAE of **497.75/MWh**, while the final XGBoost model reduced it to **400.83/MWh**.

## Feature Importance

The models use **24 features per market**. Important predictors include:
- Previous-day price lag
- Recent rolling price statistics
- Time-based features
- Market bid/demand information
- Weather variables

## Confidence Intervals

Quantile regression is used to generate **80% and 90% confidence intervals** around point forecasts, helping quantify prediction uncertainty.

## Key Findings

- LightGBM performed best for DAM and GDAM.
- XGBoost performed best for RTM.
- RTM achieved the strongest overall performance with **R² = 0.8886**.
- Mean and median errors remained close to zero, indicating limited systematic bias.
- Forecast errors increased during highly volatile evening peak-demand periods.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Optuna
- Matplotlib

## Project Workflow

```text
Raw IEX Data
     |
     v
Data Cleaning & Preparation
     |
     v
Feature Engineering
     |
     v
70/15/15 Chronological Split
     |
     v
XGBoost / LightGBM Training
     |
     v
Hyperparameter Tuning
     |
     v
Model Evaluation & Selection
     |
     v
Forecasts + Error Analysis + Confidence Intervals
```

## Summary

This project demonstrates an end-to-end machine learning workflow for electricity price forecasting across multiple IEX markets, with the strongest performance obtained on RTM using XGBoost.
