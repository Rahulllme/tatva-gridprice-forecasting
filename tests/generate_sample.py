import numpy as np
import pandas as pd
from pathlib import Path

out_dir = Path('data/processed')
out_dir.mkdir(parents=True, exist_ok=True)

n = 120
rng = pd.date_range('2025-01-01', periods=n, freq='h')
phase = np.linspace(0, 6.28 * 12, n)
base = 5000 + 1800 * np.sin(phase) + 700 * np.sin(phase * 2.5)
noise = np.random.RandomState(42).normal(scale=220, size=n)

spike_mask = (np.arange(n) % 12 == 0).astype(float)
valley_mask = (np.arange(n) % 18 == 9).astype(float)

dam = base + noise + spike_mask * 2500 - valley_mask * 2200
gdam = base * 0.98 + np.random.RandomState(1).normal(scale=200, size=n) + spike_mask * 1800 - valley_mask * 1500
rtm = base * 0.9 + np.random.RandomState(2).normal(scale=280, size=n) + spike_mask * 1200 - valley_mask * 900

df = pd.DataFrame({'datetime': rng, 'dam_price': dam, 'gdam_price': gdam, 'rtm_price': rtm,
                   'buy_mw': np.random.uniform(100, 500, n), 'sell_mw': np.random.uniform(100, 500, n),
                   'solar': np.clip(1000 * np.sin(np.linspace(0, 3.14 * 6, n)) + 1000, 0, None),
                   'temp': 20 + 5 * np.sin(np.linspace(0, 6.28 * 2, n))})

sample_path = out_dir / 'test_sample.csv'
df.to_csv(sample_path, index=False)
print('Wrote', sample_path)

# write a small config with short windows/lags for fast testing
cfg = Path('configs/test_short_rtm.yaml')
cfg.write_text('\n'.join([
    'input_csv: data/processed/test_sample.csv',
    'output_dir: outputs/test_rtm_smoke',
    'datetime_col: datetime',
    'target_market: RTM',
    'target_col: rtm_price',
    'market_columns:',
    '  DAM: dam_price',
    '  GDAM: gdam_price',
    '  RTM: rtm_price',
    'lead_steps: 1',
    'target_lags: [1, 2, 4]',
    'rolling_windows: [4]',
    'cross_market_lags: [1, 2]',
    'spike_baseline_lag: 1',
    'test_size: 0.2',
    'n_splits: 2',
    'tune_gbm: false',
    'quantile_backend: sklearn',
    'regime_bidirectional: true',
    'regime_valley_quantile: 0.15',
    'regime_quantile: 0.85',
    'regime_extreme_quantile: 0.95',
    'regime_prob_threshold: 0.3',
    'regime_min_samples: 5',
    'compare_regime_strategies: false',
    'plot_points: 60',
]))
print('Wrote', cfg)
