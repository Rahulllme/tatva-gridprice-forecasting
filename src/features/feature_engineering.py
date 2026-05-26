import pandas as pd
import numpy as np

df = pd.read_excel("final_merged_data.xlsx")

df['start_time'] = df['Time Period'].str.split('-').str[0]

df['datetime'] = pd.to_datetime(
    df['Delivery Date'] + ' ' + df['start_time'],
    dayfirst=True
)

df = df.sort_values('datetime')

df = df.rename(columns={
    'Price (Rs./MWh)': 'price',
    'Cleared Buy (MW)': 'buy_mw',
    'Cleared Sell (MW)': 'sell_mw',
    'temperature_2m (°C)': 'temp',
    'relative_humidity_2m (%)': 'humidity',
    'rain (mm)': 'rain',
    'cloud_cover (%)': 'cloud',
    'wind_speed_100m (km/h)': 'wind',
    'shortwave_radiation (W/m²)': 'solar'
})
# Rolling window and configurable thresholds
roll_w = 96
q_high = 0.95
q_low = 0.05
z_thresh = 3.0
vol_mult = 2.0
# Regime strategy options: 'quantile', 'zscore', 'vol_adj', 'hybrid'
regime_strategy = 'hybrid'

# Rolling statistics (use shift(1) to avoid lookahead)
df['price_rolling_mean_96'] = df['price'].shift(1).rolling(roll_w).mean()
df['price_rolling_std_96'] = df['price'].shift(1).rolling(roll_w).std()

# Lag features
df['price_lag_96'] = df['price'].shift(96)
df['price_lag_192'] = df['price'].shift(192)

# Solar / interaction features
df['is_low_solar'] = (df['solar'] < 50).astype(int)
df['price_change_96'] = df['price_lag_96'] - df['price_lag_192']
df['lag96_solar'] = df['price_lag_96'] * df['solar']

# Quantile-based thresholds (rolling)
df['price_quantile_high'] = df['price'].shift(1).rolling(roll_w).quantile(q_high)
df['price_quantile_low'] = df['price'].shift(1).rolling(roll_w).quantile(q_low)
df['is_quantile_spike'] = (df['price'] > df['price_quantile_high']).astype(int)

# Z-score anomaly detection
df['z_score'] = (df['price'] - df['price_rolling_mean_96']) / (df['price_rolling_std_96'] + 1e-9)
df['is_z_spike'] = (df['z_score'].abs() > z_thresh).astype(int)

# Volatility-adjusted spike detection
df['delta'] = df['price'] - df['price_lag_96']
df['volatility_96'] = df['price_rolling_std_96']
df['is_vol_adj_spike'] = (df['delta'] > (vol_mult * df['volatility_96'])).astype(int)

# Ramp and solar drop
df['ramp_96'] = df['price_lag_96'] - df['price_lag_192']
df['solar_drop'] = df['solar'].diff()

# Time features
df['hour'] = df['datetime'].dt.hour
df['hour_sin'] = np.sin(2*np.pi*df['hour']/24)
df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)
df['weekday'] = df['datetime'].dt.weekday
df['is_peak_hour'] = df['hour'].isin([18,19,20,21]).astype(int)

df['solar_hour_interaction'] = df['solar'] * df['hour_sin']

df['demand_supply_ratio'] = df['buy_mw'] / (df['sell_mw'] + 1)

# Regime labeling strategies

def _label_regime(row, strategy=regime_strategy):
    if strategy == 'quantile':
        return 'spike' if row.get('is_quantile_spike', 0) else 'normal'
    if strategy == 'zscore':
        return 'spike' if row.get('is_z_spike', 0) else 'normal'
    if strategy == 'vol_adj':
        return 'spike' if row.get('is_vol_adj_spike', 0) else 'normal'
    # hybrid: label as spike if any detector fires
    if strategy == 'hybrid':
        return 'spike' if (row.get('is_quantile_spike', 0) or row.get('is_z_spike', 0) or row.get('is_vol_adj_spike', 0)) else 'normal'
    return 'unknown'

# Apply regime labeling (row-wise to allow easy strategy switching)
df['regime'] = df.apply(lambda r: _label_regime(r), axis=1)
# unified binary spike label
df['is_spike'] = (df['regime'] == 'spike').astype(int)

# Drop rows with insufficient history
# keep rows where rolling stats are available
required_cols = ['price_rolling_mean_96','price_rolling_std_96','price_quantile_high']
df = df.dropna(subset=required_cols)

df.to_csv("final_data.csv", index=False)