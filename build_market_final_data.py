"""Build DAM and RTM feature-engineered CSVs from IEX and Open-Meteo.

The outputs follow the existing final_data.csv style:
- 15-minute timestamps in Asia/Kolkata local time
- market snapshot columns: Delivery Date, Time Period, buy_mw, sell_mw, price
- weather columns merged from Open-Meteo
- the same rolling / lag / interaction features used by the current final_data.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup


IEX_URL = "https://iexrtmprice.com/DSM_Data/"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
DEFAULT_START_DATE = date(2022, 4, 1)
DEFAULT_STATE_CODE = "S1_Telangana"
DEFAULT_LATITUDE = 17.3850
DEFAULT_LONGITUDE = 78.4867
DEFAULT_TIMEZONE = "Asia/Kolkata"
WEATHER_COLUMNS = [
    "temp",
    "humidity",
    "rain",
    "precipitation (mm)",
    "apparent_temperature (°C)",
    "cloud",
    "wind",
    "sunshine_duration (s)",
    "solar",
]


@dataclass(frozen=True)
class MarketJob:
    market_name: str
    segment_code: str
    output_file: Path


MARKET_JOBS = (
    MarketJob("DAM", "1", Path("data/processed/dam_final_data.csv")),
    MarketJob("RTM", "3", Path("data/processed/rtm_final_data.csv")),
)


def chunk_dates(start_date: date, end_date: date, max_days: int = 31):
    current = start_date
    while current <= end_date:
        chunk_end = min(current + timedelta(days=max_days - 1), end_date)
        yield current, chunk_end
        current = chunk_end + timedelta(days=1)


def parse_market_table(html: str) -> pd.DataFrame:
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):
        headers = [th.get_text(" ", strip=True) for th in table.find_all("th")]
        if headers != ["Delivery Date", "Time Period", "Cleared Buy (MW)", "Cleared Sell (MW)", "Price (Rs./MWh)"]:
            continue

        rows = []
        for tr in table.find_all("tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(cells) != 5:
                continue
            rows.append(cells)

        if not rows:
            raise ValueError("IEX market table was found, but it did not contain any rows.")

        return pd.DataFrame(
            rows,
            columns=["Delivery Date", "Time Period", "buy_mw", "sell_mw", "price"],
        )

    raise ValueError("Could not locate the IEX market table in the response HTML.")


def fetch_market_data(session: requests.Session, segment_code: str, state_code: str, start_date: date, end_date: date) -> pd.DataFrame:
    parts = []
    for chunk_start, chunk_end in chunk_dates(start_date, end_date, max_days=1):
        response = None
        last_error: Exception | None = None
        for _ in range(3):
            try:
                response = session.post(
                    IEX_URL,
                    data={
                        "segment": segment_code,
                        "area_code[]": state_code,
                        "dlvDate": chunk_start.isoformat(),
                        "tdlvDate": chunk_end.isoformat(),
                        "submitForm": "Search",
                    },
                    timeout=120,
                )
                response.raise_for_status()
                break
            except requests.RequestException as exc:
                last_error = exc
                response = None
        if response is None:
            raise RuntimeError(f"Failed to fetch IEX data for {chunk_start.isoformat()}") from last_error

        chunk_df = parse_market_table(response.text)
        parts.append(chunk_df)

    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset=["Delivery Date", "Time Period"], keep="last")
    df["buy_mw"] = pd.to_numeric(df["buy_mw"], errors="coerce")
    df["sell_mw"] = pd.to_numeric(df["sell_mw"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df


def fetch_weather_data(
    session: requests.Session,
    latitude: float,
    longitude: float,
    start_date: date,
    end_date: date,
    timezone: str = DEFAULT_TIMEZONE,
) -> pd.DataFrame:
    cache_path = Path("data/processed/final_data.csv")
    if cache_path.exists():
        cached = pd.read_csv(cache_path, usecols=["datetime", *WEATHER_COLUMNS])
        cached["datetime"] = pd.to_datetime(cached["datetime"])
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(minutes=15)
        target_index = pd.date_range(start=start_ts, end=end_ts, freq="15min")
        cached = cached.set_index("datetime").sort_index()
        cached = cached.reindex(target_index).ffill().bfill().reset_index()
        cached = cached.rename(columns={"index": "datetime"})
        cached = cached.rename(columns={"datetime": "datetime"})
        cached["datetime"] = pd.to_datetime(cached["datetime"])
        return cached

    response = session.get(
        OPEN_METEO_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hourly": "temperature_2m,relative_humidity_2m,rain,precipitation,apparent_temperature,cloudcover,windspeed_10m,sunshine_duration,shortwave_radiation",
            "timezone": timezone,
        },
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    hourly = pd.DataFrame(payload["hourly"])
    hourly["time"] = pd.to_datetime(hourly["time"])

    weather_df = hourly.rename(
        columns={
            "time": "datetime",
            "temperature_2m": "temp",
            "relative_humidity_2m": "humidity",
            "rain": "rain",
            "precipitation": "precipitation (mm)",
            "apparent_temperature": "apparent_temperature (°C)",
            "cloudcover": "cloud",
            "windspeed_10m": "wind",
            "sunshine_duration": "sunshine_duration (s)",
            "shortwave_radiation": "solar",
        }
    )

    weather_df = weather_df.set_index("datetime").sort_index()
    weather_15min = weather_df.resample("15min").interpolate(method="time").reset_index()
    return weather_15min


def build_feature_set(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    df["price_rolling_mean_96"] = df["price"].shift(1).rolling(96).mean()
    df["price_rolling_std_96"] = df["price"].shift(1).rolling(96).std()
    df["price_lag_96"] = df["price"].shift(96)
    df["price_lag_192"] = df["price"].shift(192)

    df["is_low_solar"] = (df["solar"] < 50).astype(int)
    df["price_change_96"] = df["price_lag_96"] - df["price_lag_192"]
    df["lag96_solar"] = df["price_lag_96"] * df["solar"]
    df["is_spike"] = (df["price"] > (df["price_lag_96"] * 1.3)).astype(int)

    df["hour"] = df["datetime"].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["weekday"] = df["datetime"].dt.weekday
    df["is_peak_hour"] = df["hour"].isin([18, 19, 20, 21]).astype(int)

    df["delta"] = df["price"] - df["price_lag_96"]
    df["volatility_96"] = df["price_rolling_std_96"]
    df["ramp_96"] = df["price_lag_96"] - df["price_lag_192"]
    df["solar_drop"] = df["solar"].diff()
    df["solar_hour_interaction"] = df["solar"] * df["hour_sin"]
    df["demand_supply_ratio"] = df["buy_mw"] / (df["sell_mw"] + 1)

    return df.dropna().reset_index(drop=True)


def build_market_dataset(
    session: requests.Session,
    job: MarketJob,
    start_date: date,
    end_date: date,
    state_code: str,
    latitude: float,
    longitude: float,
    timezone: str,
) -> pd.DataFrame:
    market_df = fetch_market_data(session, job.segment_code, state_code, start_date, end_date)
    market_df["start_time"] = market_df["Time Period"].str.split("-").str[0]
    market_df["datetime"] = pd.to_datetime(
        market_df["Delivery Date"] + " " + market_df["start_time"],
        dayfirst=True,
    )

    weather_df = fetch_weather_data(session, latitude, longitude, start_date, end_date, timezone=timezone)

    full_range = pd.DataFrame({"datetime": pd.date_range(start=market_df["datetime"].min(), end=market_df["datetime"].max(), freq="15min")})
    merged = full_range.merge(market_df, on="datetime", how="left")
    merged = merged.merge(weather_df, on="datetime", how="left")
    merged = merged.ffill().bfill()

    merged = build_feature_set(merged)

    column_order = [
        "Delivery Date",
        "Time Period",
        "buy_mw",
        "sell_mw",
        "price",
        "temp",
        "humidity",
        "rain",
        "precipitation (mm)",
        "apparent_temperature (°C)",
        "cloud",
        "wind",
        "sunshine_duration (s)",
        "solar",
        "start_time",
        "datetime",
        "price_rolling_mean_96",
        "price_rolling_std_96",
        "price_lag_96",
        "price_lag_192",
        "is_low_solar",
        "price_change_96",
        "lag96_solar",
        "is_spike",
        "hour",
        "hour_sin",
        "hour_cos",
        "weekday",
        "is_peak_hour",
        "delta",
        "volatility_96",
        "ramp_96",
        "solar_drop",
        "solar_hour_interaction",
        "demand_supply_ratio",
    ]

    missing = [col for col in column_order if col not in merged.columns]
    if missing:
        raise ValueError(f"Missing expected columns after feature engineering: {missing}")

    return merged[column_order]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DAM and RTM final_data-style CSVs.")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE.isoformat(), help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end-date", default=date.today().isoformat(), help="End date in YYYY-MM-DD format.")
    parser.add_argument("--state-code", default=DEFAULT_STATE_CODE, help="IEX state code, for example S1_Telangana.")
    parser.add_argument("--latitude", type=float, default=DEFAULT_LATITUDE, help="Weather latitude for Open-Meteo.")
    parser.add_argument("--longitude", type=float, default=DEFAULT_LONGITUDE, help="Weather longitude for Open-Meteo.")
    parser.add_argument("--timezone", default=DEFAULT_TIMEZONE, help="Timezone for Open-Meteo archive data.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_date = datetime.strptime(args.start_date, "%Y-%m-%d").date()
    end_date = datetime.strptime(args.end_date, "%Y-%m-%d").date()

    if end_date < start_date:
        raise ValueError("end-date must be on or after start-date")

    output_root = Path("data/processed")
    output_root.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0", "Referer": IEX_URL})

    for job in MARKET_JOBS:
        dataset = build_market_dataset(
            session=session,
            job=job,
            start_date=start_date,
            end_date=end_date,
            state_code=args.state_code,
            latitude=args.latitude,
            longitude=args.longitude,
            timezone=args.timezone,
        )
        output_path = output_root / job.output_file.name
        dataset.to_csv(output_path, index=False)
        print(f"Wrote {output_path} with {len(dataset):,} rows")


if __name__ == "__main__":
    main()