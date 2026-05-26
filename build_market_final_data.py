from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
import time
from typing import Optional

try:
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    SELENIUM_AVAILABLE = True
except Exception:
    SELENIUM_AVAILABLE = False

# THE FIX: Keep HTTPS so the POST payload isn't dropped by 301 redirects
IEX_URL = "https://www.iexrtmprice.com/DSM_Data/"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
DEFAULT_START_DATE = date(2022, 1, 1)

# State code can be a label like "Telangana" or an option value like "S1_Telangana".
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

def chunk_dates(start_date: date, end_date: date, max_days: int = 1):
    current = start_date
    while current <= end_date:
        chunk_end = min(current + timedelta(days=max_days - 1), end_date)
        yield current, chunk_end
        current = chunk_end + timedelta(days=1)

def _normalize_state_token(text: str) -> str:
    if not text:
        return ""
    return " ".join(text.strip().lower().replace("_", " ").split())

def resolve_state_code(state_code: str, html: str) -> str:
    target = _normalize_state_token(state_code)
    if not target:
        return state_code

    soup = BeautifulSoup(html, "html.parser")
    select = soup.find("select", {"name": "area_code[]"})
    if not select:
        return state_code

    best_match = None
    for option in select.find_all("option"):
        value = (option.get("value") or "").strip()
        if not value:
            continue
        label = option.get_text(" ", strip=True)
        data_tokens = option.get("data-tokens") or ""

        candidates = {
            _normalize_state_token(value),
            _normalize_state_token(label),
            _normalize_state_token(data_tokens),
        }
        for token in data_tokens.split():
            candidates.add(_normalize_state_token(token))

        if target in candidates:
            return value

        if target in _normalize_state_token(label) or target in _normalize_state_token(data_tokens):
            best_match = value

    return best_match or state_code

def iter_payload_variants(
    segment_code: str,
    state_code: str,
    fallback_state_code: str | None,
    chunk_start: date,
    chunk_end: date,
):
    date_formats = ["%d-%m-%Y", "%Y-%m-%d"]
    state_codes = [state_code]
    if fallback_state_code and fallback_state_code not in state_codes:
        state_codes.append(fallback_state_code)

    for code in state_codes:
        for fmt in date_formats:
            yield {
                "segment": segment_code,
                "area_code[]": code,
                "dlvDate": chunk_start.strftime(fmt),
                "tdlvDate": chunk_end.strftime(fmt),
                "submitForm": "Search",
            }

def parse_market_table(html: str) -> pd.DataFrame:
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):
        headers = [th.get_text(" ", strip=True) for th in table.find_all("th")]
        normalized_headers = [header.strip().lower() for header in headers]
        column_aliases = {
            "Delivery Date": ["delivery date"],
            "Time Period": ["time period"],
            "buy_mw": ["cleared buy", "buy"],
            "sell_mw": ["cleared sell", "sell"],
            "price": ["price"],
        }

        column_positions: dict[str, int] = {}
        for output_name, aliases in column_aliases.items():
            match_index = next(
                (
                    idx
                    for idx, header in enumerate(normalized_headers)
                    if any(alias in header for alias in aliases)
                ),
                None,
            )
            if match_index is None:
                column_positions = {}
                break
            column_positions[output_name] = match_index

        if len(column_positions) != 5:
            continue

        rows = []
        for tr in table.find_all("tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if not cells:
                continue
            try:
                row = [cells[column_positions[name]] for name in ["Delivery Date", "Time Period", "buy_mw", "sell_mw", "price"]]
            except IndexError:
                continue
            rows.append(row)

        if not rows:
            raise ValueError("IEX market table was found, but it did not contain any rows. (The server returned no data for this date/state combo).")

        return pd.DataFrame(
            rows,
            columns=["Delivery Date", "Time Period", "buy_mw", "sell_mw", "price"],
        )

    raise ValueError("Could not locate the IEX market table in the response HTML.")

def fetch_market_data(session: requests.Session, segment_code: str, state_code: str, start_date: date, end_date: date) -> pd.DataFrame:
    parts = []
    resolved_state_code: str | None = None
    for chunk_start, chunk_end in chunk_dates(start_date, end_date, max_days=1):
        print(
            f"Fetching IEX data for {chunk_start.isoformat()} ({segment_code})",
            flush=True,
        )
        response = None
        last_error: Exception | None = None
        chunk_df = None
        last_parse_error: Exception | None = None
        last_response_text: str | None = None
        
        try:
            warm = session.get(IEX_URL, timeout=30)
            if resolved_state_code is None and warm.ok:
                resolved_state_code = resolve_state_code(state_code, warm.text)
                if resolved_state_code != state_code:
                    print(f"Resolved state code '{state_code}' -> '{resolved_state_code}'")
        except Exception:
            pass

        if resolved_state_code is None:
            resolved_state_code = state_code

        for payload in iter_payload_variants(segment_code, resolved_state_code, state_code, chunk_start, chunk_end):
            for _ in range(3):
                try:
                    response = session.post(IEX_URL, data=payload, timeout=120)
                    response.raise_for_status()
                    break
                except requests.RequestException as exc:
                    last_error = exc
                    time.sleep(2)
                    response = None

            if response is None:
                raise RuntimeError(f"Failed to fetch IEX data for {chunk_start.isoformat()}") from last_error

            last_response_text = response.text
            try:
                chunk_df = parse_market_table(response.text)
                break
            except ValueError as ve:
                last_parse_error = ve
                continue

        if chunk_df is None:
            out_dir = Path("data/processed")
            out_dir.mkdir(parents=True, exist_ok=True)
            save_path = out_dir / f"iex_response_{chunk_start.isoformat()}.html"
            if last_response_text is not None:
                save_path.write_text(last_response_text, encoding="utf-8")

            if SELENIUM_AVAILABLE:
                try:
                    rendered = fetch_market_table_via_selenium(IEX_URL, segment_code, resolved_state_code, chunk_start, chunk_end)
                    chunk_df = parse_market_table(rendered)
                except Exception as se:
                    raise RuntimeError(
                        f"IEX response failed for {chunk_start.isoformat()}; saved HTML to {save_path}; Selenium fallback failed: {se}"
                    ) from se
            else:
                raise RuntimeError(
                    f"IEX response failed for {chunk_start.isoformat()}; saved HTML to {save_path}. Install selenium for fallback."
                ) from last_parse_error
        parts.append(chunk_df)

    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset=["Delivery Date", "Time Period"], keep="last")
    df["buy_mw"] = pd.to_numeric(df["buy_mw"], errors="coerce")
    df["sell_mw"] = pd.to_numeric(df["sell_mw"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df

def fetch_market_table_via_selenium(url: str, segment_code: str, state_code: str, chunk_start: date, chunk_end: date) -> str:
    if not SELENIUM_AVAILABLE:
        raise RuntimeError("Selenium is not available in this environment")

    options = webdriver.ChromeOptions()
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    driver = webdriver.Chrome(options=options)
    try:
        driver.get(url)

        WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.NAME, "segment")))
        set_value_js = """
            var seg = document.getElementsByName('segment')[0];
            if(seg){ seg.value = arguments[0]; seg.dispatchEvent(new Event('change',{bubbles:true})); }
            var area = document.getElementsByName('area_code[]')[0];
            if(area){ area.value = arguments[1]; area.dispatchEvent(new Event('change',{bubbles:true})); }
            var dlv = document.getElementsByName('dlvDate')[0]; if(dlv){ dlv.value = arguments[2]; dlv.dispatchEvent(new Event('change',{bubbles:true})); }
            var tdlv = document.getElementsByName('tdlvDate')[0]; if(tdlv){ tdlv.value = arguments[3]; tdlv.dispatchEvent(new Event('change',{bubbles:true})); }
        """
        
        # Inject exact isoformat dates 
        driver.execute_script(set_value_js, str(segment_code), state_code, chunk_start.isoformat(), chunk_end.isoformat())
        
        # THE FIX: Emulate a physical button click rather than calling form.submit(), which bypasses modern front-end JS validation.
        click_js = """
            var btn = document.querySelector('input[name="submitForm"], button[type="submit"], input[type="submit"], input[value="Search"]');
            if(btn) { btn.click(); } else { document.querySelector('form').submit(); }
        """
        driver.execute_script(click_js)

        WebDriverWait(driver, 15).until(EC.presence_of_element_located((By.CSS_SELECTOR, "table")))
        return driver.page_source
    finally:
        try:
            driver.quit()
        except Exception:
            pass

def fetch_weather_data(
    session: requests.Session,
    latitude: float,
    longitude: float,
    start_date: date,
    end_date: date,
    timezone: str = DEFAULT_TIMEZONE,
) -> pd.DataFrame:
    cache_path = Path("data/processed/weather_cache.csv")
    
    if cache_path.exists():
        try:
            cached = pd.read_csv(cache_path)
            if "datetime" in cached.columns and all(col in cached.columns for col in WEATHER_COLUMNS):
                cached["datetime"] = pd.to_datetime(cached["datetime"]).dt.tz_localize(None)
                start_ts = pd.Timestamp(start_date)
                end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(minutes=15)
                target_index = pd.date_range(start=start_ts, end=end_ts, freq="15min")
                
                cached = cached.set_index("datetime").sort_index()
                cached = cached[WEATHER_COLUMNS] 
                cached = cached.reindex(target_index).ffill().bfill().reset_index()
                cached = cached.rename(columns={"index": "datetime"})
                return cached
        except Exception as e:
            print(f"Cache reading failed, falling back to live API: {e}")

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
    
    hourly["time"] = pd.to_datetime(hourly["time"]).dt.tz_localize(None)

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
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    weather_15min.to_csv(cache_path, index=False)
    return weather_15min

def build_feature_set(df: pd.DataFrame, dropna_features: bool = True) -> pd.DataFrame:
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

    if dropna_features:
        return df.dropna().reset_index(drop=True)
    return df.reset_index(drop=True)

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
    ).dt.tz_localize(None)

    weather_df = fetch_weather_data(session, latitude, longitude, start_date, end_date, timezone=timezone)
    weather_df["datetime"] = weather_df["datetime"].dt.tz_localize(None)

    full_range = pd.DataFrame({"datetime": pd.date_range(start=market_df["datetime"].min(), end=market_df["datetime"].max(), freq="15min")})
    
    merged = full_range.merge(market_df, on="datetime", how="left")
    merged = merged.merge(weather_df, on="datetime", how="left")
    merged = merged.ffill().bfill()

    min_full_history = 193
    merged = build_feature_set(merged, dropna_features=len(merged) >= min_full_history)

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
    session.trust_env = False
    session.headers.update({"User-Agent": "Mozilla/5.0", "Referer": IEX_URL})

    state_code = args.state_code
    print(f"Running for state code: {state_code}", flush=True)

    for job in MARKET_JOBS:
        print(f"Building {job.market_name} dataset", flush=True)
        dataset = build_market_dataset(
            session=session,
            job=job,
            start_date=start_date,
            end_date=end_date,
            state_code=state_code,
            latitude=args.latitude,
            longitude=args.longitude,
            timezone=args.timezone,
        )
        output_path = output_root / job.output_file.name
        dataset.to_csv(output_path, index=False)
        print(f"Wrote {output_path} with {len(dataset):,} rows", flush=True)

if __name__ == "__main__":
    main()