"""Trim DAM and RTM processed CSVs to a given cutoff date.
Usage: run as a script from the repo root.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAM = ROOT / "data" / "processed" / "dam_final_data.csv"
RTM = ROOT / "data" / "processed" / "rtm_final_data.csv"
CUTOFF = pd.Timestamp("2026-02-28 23:45:00")

def trim(path: Path) -> tuple[int,int]:
    if not path.exists():
        return (0, 0)
    df = pd.read_csv(path)
    if "datetime" not in df.columns:
        # try to infer from Delivery Date + start_time
        if "Delivery Date" in df.columns and "start_time" in df.columns:
            df["datetime"] = pd.to_datetime(df["Delivery Date"].astype(str) + " " + df["start_time"], dayfirst=True)
        else:
            raise RuntimeError(f"No 'datetime' column found in {path}")
    df["datetime"] = pd.to_datetime(df["datetime"])
    before = len(df)
    df = df[df["datetime"] <= CUTOFF]
    after = len(df)
    df.to_csv(path, index=False)
    return before, after

if __name__ == "__main__":
    for p in (DAM, RTM):
        b, a = trim(p)
        print(f"Trimmed {p.name}: {b} -> {a} rows")
