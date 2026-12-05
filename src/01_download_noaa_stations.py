"""
01_download_noaa_stations.py
----------------------------
Downloads the official NOAA NCEI ISD station inventory, identifies all Bangladesh
synoptic stations active between 1981 and 2026 (CTRY == 'BG'), and downloads their
daily Global Summary of the Day (GSOD) CSVs from the public NOAA AWS S3 mirror.

100% open, free, and legally reproducible for Scientific Data (Nature).
"""

from __future__ import annotations

import concurrent.futures
import io
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
RAW_STATIONS_DIR = ROOT / "data" / "raw" / "stations"
GSOD_DIR = RAW_STATIONS_DIR / "gsod_daily"
RAW_STATIONS_DIR.mkdir(parents=True, exist_ok=True)
GSOD_DIR.mkdir(parents=True, exist_ok=True)

ISD_HISTORY_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
GSOD_S3_BASE = "https://noaa-gsod-pds.s3.amazonaws.com"

START_YEAR = 1981
END_YEAR = 2026
MAX_WORKERS = 16


def fetch_bd_station_inventory() -> pd.DataFrame:
    print(f"Downloading NOAA ISD station inventory from {ISD_HISTORY_URL} ...", flush=True)
    resp = requests.get(ISD_HISTORY_URL, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), dtype=str)

    df["LAT_F"] = pd.to_numeric(df["LAT"], errors="coerce")
    df["LON_F"] = pd.to_numeric(df["LON"], errors="coerce")
    df["ELEV_F"] = pd.to_numeric(df["ELEV(M)"], errors="coerce")
    df["BEGIN_I"] = pd.to_numeric(df["BEGIN"], errors="coerce")
    df["END_I"] = pd.to_numeric(df["END"], errors="coerce")

    bd = df[
        (df["CTRY"].str.strip() == "BG")
        & (df["LAT_F"].between(20.3, 26.8))
        & (df["LON_F"].between(87.8, 92.8))
        & (df["END_I"] >= START_YEAR * 10000 + 101)
    ].copy()

    bd["STATION_ID"] = bd["USAF"].str.strip().str.zfill(6) + bd["WBAN"].str.strip().str.zfill(5)
    bd = bd.sort_values(["BEGIN_I", "STATION_ID"]).reset_index(drop=True)

    out_path = RAW_STATIONS_DIR / "bd_noaa_stations.csv"
    bd.to_csv(out_path, index=False)
    print(f"Found {len(bd)} Bangladesh NOAA stations active in {START_YEAR}-{END_YEAR}.", flush=True)
    print(f"Saved inventory to: {out_path}", flush=True)
    return bd


def is_valid_gsod_csv(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    try:
        with path.open("rb") as f:
            head = f.read(80)
        return b"STATION" in head and b"DATE" in head
    except OSError:
        return False


def download_one(station_id: str, year: int) -> tuple[str, int, str]:
    out_dir = GSOD_DIR / station_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{year}.csv"

    if is_valid_gsod_csv(out_path):
        return (station_id, year, "cached")

    url = f"{GSOD_S3_BASE}/{year}/{station_id}.csv"
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 404 or r.status_code == 403:
                return (station_id, year, "missing")
            if r.status_code == 200 and b"STATION" in r.content[:80]:
                out_path.write_bytes(r.content)
                return (station_id, year, "ok")
        except requests.RequestException:
            pass
        time.sleep(1.5 * (attempt + 1))

    return (station_id, year, "failed")


def main() -> None:
    bd = fetch_bd_station_inventory()

    tasks: list[tuple[str, int]] = []
    for _, row in bd.iterrows():
        sid = row["STATION_ID"]
        b_yr = max(START_YEAR, int(row["BEGIN_I"] // 10000))
        e_yr = min(END_YEAR, int(row["END_I"] // 10000))
        for yr in range(b_yr, e_yr + 1):
            tasks.append((sid, yr))

    print(f"Downloading {len(tasks)} station-year GSOD files ({START_YEAR}-{END_YEAR})...", flush=True)
    counts = {"ok": 0, "cached": 0, "missing": 0, "failed": 0}

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(download_one, sid, yr) for sid, yr in tasks]
        for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc="GSOD S3"):
            _, _, status = fut.result()
            counts[status] += 1

    print("Download summary:", counts, flush=True)


if __name__ == "__main__":
    main()
