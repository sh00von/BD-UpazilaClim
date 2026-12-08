"""
gee/02_extract_station_covariates.py
------------------------------------
Extracts static terrain/geographic covariates and daily dynamic covariates
from Google Earth Engine (1981-2025) at all QC-validated Bangladesh weather
stations:
  - ECMWF/ERA5_LAND/DAILY_AGGR (Tmax, Tmin, Tmean, Tdew, u10, v10, SRad, SP, Precip)
  - UCSB-CHG/CHIRPS/DAILY (high-res ~5.5 km precipitation)
  - NOAA/PERSIANN-CDR (independent satellite precipitation, 1983-2025)
  - COPERNICUS/DEM/GLO30 (elevation, slope)

Runs year-by-year with exponential backoff and caches each year to Parquet so
interrupted runs resume seamlessly.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import time
from pathlib import Path

import ee
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
OUT_DIR = INTERIM_DIR / "gee_station_extracts"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def init_ee(project: str | None = None) -> None:
    proj = project or os.environ.get("GEE_PROJECT")
    try:
        if proj:
            ee.Initialize(project=proj)
        else:
            ee.Initialize()
        print(f"GEE initialized (project={proj or 'default'}).", flush=True)
    except Exception:
        ee.Authenticate()
        if proj:
            ee.Initialize(project=proj)
        else:
            ee.Initialize()


def get_info_retry(ee_obj, max_retries: int = 6):
    for attempt in range(max_retries):
        try:
            return ee_obj.getInfo()
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            wait = min(30.0, 2.5 * (2 ** attempt))
            tqdm.write(f"  [RETRY {attempt+1}/{max_retries}] {str(exc)[:90]} (wait {wait:.1f}s)")
            time.sleep(wait)


def load_stations_fc(min_valid_days: int = 1825) -> tuple[ee.FeatureCollection, pd.DataFrame]:
    summ = pd.read_csv(INTERIM_DIR / "bd_station_qc_summary.csv", dtype={"station_id": str})
    summ = summ[summ["valid_tmean"] >= min_valid_days].reset_index(drop=True)
    feats = [
        ee.Feature(
            ee.Geometry.Point([float(r["lon"]), float(r["lat"])]),
            {"station_id": str(r["station_id"])},
        )
        for _, r in summ.iterrows()
    ]
    return ee.FeatureCollection(feats), summ


def extract_static(st_fc: ee.FeatureCollection, summ: pd.DataFrame) -> pd.DataFrame:
    out_path = OUT_DIR / "station_static_covariates.csv"
    if out_path.exists():
        return pd.read_csv(out_path, dtype={"station_id": str})

    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM").mosaic().rename("dem_m")
    slope = ee.Terrain.slope(dem).rename("slope_deg")
    static_img = dem.addBands(slope)

    fc = static_img.reduceRegions(collection=st_fc, reducer=ee.Reducer.mean(), scale=90)
    info = get_info_retry(fc)
    rows = [f["properties"] for f in info["features"]]
    df = pd.DataFrame(rows)

    # Add distance-to-coast (Bay of Bengal ~21.8N) & distance-to-Meghalaya hills (~25.25N, 91.7E)
    df = summ[["station_id", "lat", "lon", "climate_zone"]].merge(df, on="station_id", how="left")
    df["dist_coast_deg"] = np.maximum(0.0, df["lat"] - 21.8)
    df["dist_meghalaya_deg"] = np.sqrt((df["lat"] - 25.25) ** 2 + (df["lon"] - 91.7) ** 2)
    df.to_csv(out_path, index=False)
    print(f"Saved static covariates for {len(df)} stations -> {out_path}", flush=True)
    return df


def extract_collection_year(
    col_id: str,
    bands: list[str],
    st_fc: ee.FeatureCollection,
    year: int,
    scale: int,
    prefix: str,
) -> pd.DataFrame:
    start = f"{year}-01-01"
    end = f"{year + 1}-01-01"
    col = ee.ImageCollection(col_id).filterDate(start, end).select(bands)

    def sample_img(img):
        date_str = img.date().format("YYYY-MM-dd")
        # Fill coastal land-sea mask edge pixels with nearest land pixel (inland pixels unchanged)
        filled = img.unmask(img.focalMean(15000, "circle", "meters"))
        return filled.reduceRegions(
            collection=st_fc,
            reducer=ee.Reducer.first(),
            scale=scale,
        ).map(lambda f: f.set("date", date_str))

    fc = col.map(sample_img).flatten()
    # Split into 4 quarters (~91 days * 35 stations = 3,185 <= 5,000 GEE getInfo limit)
    quarters = [
        (f"{year}-01-01", f"{year}-04-01"),
        (f"{year}-04-01", f"{year}-07-01"),
        (f"{year}-07-01", f"{year}-10-01"),
        (f"{year}-10-01", f"{year + 1}-01-01"),
    ]
    dfs = []
    for m_start, m_end in quarters:
        sub = ee.ImageCollection(col_id).filterDate(m_start, m_end).select(bands)
        if get_info_retry(sub.size()) == 0:
            continue
        sub_fc = sub.map(sample_img).flatten()
        info = get_info_retry(sub_fc)
        rows = [f["properties"] for f in info["features"]]
        if rows:
            dfs.append(pd.DataFrame(rows))

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)
    if len(bands) == 1 and "first" in df.columns:
        df = df.rename(columns={"first": f"{prefix}_{bands[0]}"})
    else:
        rename_map = {b: f"{prefix}_{b}" for b in bands if b in df.columns}
        df = df.rename(columns=rename_map)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=str, default=None, help="GEE Cloud Project ID")
    parser.add_argument("--start-year", type=int, default=1981)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    init_ee(args.project)
    st_fc, summ = load_stations_fc()
    extract_static(st_fc, summ)

    era5_bands = [
        "temperature_2m",
        "temperature_2m_min",
        "temperature_2m_max",
        "dewpoint_temperature_2m",
        "u_component_of_wind_10m",
        "v_component_of_wind_10m",
        "surface_solar_radiation_downwards_sum",
        "surface_pressure",
        "total_precipitation_sum",
    ]

    def process_year(yr: int) -> tuple[int, str]:
        out_path = OUT_DIR / f"stations_{yr}.parquet"
        if out_path.exists():
            return (yr, "cached")
        df_era5 = extract_collection_year(
            "ECMWF/ERA5_LAND/DAILY_AGGR", era5_bands, st_fc, yr, scale=9000, prefix="era5"
        )
        if df_era5.empty:
            return (yr, "empty")
        df_chirps = extract_collection_year(
            "UCSB-CHG/CHIRPS/DAILY", ["precipitation"], st_fc, yr, scale=5500, prefix="chirps"
        )
        merged = df_era5.merge(df_chirps, on=["station_id", "date"], how="left") if not df_chirps.empty else df_era5
        if yr >= 1983:
            df_pers = extract_collection_year(
                "NOAA/PERSIANN-CDR", ["precipitation"], st_fc, yr, scale=25000, prefix="persiann"
            )
            if not df_pers.empty:
                merged = merged.merge(df_pers, on=["station_id", "date"], how="left")
        merged.to_parquet(out_path, index=False)
        return (yr, f"ok ({len(merged)} rows)")

    years = list(range(args.start_year, args.end_year + 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_year, yr) for yr in years]
        for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc="Station GEE Years"):
            yr, status = fut.result()
            if not status.startswith("cached"):
                tqdm.write(f"  [{yr}] {status}")

    print("Station GEE extraction complete.", flush=True)


if __name__ == "__main__":
    main()
