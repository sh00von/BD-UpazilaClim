"""
gee/03_extract_544_upazilas_yearly.py
-------------------------------------
Ultra-fast GEE raster-to-Upazila extraction (1981-2025) for all 544 Bangladesh
Admin-3 Upazilas using GEE ImageCollection.toBands() + in-memory GeoTIFF
download + exact rasterio sampling & nearest-land coastal fill.

Only ~6 GEE requests per year -> all 45 years complete in ~5-8 minutes!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import os
import re
import time
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.io import MemoryFile
import requests
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
BND_DIR = ROOT / "data" / "raw" / "boundaries"
INTERIM_DIR = ROOT / "data" / "interim"
OUT_DIR = INTERIM_DIR / "gee_upazila_extracts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ERA5_BANDS = [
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

BBOX_COORDS = [87.8, 20.3, 92.9, 26.8]


def init_ee(project: str | None = None) -> None:
    proj = project or os.environ.get("GEE_PROJECT")
    if proj:
        ee.Initialize(project=proj)
    else:
        ee.Initialize()
    print(f"GEE initialized (project={proj or 'default'}).", flush=True)


def fill_nan_nearest(arr2d: np.ndarray) -> np.ndarray:
    """Fill coastal land-sea mask NaNs with nearest valid land pixel."""
    mask = ~np.isfinite(arr2d)
    if not np.any(mask) or np.all(mask):
        return arr2d
    _, idx = distance_transform_edt(mask, return_indices=True)
    return arr2d[tuple(idx)]


def download_tobands_geotiff(
    col_id: str,
    bands: list[str],
    start: str,
    end: str,
    scale: int,
    max_retries: int = 6,
) -> tuple[np.ndarray, list[str], rasterio.Affine] | None:
    region = ee.Geometry.Rectangle(BBOX_COORDS)
    col = ee.ImageCollection(col_id).filterDate(start, end).select(bands)

    for attempt in range(max_retries):
        try:
            n = col.size().getInfo()
            if n == 0:
                return None
            img = col.toBands().toFloat().clip(region)
            band_names = img.bandNames().getInfo()
            url = img.getDownloadURL({
                "region": region,
                "scale": scale,
                "format": "GEO_TIFF",
                "crs": "EPSG:4326",
            })
            r = requests.get(url, timeout=180)
            r.raise_for_status()
            with MemoryFile(r.content) as mem:
                with mem.open() as src:
                    data = src.read()  # (n_bands, H, W)
                    transform = src.transform
                    nodata = src.nodata
                    if nodata is not None:
                        data = np.where(data == nodata, np.nan, data)
            return data, band_names, transform
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            wait = min(30.0, 2.5 * (2 ** attempt))
            tqdm.write(f"  [RETRY {attempt+1}/{max_retries}] {col_id} {start}: {str(exc)[:80]} (wait {wait:.1f}s)")
            time.sleep(wait)
    return None


def sample_stack_at_points(
    data: np.ndarray,
    band_names: list[str],
    transform: rasterio.Affine,
    upz_ids: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    prefix: str,
    expected_bands: list[str],
) -> pd.DataFrame:
    """Sample (n_bands, H, W) GeoTIFF at 544 Upazila centroids -> tidy (upazila_id, date, bands) DataFrame."""
    inv_t = ~transform
    cols_f, rows_f = inv_t * (lons, lats)
    rows = np.clip(np.floor(rows_f).astype(int), 0, data.shape[1] - 1)
    cols = np.clip(np.floor(cols_f).astype(int), 0, data.shape[2] - 1)

    # Match longest band name first so 'dewpoint_temperature_2m' never collides with 'temperature_2m'
    sorted_expected = sorted(expected_bands, key=len, reverse=True)
    by_date_band: dict[str, dict[str, np.ndarray]] = {}
    for b_idx, bname in enumerate(band_names):
        m = re.search(r"(\d{8})", bname)
        if not m:
            continue
        dt_raw = m.group(1)
        dt_str = f"{dt_raw[:4]}-{dt_raw[4:6]}-{dt_raw[6:8]}"

        matched_band = None
        for eb in sorted_expected:
            if bname.endswith("_" + eb) or bname == eb:
                matched_band = eb
                break
        if matched_band is None:
            continue

        arr2d = fill_nan_nearest(data[b_idx].astype(np.float32))
        vals = arr2d[rows, cols]
        by_date_band.setdefault(dt_str, {})[f"{prefix}_{matched_band}"] = vals

    frames = []
    for dt_str, bdict in sorted(by_date_band.items()):
        d = pd.DataFrame(bdict)
        d["upazila_id"] = upz_ids
        d["date"] = dt_str
        frames.append(d)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def extract_year(yr: int, upz_ids: np.ndarray, lons: np.ndarray, lats: np.ndarray) -> tuple[int, str]:
    out_path = OUT_DIR / f"upazilas_{yr}.parquet"
    if out_path.exists():
        return (yr, "cached")

    # 1. ERA5-Land in 4 quarterly GeoTIFFs (~14 MB each)
    quarters = [
        (f"{yr}-01-01", f"{yr}-04-01"),
        (f"{yr}-04-01", f"{yr}-07-01"),
        (f"{yr}-07-01", f"{yr}-10-01"),
        (f"{yr}-10-01", f"{yr + 1}-01-01"),
    ]
    e_parts = []
    for q0, q1 in quarters:
        res = download_tobands_geotiff("ECMWF/ERA5_LAND/DAILY_AGGR", ERA5_BANDS, q0, q1, scale=10000)
        if res is not None:
            e_parts.append(sample_stack_at_points(*res, upz_ids, lons, lats, "era5", ERA5_BANDS))

    if not e_parts:
        return (yr, "empty")
    df = pd.concat(e_parts, ignore_index=True)

    # 2. CHIRPS in 2 half-year GeoTIFFs (~12 MB each at 5.5 km)
    c_parts = []
    for h0, h1 in [(f"{yr}-01-01", f"{yr}-07-01"), (f"{yr}-07-01", f"{yr + 1}-01-01")]:
        res = download_tobands_geotiff("UCSB-CHG/CHIRPS/DAILY", ["precipitation"], h0, h1, scale=5500)
        if res is not None:
            c_parts.append(sample_stack_at_points(*res, upz_ids, lons, lats, "chirps", ["precipitation"]))
    if c_parts:
        df_c = pd.concat(c_parts, ignore_index=True)
        df = df.merge(df_c, on=["upazila_id", "date"], how="left")

    # 3. PERSIANN-CDR in 1 full-year GeoTIFF (~1.5 MB at 25 km, available 1983+)
    if yr >= 1983:
        res = download_tobands_geotiff(
            "NOAA/PERSIANN-CDR", ["precipitation"], f"{yr}-01-01", f"{yr + 1}-01-01", scale=25000
        )
        if res is not None:
            df_p = sample_stack_at_points(*res, upz_ids, lons, lats, "persiann", ["precipitation"])
            df = df.merge(df_p, on=["upazila_id", "date"], how="left")

    df.to_parquet(out_path, index=False)
    return (yr, f"ok ({len(df):,} rows)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=str, default=None)
    parser.add_argument("--start-year", type=int, default=1981)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    init_ee(args.project)
    meta = pd.read_csv(BND_DIR / "bd_upazilas_meta.csv")
    upz_ids = meta["upazila_id"].astype(str).to_numpy()
    lons = meta["centroid_lon"].to_numpy(dtype=float)
    lats = meta["centroid_lat"].to_numpy(dtype=float)

    years = list(range(args.start_year, args.end_year + 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(extract_year, yr, upz_ids, lons, lats) for yr in years]
        for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc="Upazila GEE GeoTIFF"):
            yr, status = fut.result()
            if not status.startswith("cached"):
                tqdm.write(f"  [{yr}] {status}")

    print("All 544-Upazila GEE extractions complete!", flush=True)


if __name__ == "__main__":
    main()
