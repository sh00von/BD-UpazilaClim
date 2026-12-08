"""Minimal usage example for BD-UpazilaClim (1981-2025)."""

from pathlib import Path
import geopandas as gpd
import pandas as pd
import pyarrow.dataset as ds

PROC = Path("data/processed")
BND = Path("data/raw/boundaries/bd_upazilas.gpkg")

# 1. Load daily bias-corrected Upazila climate panel (five decade chunks,
#    as deposited on Zenodo; the pipeline script writes one local file
#    that is split into these chunks at deposit time)
DAILY_CHUNKS = [
    "BD_UpazilaClim_Daily_1981_1989.parquet",
    "BD_UpazilaClim_Daily_1990_1999.parquet",
    "BD_UpazilaClim_Daily_2000_2009.parquet",
    "BD_UpazilaClim_Daily_2010_2019.parquet",
    "BD_UpazilaClim_Daily_2020_2025.parquet",
]
daily = ds.dataset([PROC / f for f in DAILY_CHUNKS], format="parquet").to_table().to_pandas()
print("Daily panel shape:", daily.shape)

# Example: Inspect June 2022 monsoon rainfall in Sylhet Sadar
sylhet = daily[
    daily["upazila_name"].str.contains("Sylhet", case=False, na=False)
    & (daily["date"] >= "2022-06-10")
    & (daily["date"] <= "2022-06-22")
]
print(sylhet[["upazila_name", "date", "tmax_c", "precip_mm", "precip_mm_q05", "precip_mm_q95", "et0_mm"]].head(10))

# 2. Load annual WMO/ETCCDI extreme indices & join to Upazila geometries
etccdi = pd.read_csv(PROC / "BD_UpazilaClim_ETCCDI_Annual_1981_2025.csv")
upz_gdf = gpd.read_file(BND)
merged_2024 = upz_gdf.merge(etccdi[etccdi["year"] == 2024], on="upazila_id")
print("2024 Extreme RX5day max (mm):", merged_2024["RX5day_mm"].max())
