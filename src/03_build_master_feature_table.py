"""
03_build_master_feature_table.py
--------------------------------
Merges QC'd Bangladesh NOAA station observations (1981-2025) with extracted
GEE daily covariates (ERA5-Land, CHIRPS, PERSIANN-CDR) and static terrain/coastal
covariates, converts all variables to SI units, engineers antecedent & harmonic
features, and writes:
  - data/interim/station_master_table.parquet
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
GEE_ST_DIR = INTERIM_DIR / "gee_station_extracts"


def calc_rh_pct(t_c: pd.Series, td_c: pd.Series) -> pd.Series:
    es = 6.112 * np.exp((17.67 * t_c) / (t_c + 243.5))
    ea = 6.112 * np.exp((17.67 * td_c) / (td_c + 243.5))
    return (100.0 * ea / es).clip(0.0, 100.0)


def calc_vpd_kpa(t_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
    es = 0.6108 * np.exp((17.27 * t_c) / (t_c + 237.3))
    return (es * (1.0 - rh_pct / 100.0)).clip(lower=0.0)


def assign_season(month: pd.Series) -> pd.Series:
    return month.map(
        {
            12: "DJF_Winter", 1: "DJF_Winter", 2: "DJF_Winter",
            3: "MAM_Premonsoon", 4: "MAM_Premonsoon", 5: "MAM_Premonsoon",
            6: "JJAS_Monsoon", 7: "JJAS_Monsoon", 8: "JJAS_Monsoon", 9: "JJAS_Monsoon",
            10: "ON_Postmonsoon", 11: "ON_Postmonsoon",
        }
    )


def engineer_gee_features(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """Standardize SI units & engineer physical + harmonic features for stations or upazilas."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values([id_col, "date"]).reset_index(drop=True)

    # ERA5-Land SI conversions
    df["era5_tmean_c"] = df["era5_temperature_2m"] - 273.15
    df["era5_tmax_c"] = df["era5_temperature_2m_max"] - 273.15
    df["era5_tmin_c"] = df["era5_temperature_2m_min"] - 273.15
    df["era5_tdew_c"] = df["era5_dewpoint_temperature_2m"] - 273.15
    df["era5_dtr_c"] = (df["era5_tmax_c"] - df["era5_tmin_c"]).clip(lower=0.0)
    df["era5_rh_pct"] = calc_rh_pct(df["era5_tmean_c"], df["era5_tdew_c"])
    df["era5_vpd_kpa"] = calc_vpd_kpa(df["era5_tmean_c"], df["era5_rh_pct"])
    df["era5_wind10m_ms"] = np.sqrt(
        df["era5_u_component_of_wind_10m"] ** 2 + df["era5_v_component_of_wind_10m"] ** 2
    )
    df["era5_srad_mjm2"] = (df["era5_surface_solar_radiation_downwards_sum"] / 1e6).clip(lower=0.0)
    df["era5_sp_hpa"] = df["era5_surface_pressure"] / 100.0
    df["era5_precip_mm"] = (df["era5_total_precipitation_sum"] * 1000.0).clip(lower=0.0)

    # Multi-source precipitation
    df["chirps_precip_mm"] = pd.to_numeric(df.get("chirps_precipitation", np.nan), errors="coerce").clip(lower=0.0)
    if "persiann_precipitation" in df.columns:
        df["persiann_precip_mm"] = pd.to_numeric(df["persiann_precipitation"], errors="coerce").clip(lower=0.0)
    else:
        df["persiann_precip_mm"] = np.nan

    # Antecedent 3-day cumulative rainfall & UTC/BST (+/-1 day) synoptic alignment
    df["era5_precip_3d"] = df.groupby(id_col)["era5_precip_mm"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["chirps_precip_3d"] = df.groupby(id_col)["chirps_precip_mm"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["era5_precip_lag1"] = df.groupby(id_col)["era5_precip_mm"].shift(1)
    df["chirps_precip_lag1"] = df.groupby(id_col)["chirps_precip_mm"].shift(1)
    df["persiann_precip_lag1"] = df.groupby(id_col)["persiann_precip_mm"].shift(1)
    df["era5_precip_lead1"] = df.groupby(id_col)["era5_precip_mm"].shift(-1)
    df["chirps_precip_lead1"] = df.groupby(id_col)["chirps_precip_mm"].shift(-1)
    df["persiann_precip_lead1"] = df.groupby(id_col)["persiann_precip_mm"].shift(-1)
    df["era5_tmean_lag1"] = df.groupby(id_col)["era5_tmean_c"].shift(1)
    df["era5_tmean_lead1"] = df.groupby(id_col)["era5_tmean_c"].shift(-1)
    df["precip_multi_mean"] = df[["era5_precip_mm", "chirps_precip_mm", "persiann_precip_mm"]].mean(axis=1)
    df["precip_multi_max"] = df[["era5_precip_mm", "chirps_precip_mm", "persiann_precip_mm"]].max(axis=1)

    # Temporal harmonics
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["doy"] = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2.0 * np.pi * df["doy"] / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * df["doy"] / 365.25)
    df["season"] = assign_season(df["month"])

    return df


def main() -> None:
    st_obs = pd.read_parquet(INTERIM_DIR / "bd_stations_daily_qc.parquet")
    st_obs["date"] = pd.to_datetime(st_obs["date"])
    st_obs["station_id"] = st_obs["station_id"].astype(str)

    static = pd.read_csv(GEE_ST_DIR / "station_static_covariates.csv", dtype={"station_id": str})

    gee_files = sorted(GEE_ST_DIR.glob("stations_*.parquet"))
    if not gee_files:
        raise FileNotFoundError(f"No GEE station parquet files found in {GEE_ST_DIR}")

    gee_df = pd.concat([pd.read_parquet(f) for f in gee_files], ignore_index=True)
    gee_df["date"] = pd.to_datetime(gee_df["date"])
    gee_df = gee_df[(gee_df["date"] >= "1981-01-01") & (gee_df["date"] <= "2025-12-31")].copy()
    gee_df["station_id"] = gee_df["station_id"].astype(str)
    gee_df = engineer_gee_features(gee_df, id_col="station_id")

    # Merge static covariates + ground observations
    master = gee_df.merge(
        static[["station_id", "lat", "lon", "climate_zone", "dem_m", "slope_deg", "dist_coast_deg", "dist_meghalaya_deg"]],
        on="station_id",
        how="left",
    )
    obs_cols = ["station_id", "date", "station_name", "tmean_c", "tmax_c", "tmin_c", "tdew_c", "rh_pct", "wind10m_ms", "precip_mm"]
    master = master.merge(st_obs[obs_cols], on=["station_id", "date"], how="inner")

    out_path = INTERIM_DIR / "station_master_table.parquet"
    master.to_parquet(out_path, index=False)
    print(f"Built master station feature table: {master.shape[0]:,} rows x {master.shape[1]} cols", flush=True)
    print(f"Date range: {master['date'].min().date()} to {master['date'].max().date()}", flush=True)
    print(f"Stations: {master['station_id'].nunique()} | Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
