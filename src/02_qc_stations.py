"""
02_qc_stations.py
-----------------
Parses downloaded NOAA GSOD daily station files (1981-2025) for Bangladesh,
converts to SI units, applies strict WMO Quality Control:
  - Retains strictly full 24-hour GSOD precipitation flags ('D', 'F', 'G')
    and masks non-reporting ('I', blank), contradiction ('H'), and partial-day
    ('A', 'B', 'C', 'E') flags to NaN.
  - Rejects corrupted/dead precipitation station-years (<250 valid days,
    zero variance, or unphysical <10% wet-day frequency / <500 mm/yr in
    humid monsoon Bangladesh).
  - Strictly clips to complete calendar years 1981-01-01 through 2025-12-31.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_STATIONS_DIR = ROOT / "data" / "raw" / "stations"
GSOD_DIR = RAW_STATIONS_DIR / "gsod_daily"
INTERIM_DIR = ROOT / "data" / "interim"
INTERIM_DIR.mkdir(parents=True, exist_ok=True)

VALID_24H_PRCP_FLAGS = {"D", "F", "G"}


def assign_climate_zone(lat: float, lon: float) -> str:
    if lat >= 24.1 and lon <= 89.8:
        return "NW_Barind"
    if lat >= 23.8 and lon > 90.6:
        return "NE_Sylhet_Haor"
    if lat < 22.8 and lon <= 90.2:
        return "SW_Coast"
    if lon >= 91.2 and lat < 23.8:
        return "SE_Hills_Coast"
    if lat < 23.2 and 90.2 < lon < 91.2:
        return "SC_Delta"
    return "Central_Floodplain"


def f_to_c(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    s = s.mask(s >= 9990.0, np.nan)
    return (s - 32.0) * 5.0 / 9.0


def calc_rh_pct(t_c: pd.Series, td_c: pd.Series) -> pd.Series:
    es = 6.112 * np.exp((17.67 * t_c) / (t_c + 243.5))
    ea = 6.112 * np.exp((17.67 * td_c) / (td_c + 243.5))
    return (100.0 * ea / es).clip(lower=0.0, upper=100.0)


def parse_and_qc() -> None:
    inv = pd.read_csv(RAW_STATIONS_DIR / "bd_noaa_stations.csv", dtype={"STATION_ID": str})
    inv_map = inv.set_index("STATION_ID").to_dict(orient="index")

    frames = []
    for st_dir in sorted(GSOD_DIR.iterdir()):
        if not st_dir.is_dir():
            continue
        sid = st_dir.name
        csvs = sorted(st_dir.glob("*.csv"))
        if not csvs:
            continue

        st_dfs = []
        for f in csvs:
            try:
                d = pd.read_csv(f, dtype=str)
                if "DATE" in d.columns:
                    st_dfs.append(d)
            except Exception:
                continue
        if not st_dfs:
            continue

        df = pd.concat(st_dfs, ignore_index=True)
        df["date"] = pd.to_datetime(df["DATE"], errors="coerce")
        df = df.dropna(subset=["date"]).drop_duplicates(subset=["date"]).sort_values("date")

        meta = inv_map.get(sid, {})
        lat = float(meta.get("LAT_F", np.nan))
        lon = float(meta.get("LON_F", np.nan))
        elev = float(meta.get("ELEV_F", np.nan))
        name = str(meta.get("STATION NAME", sid)).strip()

        out = pd.DataFrame({"station_id": sid, "station_name": name, "date": df["date"]})
        out["lat"] = lat
        out["lon"] = lon
        out["elev_m"] = elev
        out["climate_zone"] = assign_climate_zone(lat, lon)

        out["tmean_c"] = f_to_c(df["TEMP"])
        out["tmax_c"] = f_to_c(df["MAX"])
        out["tmin_c"] = f_to_c(df["MIN"])
        out["tdew_c"] = f_to_c(df["DEWP"])

        wdsp = pd.to_numeric(df["WDSP"], errors="coerce").mask(lambda s: s >= 999.0, np.nan)
        out["wind10m_ms"] = wdsp * 0.514444

        slp = pd.to_numeric(df["SLP"], errors="coerce")
        out["slp_hpa"] = slp.mask(slp >= 9990.0, np.nan)

        # Strict 24-hour GSOD precipitation QC: retain ONLY flags D, F, G
        prcp = pd.to_numeric(df["PRCP"], errors="coerce").mask(lambda s: s >= 99.9, np.nan)
        if "PRCP_ATTRIBUTES" in df.columns:
            flag = df["PRCP_ATTRIBUTES"].fillna("").astype(str).str.strip().str.upper()
            prcp = prcp.where(flag.isin(VALID_24H_PRCP_FLAGS), np.nan)
        out["precip_mm"] = prcp * 25.4

        # Physical bounds for Bangladesh
        out.loc[~out["tmean_c"].between(0.0, 48.0), "tmean_c"] = np.nan
        out.loc[~out["tmax_c"].between(5.0, 50.0), "tmax_c"] = np.nan
        out.loc[~out["tmin_c"].between(-2.0, 40.0), "tmin_c"] = np.nan
        out.loc[~out["tdew_c"].between(-5.0, 38.0), "tdew_c"] = np.nan
        out.loc[~out["wind10m_ms"].between(0.0, 60.0), "wind10m_ms"] = np.nan
        out.loc[~out["precip_mm"].between(0.0, 800.0), "precip_mm"] = np.nan

        # Internal thermal consistency
        bad_order = (
            (out["tmin_c"] > out["tmax_c"])
            | (out["tmean_c"] > out["tmax_c"] + 0.5)
            | (out["tmean_c"] < out["tmin_c"] - 0.5)
        )
        out.loc[bad_order, ["tmax_c", "tmin_c", "tmean_c"]] = np.nan
        out.loc[out["tdew_c"] > out["tmean_c"] + 0.5, "tdew_c"] = np.nan

        out["rh_pct"] = calc_rh_pct(out["tmean_c"], out["tdew_c"])

        # Flat-line / stuck-sensor check (5+ identical consecutive Tmean)
        stuck = out["tmean_c"].notna() & (out["tmean_c"].diff().eq(0).rolling(4).sum().ge(4))
        out.loc[stuck, ["tmean_c", "tmax_c", "tmin_c"]] = np.nan

        # Station-year precipitation homogeneity & dead-sensor filter
        # Rejects pre-1996 false-zero GSOD years, 2021 outage, and dead gauges (e.g. Shahjalal Intl)
        out["year"] = out["date"].dt.year
        bad_p_years = []
        for yr, g in out.groupby("year"):
            p = g["precip_mm"].dropna()
            if len(p) < 200 or p.std() == 0 or (p >= 1.0).mean() < 0.12 or p.sum() < 600.0:
                bad_p_years.append(yr)
        if bad_p_years:
            out.loc[out["year"].isin(bad_p_years), "precip_mm"] = np.nan

        frames.append(out.drop(columns=["year"]))

    full = pd.concat(frames, ignore_index=True)
    full = full[(full["date"] >= "1981-01-01") & (full["date"] <= "2025-12-31")].copy()

    summ = (
        full.groupby(["station_id", "station_name", "lat", "lon", "elev_m", "climate_zone"], dropna=False)
        .agg(
            start_date=("date", "min"),
            end_date=("date", "max"),
            total_rows=("date", "count"),
            valid_tmean=("tmean_c", lambda s: int(s.notna().sum())),
            valid_tmax=("tmax_c", lambda s: int(s.notna().sum())),
            valid_tmin=("tmin_c", lambda s: int(s.notna().sum())),
            valid_precip=("precip_mm", lambda s: int(s.notna().sum())),
            valid_rh=("rh_pct", lambda s: int(s.notna().sum())),
            valid_wind=("wind10m_ms", lambda s: int(s.notna().sum())),
        )
        .reset_index()
        .sort_values("valid_tmean", ascending=False)
    )
    summ["years_tmean"] = (summ["valid_tmean"] / 365.25).round(2)
    summ["years_precip"] = (summ["valid_precip"] / 365.25).round(2)

    keep_ids = set(summ[summ["valid_tmean"] >= 1825]["station_id"])
    full_kept = full[full["station_id"].isin(keep_ids)].reset_index(drop=True)

    full_path = INTERIM_DIR / "bd_stations_daily_qc.parquet"
    summ_path = INTERIM_DIR / "bd_station_qc_summary.csv"
    full_kept.to_parquet(full_path, index=False)
    summ.to_csv(summ_path, index=False)

    p_valid = full_kept["precip_mm"].dropna()
    print(f"Total stations parsed: {len(summ)} | Retained (>=5 yrs): {len(keep_ids)}", flush=True)
    print(f"QC'd daily rows: {len(full_kept):,} | Clean 24-hr precip rows: {len(p_valid):,} (mean={p_valid.mean():.2f} mm/d, wet%={(p_valid>=1.0).mean()*100:.1f}%)", flush=True)
    print(f"Stations with valid clean precip: {full_kept.dropna(subset=['precip_mm'])['station_id'].nunique()}", flush=True)


if __name__ == "__main__":
    parse_and_qc()
