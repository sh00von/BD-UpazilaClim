"""
05_generate_upazila_dataset.py
------------------------------
Generates the final homogeneous 45-year (1981-2025) BD-UpazilaClim dataset
across all 544 Bangladesh Admin-3 Upazilas with:
  1. Cross-year (+/-3 day) padding before feature engineering (zero Dec 31/Jan 1 truncation)
  2. Temporally homogeneous satellite/reanalysis + terrain models (zero GSOD step-jumps)
  3. Heteroscedastic regime-conditional 90% conformal bounds for precipitation (no 0.0 mm winter collapse)
  4. Harmonized FAO-56 Eq. 12 VPD & Penman-Monteith ET0
  5. WMO/ETCCDI-compliant 27 annual extreme indices:
     - 5-day calendar-day moving-window percentile thresholds (1981-2010 baseline)
     - Exact >=6-consecutive-day spell sums for WSDI and CSDI (Zhang et al., 2011)
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src_utils_import import engineer_gee_features, apply_eqm_additive, apply_eqm_multiplicative

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)
GEE_UPZ_DIR = INTERIM_DIR / "gee_upazila_extracts"


def calc_fao56_vpd_and_et0(
    tmax: np.ndarray,
    tmin: np.ndarray,
    rh_mean: np.ndarray,
    u10: np.ndarray,
    rs_mjm2: np.ndarray,
    elev_m: np.ndarray,
    lat_deg: np.ndarray,
    doy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Harmonized FAO-56 Eq. 12 VPD (kPa) and Penman-Monteith ET0 (mm/day)."""
    tmean = 0.5 * (tmax + tmin)
    u2 = u10 * (4.87 / np.log(67.8 * 10.0 - 5.42))
    P = 101.3 * (((293.0 - 0.0065 * np.clip(elev_m, 0, 2000)) / 293.0) ** 5.26)
    gamma = 0.000665 * P

    es_max = 0.6108 * np.exp((17.27 * tmax) / (tmax + 237.3))
    es_min = 0.6108 * np.exp((17.27 * tmin) / (tmin + 237.3))
    es = 0.5 * (es_max + es_min)
    ea = np.clip(es * (rh_mean / 100.0), 0.0, es)
    vpd = np.clip(es - ea, 0.0, None)
    delta = (4098.0 * (0.6108 * np.exp((17.27 * tmean) / (tmean + 237.3)))) / ((tmean + 237.3) ** 2)

    phi = np.deg2rad(lat_deg)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    sol_dec = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(sol_dec), -1.0, 1.0))
    ra = (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(sol_dec) + np.cos(phi) * np.cos(sol_dec) * np.sin(ws)
    )
    rso = np.maximum(0.1, (0.75 + 2e-5 * np.clip(elev_m, 0, 2000)) * ra)

    rns = 0.77 * rs_mjm2
    sigma = 4.903e-9
    rs_ratio = np.clip(rs_mjm2 / rso, 0.3, 1.0)
    rnl = (
        sigma
        * 0.5
        * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4)
        * (0.34 - 0.14 * np.sqrt(np.maximum(0.0, ea)))
        * (1.35 * rs_ratio - 0.35)
    )
    rn = rns - rnl

    num = 0.408 * delta * rn + gamma * (900.0 / (tmean + 273.0)) * u2 * vpd
    den = delta + gamma * (1.0 + 0.34 * u2)
    et0 = np.clip(num / den, 0.0, 18.0)
    return vpd, et0


def max_consecutive(mask: np.ndarray) -> int:
    if len(mask) == 0 or not np.any(mask):
        return 0
    padded = np.concatenate(([0], mask.astype(int), [0]))
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return int(np.max(ends - starts)) if len(starts) > 0 else 0


def spell_duration_sum(mask: np.ndarray, min_len: int = 6) -> int:
    """Official WMO/ETCCDI WSDI/CSDI: total days in ALL spells >= 6 consecutive days."""
    if len(mask) == 0 or not np.any(mask):
        return 0
    padded = np.concatenate(([0], mask.astype(int), [0]))
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    lengths = ends - starts
    return int(np.sum(lengths[lengths >= min_len]))


def compute_calendar_day_percentiles(base_df: pd.DataFrame) -> pd.DataFrame:
    """
    Official WMO/ETCCDI 5-day centered moving-window calendar-day percentiles
    (1981-2010 baseline) for TX90p, TN90p, TX10p, TN10p per Upazila.
    """
    b = base_df[["upazila_id", "doy", "tmax_c", "tmin_c"]].copy()
    # Map Feb 29 (doy 366) to doy 365 for 365-day calendar lookup
    b["doy365"] = np.minimum(b["doy"].values, 365)

    # Expand each observation to its 5-day centered window (d-2..d+2 mod 365)
    expanded = []
    for offset in (-2, -1, 0, 1, 2):
        tmp = b[["upazila_id", "tmax_c", "tmin_c"]].copy()
        tmp["doy365"] = ((b["doy365"].values - 1 + offset) % 365) + 1
        expanded.append(tmp)
    win = pd.concat(expanded, ignore_index=True)

    thr = (
        win.groupby(["upazila_id", "doy365"])
        .agg(
            tx90=("tmax_c", lambda s: float(np.nanpercentile(s, 90))),
            tn90=("tmin_c", lambda s: float(np.nanpercentile(s, 90))),
            tx10=("tmax_c", lambda s: float(np.nanpercentile(s, 10))),
            tn10=("tmin_c", lambda s: float(np.nanpercentile(s, 10))),
        )
        .reset_index()
    )
    return thr


def compute_etccdi_annual(df: pd.DataFrame) -> pd.DataFrame:
    """Compute WMO/ETCCDI-compliant annual extreme indices per Upazila (1981-2025)."""
    df = df.copy()
    df["doy"] = df["date"].dt.dayofyear
    df["doy365"] = np.minimum(df["doy"].values, 365)

    base = df[(df["year"] >= 1981) & (df["year"] <= 2010)]
    cal_thr = compute_calendar_day_percentiles(base)
    p_thr = (
        base.groupby("upazila_id")
        .agg(
            r95=("precip_mm", lambda s: float(np.nanpercentile(s[s >= 1.0], 95)) if np.any(s >= 1.0) else 50.0),
            r99=("precip_mm", lambda s: float(np.nanpercentile(s[s >= 1.0], 99)) if np.any(s >= 1.0) else 100.0),
        )
        .reset_index()
    )
    df = df.merge(cal_thr, on=["upazila_id", "doy365"], how="left").merge(p_thr, on="upazila_id", how="left")

    records = []
    for (uid, yr), g in df.groupby(["upazila_id", "year"]):
        p = g["precip_mm"].values
        tx = g["tmax_c"].values
        tn = g["tmin_c"].values
        wet = p >= 1.0
        r5 = pd.Series(p).rolling(5, min_periods=1).sum().values
        gt_tx90 = tx > g["tx90"].values
        lt_tn10 = tn < g["tn10"].values

        records.append({
            "upazila_id": uid,
            "year": int(yr),
            "PRCPTOT_mm": round(float(np.sum(p[wet])), 2),
            "RX1day_mm": round(float(np.max(p)), 2),
            "RX5day_mm": round(float(np.max(r5)), 2),
            "SDII_mm_day": round(float(np.mean(p[wet])) if np.any(wet) else 0.0, 2),
            "R10mm_days": int(np.sum(p >= 10.0)),
            "R20mm_days": int(np.sum(p >= 20.0)),
            "R50mm_days": int(np.sum(p >= 50.0)),
            "R95pTOT_mm": round(float(np.sum(p[wet & (p > g["r95"].iloc[0])])), 2),
            "R99pTOT_mm": round(float(np.sum(p[wet & (p > g["r99"].iloc[0])])), 2),
            "CDD_days": max_consecutive(p < 1.0),
            "CWD_days": max_consecutive(wet),
            "TXx_c": round(float(np.max(tx)), 2),
            "TNx_c": round(float(np.max(tn)), 2),
            "TXn_c": round(float(np.min(tx)), 2),
            "TNn_c": round(float(np.min(tn)), 2),
            "DTR_mean_c": round(float(np.mean(tx - tn)), 2),
            "TX90p_pct": round(float(np.mean(gt_tx90) * 100.0), 2),
            "TN90p_pct": round(float(np.mean(tn > g["tn90"].values) * 100.0), 2),
            "TX10p_pct": round(float(np.mean(tx < g["tx10"].values) * 100.0), 2),
            "TN10p_pct": round(float(np.mean(lt_tn10) * 100.0), 2),
            "SU25_days": int(np.sum(tx > 25.0)),
            "SU35_days": int(np.sum(tx > 35.0)),
            "TR20_days": int(np.sum(tn > 20.0)),
            "WSDI_days": spell_duration_sum(gt_tx90, min_len=6),
            "CSDI_days": spell_duration_sum(lt_tn10, min_len=6),
            "ET0_total_mm": round(float(np.sum(g["et0_mm"].values)), 2),
            "VPD_mean_kpa": round(float(np.mean(g["vpd_kpa"].values)), 3),
        })
    return pd.DataFrame(records)


def main() -> None:
    with (INTERIM_DIR / "models" / "production_models.pkl").open("rb") as f:
        bundle = pickle.load(f)
    models = bundle["models"]
    feats = bundle["features"]
    conformal = bundle["conformal"]

    static = pd.read_csv(GEE_UPZ_DIR / "upazila_static_covariates.csv")
    static = static.rename(columns={"centroid_lat": "lat", "centroid_lon": "lon"})
    static_cols = ["upazila_id", "upazila_name", "climate_zone", "lat", "lon", "dem_m", "slope_deg", "dist_coast_deg", "dist_meghalaya_deg"]

    # Load all 1981-2025 annual raw extracts and pad +/-3 days across year boundaries
    years = list(range(1981, 2026))  # 1981–2025 inclusive
    raw_by_yr = {}
    for yr in years:
        fp = GEE_UPZ_DIR / f"upazilas_{yr}.parquet"
        if fp.exists():
            raw_by_yr[yr] = pd.read_parquet(fp)

    out_parts = []
    total_pre_inv = 0
    total_rows = 0

    for yr in years:
        if yr not in raw_by_yr:
            continue
        cur = raw_by_yr[yr].copy()
        cur["date"] = pd.to_datetime(cur["date"])
        chunks = [cur]
        if (yr - 1) in raw_by_yr:
            prev = raw_by_yr[yr - 1].copy()
            prev["date"] = pd.to_datetime(prev["date"])
            chunks.insert(0, prev[prev["date"] >= f"{yr - 1}-12-28"])
        if (yr + 1) in raw_by_yr:
            nxt = raw_by_yr[yr + 1].copy()
            nxt["date"] = pd.to_datetime(nxt["date"])
            chunks.append(nxt[nxt["date"] <= f"{yr + 1}-01-03"])

        padded = pd.concat(chunks, ignore_index=True)
        df = engineer_gee_features(padded, id_col="upazila_id")
        df = df[df["year"] == yr].reset_index(drop=True)
        df = df.merge(static[static_cols], on="upazila_id", how="left")

        # Continuous variables inference
        for target in ["tmax_c", "tmin_c", "tmean_c", "rh_pct", "wind10m_ms"]:
            m = models[target]
            pred = df[m["raw_col"]].values + m["model"].predict(df[feats])
            pred = apply_eqm_additive(pred, m["eqm"][0], m["eqm"][1])
            df[target] = pred

        # Precipitation hurdle inference
        pm = models["precip_mm"]
        p_wet = pm["clf"].predict_proba(df[feats])[:, 1]
        raw_int = np.clip(pm["reg"].predict(df[feats]), 0.0, 600.0)
        eqm_int = apply_eqm_multiplicative(
            raw_int, pm["eqm"][0], pm["eqm"][1], mass_scale=pm.get("mass_scale", 1.0), cap=2.0
        )
        df["precip_mm"] = np.where(p_wet >= pm["thr"], np.maximum(1.0, eqm_int), 0.0)

        # Track pre-clamping thermal ordering rate, then enforce physical invariants
        pre_inv = int(((df["tmin_c"] > df["tmean_c"]) | (df["tmean_c"] > df["tmax_c"])).sum())
        total_pre_inv += pre_inv
        total_rows += len(df)
        df["tmin_c"] = np.minimum(df["tmin_c"], df["tmean_c"])
        df["tmax_c"] = np.maximum(df["tmax_c"], df["tmean_c"])
        df["rh_pct"] = df["rh_pct"].clip(0.0, 100.0)
        df["wind10m_ms"] = df["wind10m_ms"].clip(0.0, 60.0)
        df["srad_mjm2"] = df["era5_srad_mjm2"].clip(0.0, 35.0)

        # Harmonized FAO-56 Eq. 12 VPD & Penman-Monteith ET0
        vpd, et0 = calc_fao56_vpd_and_et0(
            df["tmax_c"].values, df["tmin_c"].values, df["rh_pct"].values,
            df["wind10m_ms"].values, df["srad_mjm2"].values,
            df["dem_m"].fillna(10.0).values, df["lat"].values, df["doy"].values,
        )
        df["vpd_kpa"] = vpd
        df["et0_mm"] = et0

        # Attach 90% Nested Conformal Uncertainty Bounds
        zs_key = df["climate_zone"].astype(str) + "__" + df["season"].astype(str)
        for t in ["tmax_c", "tmin_c", "tmean_c"]:
            gq = conformal[t]["global_q90"]
            zmap = conformal[t]["zone_season_q90"]
            hw = zs_key.map(zmap).fillna(gq).values
            df[f"{t}_q05"] = df[t].values - hw
            df[f"{t}_q95"] = df[t].values + hw

        # Heteroscedastic regime-conditional precipitation conformal bounds (no 0.0 mm winter collapse)
        pc = conformal["precip_mm"]
        is_wet = df["precip_mm"].values >= 1.0
        p_hw = np.where(
            is_wet,
            pc["wet_norm_q90"] * (pc["wet_scale_intercept"] + pc["wet_scale_slope"] * df["precip_mm"].values),
            pc["dry_upper_q90_mm"],
        )
        df["precip_mm_q05"] = np.maximum(0.0, df["precip_mm"].values - p_hw)
        df["precip_mm_q95"] = df["precip_mm"].values + p_hw

        keep = [
            "upazila_id", "upazila_name", "climate_zone", "date", "year",
            "tmax_c", "tmax_c_q05", "tmax_c_q95",
            "tmin_c", "tmin_c_q05", "tmin_c_q95",
            "tmean_c", "tmean_c_q05", "tmean_c_q95",
            "precip_mm", "precip_mm_q05", "precip_mm_q95",
            "rh_pct", "wind10m_ms", "srad_mjm2", "vpd_kpa", "et0_mm",
        ]
        out_parts.append(df[keep])
        if yr % 5 == 0 or yr == 2025:
            print(f"Processed through {yr} (pre-clamp thermal inv: {pre_inv}/{len(df)})", flush=True)

    full = pd.concat(out_parts, ignore_index=True)
    # NOTE: this writes one local file; at deposit time it is split into five
    # decade chunks (1981-1989, 1990-1999, 2000-2009, 2010-2019, 2020-2025) — see README/USAGE.py.
    daily_path = PROC_DIR / "BD_UpazilaClim_Daily_1981_2025.parquet"
    full.to_parquet(daily_path, index=False)

    print(f"Computing WMO/ETCCDI 5-day calendar-day moving-window indices (1981-2025)...", flush=True)
    etccdi = compute_etccdi_annual(full)
    etccdi_path = PROC_DIR / "BD_UpazilaClim_ETCCDI_Annual_1981_2025.csv"
    etccdi.to_csv(etccdi_path, index=False)

    print(f"\nDONE! Pre-clamping thermal adjustment rate: {100.0*total_pre_inv/total_rows:.3f}%", flush=True)
    print(f"National mean annual PRCPTOT (1981-2025): {etccdi['PRCPTOT_mm'].mean():.1f} +/- {etccdi['PRCPTOT_mm'].std():.1f} mm/yr", flush=True)
    print(f"Saved:\n  - {daily_path} ({len(full):,} rows)\n  - {etccdi_path} ({len(etccdi):,} rows)", flush=True)


if __name__ == "__main__":
    main()
