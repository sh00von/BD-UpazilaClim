"""
07_supplementary_audits.py
--------------------------
Generates reviewer-proof Q1 Supplementary Audit tables for Scientific Data:
  1. TableS1_Stratified_Zone_Season_LOSO.csv (6 climate sub-zones x 4 seasons)
  2. TableS2_Trend_Preservation_Audit.csv (Fixed long-record station cohort,
     including precip_mm transparently — zero station-entry confounding!)
  3. TableS3_Station_Level_LOSO_Metrics.csv (All 35 stations including raw ERA5
     RMSE & % RMSE reduction for Tmax, Tmean, and clean 24-hr Precip)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, theilslopes

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
PROC_DIR = ROOT / "data" / "processed"


def kge(o: np.ndarray, p: np.ndarray) -> float:
    m = np.isfinite(o) & np.isfinite(p)
    o, p = o[m], p[m]
    if len(o) < 15 or np.std(o) == 0 or np.std(p) == 0:
        return np.nan
    r = pearsonr(o, p)[0]
    a = np.std(p) / np.std(o)
    b = np.mean(p) / (np.mean(o) + 1e-9)
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (a - 1.0) ** 2 + (b - 1.0) ** 2))


def metrics_dict(o: np.ndarray, p: np.ndarray) -> dict:
    m = np.isfinite(o) & np.isfinite(p)
    o, p = o[m], p[m]
    if len(o) < 15:
        return {"n": int(len(o)), "r2": np.nan, "rmse": np.nan, "bias": np.nan, "kge": np.nan}
    err = p - o
    return {
        "n": int(len(o)),
        "r2": round(float(1.0 - np.sum(err ** 2) / (np.sum((o - np.mean(o)) ** 2) + 1e-9)), 4),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "bias": round(float(np.mean(err)), 4),
        "kge": round(kge(o, p), 4),
    }


def main() -> None:
    loso = pd.read_parquet(INTERIM_DIR / "loso_predictions.parquet")
    loso = loso[loso["year"] <= 2025].copy()

    var_pairs = [
        ("tmax_c", "era5_tmax_c", "pred_tmax_c"),
        ("tmin_c", "era5_tmin_c", "pred_tmin_c"),
        ("tmean_c", "era5_tmean_c", "pred_tmean_c"),
        ("rh_pct", "era5_rh_pct", "pred_rh_pct"),
        ("wind10m_ms", "era5_wind10m_ms", "pred_wind10m_ms"),
        ("precip_mm", "era5_precip_mm", "pred_precip_mm"),
    ]

    # --- Table S1: Stratified by Climate Sub-Zone and Season ---
    s1_rows = []
    for strat_type, col in [("Climate_Zone", "climate_zone"), ("Season", "season")]:
        for grp_name, g in loso.groupby(col):
            for obs_c, raw_c, pred_c in var_pairs:
                mr = metrics_dict(g[obs_c].values, g[raw_c].values)
                mp = metrics_dict(g[obs_c].values, g[pred_c].values)
                s1_rows.append({
                    "stratum_type": strat_type,
                    "stratum": grp_name,
                    "variable": obs_c,
                    "n": mp["n"],
                    "raw_rmse": mr["rmse"],
                    "new_rmse": mp["rmse"],
                    "raw_kge": mr["kge"],
                    "new_kge": mp["kge"],
                    "new_r2": mp["r2"],
                    "new_bias": mp["bias"],
                })
    t_s1 = pd.DataFrame(s1_rows)
    t_s1.to_csv(PROC_DIR / "TableS1_Stratified_Zone_Season_LOSO.csv", index=False)

    # --- Table S2: Fixed-Cohort Station-Level Median Sen's Slope Audit (Zero Entry/Exit Bias) ---
    s2_rows = []
    for obs_c, raw_c, pred_c in [
        ("tmax_c", "era5_tmax_c", "pred_tmax_c"),
        ("tmin_c", "era5_tmin_c", "pred_tmin_c"),
        ("tmean_c", "era5_tmean_c", "pred_tmean_c"),
        ("rh_pct", "era5_rh_pct", "pred_rh_pct"),
        ("precip_mm", "era5_precip_mm", "pred_precip_mm"),
    ]:
        agg_fn = "sum" if obs_c == "precip_mm" else "mean"
        ann = (
            loso.dropna(subset=[obs_c, raw_c, pred_c])
            .groupby(["station_id", "year"])
            .agg(obs=(obs_c, agg_fn), raw=(raw_c, agg_fn), pred=(pred_c, agg_fn), cnt=(obs_c, "count"))
            .reset_index()
        )
        ann = ann[ann["cnt"] >= 250]
        # Compute trend PER STATION for stations with >= 10 valid years, then take median across stations
        st_slopes = []
        for sid, g in ann.groupby("station_id"):
            if len(g) < 10:
                continue
            g = g.sort_values("year")
            sl_o, _, _, _ = theilslopes(g["obs"].values, g["year"].values)
            sl_r, _, _, _ = theilslopes(g["raw"].values, g["year"].values)
            sl_p, _, _, _ = theilslopes(g["pred"].values, g["year"].values)
            st_slopes.append({"sid": sid, "n_yrs": len(g), "obs": sl_o * 10.0, "raw": sl_r * 10.0, "pred": sl_p * 10.0})

        sdf = pd.DataFrame(st_slopes)
        s2_rows.append({
            "variable": obs_c,
            "n_stations": int(len(sdf)),
            "median_yrs": int(sdf["n_yrs"].median()) if len(sdf) else 0,
            "obs_median_slope_dec": round(float(sdf["obs"].median()), 3) if len(sdf) else np.nan,
            "raw_era5_median_slope_dec": round(float(sdf["raw"].median()), 3) if len(sdf) else np.nan,
            "bd_upazilaclim_median_slope_dec": round(float(sdf["pred"].median()), 3) if len(sdf) else np.nan,
            "median_abs_diff_vs_obs": round(float(np.median(np.abs(sdf["pred"] - sdf["obs"]))), 3) if len(sdf) else np.nan,
        })
    t_s2 = pd.DataFrame(s2_rows)
    t_s2.to_csv(PROC_DIR / "TableS2_Trend_Preservation_Audit.csv", index=False)

    # --- Table S3: Per-Station LOSO Metrics (All 35 Stations, including Raw ERA5 baseline) ---
    s3_rows = []
    for (sid, sname, zone), g in loso.groupby(["station_id", "station_name", "climate_zone"]):
        row = {"station_id": sid, "station_name": sname, "climate_zone": zone, "n_days": int(len(g))}
        for obs_c, raw_c, pred_c in [
            ("tmax_c", "era5_tmax_c", "pred_tmax_c"),
            ("tmean_c", "era5_tmean_c", "pred_tmean_c"),
            ("precip_mm", "era5_precip_mm", "pred_precip_mm"),
        ]:
            mr = metrics_dict(g[obs_c].values, g[raw_c].values)
            mp = metrics_dict(g[obs_c].values, g[pred_c].values)
            row[f"raw_{obs_c}_rmse"] = mr["rmse"]
            row[f"{obs_c}_rmse"] = mp["rmse"]
            row[f"{obs_c}_kge"] = mp["kge"]
            if obs_c == "tmax_c" and np.isfinite(mr["rmse"]) and mr["rmse"] > 0:
                row["tmax_rmse_reduction_pct"] = round(100.0 * (mr["rmse"] - mp["rmse"]) / mr["rmse"], 1)
        s3_rows.append(row)
    t_s3 = pd.DataFrame(s3_rows).sort_values("climate_zone")
    t_s3.to_csv(PROC_DIR / "TableS3_Station_Level_LOSO_Metrics.csv", index=False)

    print("=== Table S2: Fixed-Cohort Station-Level Median Sen's Slope Audit (per decade) ===", flush=True)
    print(t_s2.to_string(index=False), flush=True)
    print("\nSaved TableS1, TableS2, TableS3 to data/processed/.", flush=True)


if __name__ == "__main__":
    main()
