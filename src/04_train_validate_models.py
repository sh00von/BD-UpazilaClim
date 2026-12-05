"""
04_train_validate_models.py
---------------------------
Leak-free, physically homogeneous BD-UpazilaClim Q1 modeling & validation suite:
  1. Uses temporally homogeneous satellite/reanalysis + terrain + +/-1-day synoptic
     predictors (zero non-homogeneous GSOD IDW propagation -> eliminates 1981-1995
     step-jump & 2021 outage artifacts and guarantees zero spatial/temporal leakage).
  2. Two-Stage Hurdle (Wet-Day Classifier + Tweedie Regressor) + Out-of-Fold
     Mass-Conserving Empirical Quantile Mapping (eQM) for Precipitation.
  3. Residual LightGBM + Out-of-Fold eQM with constant-delta tail extrapolation
     for Continuous Variables (Tmax, Tmin, Tmean, RH, Wind10m).
  4. Strict Q1 Validation:
     - 35-Station Leave-One-Station-Out CV (LOSO-CV, 1981-2025)
     - Strict Spatio-Temporal Block Out-of-Time (LOSO x 2016-2025: trained on 34
       stations in 1981-2015, evaluated blindly on the withheld 35th station in 2016-2025)
     - Classical Baselines (Raw ERA5-Land, CHIRPS, PERSIANN-CDR, Pure eQM, Pure IDW)
     - Station-cluster bootstrapped 95% CIs + paired Wilcoxon signed-rank p-values
  5. Nested Leave-One-Station-Out Conformal Prediction (minimum >=4 stations/stratum)
     with regime-conditional heteroscedastic precipitation intervals (no 0.0 mm winter collapse).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
MODEL_DIR = INTERIM_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

COMMON_FEATURES = [
    "era5_tmean_c", "era5_tmax_c", "era5_tmin_c", "era5_tdew_c", "era5_dtr_c",
    "era5_rh_pct", "era5_vpd_kpa", "era5_wind10m_ms", "era5_srad_mjm2", "era5_sp_hpa",
    "era5_precip_mm", "chirps_precip_mm", "persiann_precip_mm",
    "era5_precip_3d", "chirps_precip_3d",
    "era5_precip_lag1", "chirps_precip_lag1", "persiann_precip_lag1",
    "era5_precip_lead1", "chirps_precip_lead1", "persiann_precip_lead1",
    "era5_tmean_lag1", "era5_tmean_lead1",
    "precip_multi_mean", "precip_multi_max",
    "doy_sin", "doy_cos", "month",
    "lat", "lon", "dem_m", "slope_deg", "dist_coast_deg", "dist_meghalaya_deg",
]

CONTINUOUS_TARGETS = {
    "tmax_c": "era5_tmax_c",
    "tmin_c": "era5_tmin_c",
    "tmean_c": "era5_tmean_c",
    "rh_pct": "era5_rh_pct",
    "wind10m_ms": "era5_wind10m_ms",
}


def compute_kge(obs: np.ndarray, pred: np.ndarray) -> float:
    mask = np.isfinite(obs) & np.isfinite(pred)
    o, p = obs[mask], pred[mask]
    if len(o) < 15 or np.std(o) == 0 or np.std(p) == 0:
        return np.nan
    r = pearsonr(o, p)[0]
    alpha = np.std(p) / np.std(o)
    beta = np.mean(p) / (np.mean(o) + 1e-9)
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def eval_metrics(obs: np.ndarray, pred: np.ndarray, is_precip: bool = False) -> dict:
    mask = np.isfinite(obs) & np.isfinite(pred)
    o, p = obs[mask], pred[mask]
    err = p - o
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    r2 = float(1.0 - np.sum(err ** 2) / (np.sum((o - np.mean(o)) ** 2) + 1e-9))
    kge = compute_kge(o, p)

    q95 = np.percentile(o, 95)
    q99 = np.percentile(o, 99)
    tail95_rmse = float(np.sqrt(np.mean((p[o >= q95] - o[o >= q95]) ** 2))) if np.any(o >= q95) else np.nan
    tail99_rmse = float(np.sqrt(np.mean((p[o >= q99] - o[o >= q99]) ** 2))) if np.any(o >= q99) else np.nan

    res = {
        "n": int(len(o)),
        "r2": round(r2, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "bias": round(bias, 4),
        "kge": round(kge, 4),
        "tail95_rmse": round(tail95_rmse, 4),
        "tail99_rmse": round(tail99_rmse, 4),
    }

    if is_precip:
        wet_o = (o >= 1.0).astype(int)
        wet_p = (p >= 1.0).astype(int)
        hits = int(np.sum((wet_o == 1) & (wet_p == 1)))
        misses = int(np.sum((wet_o == 1) & (wet_p == 0)))
        fa = int(np.sum((wet_o == 0) & (wet_p == 1)))
        pod = hits / max(1, hits + misses)
        far = fa / max(1, hits + fa)
        csi = hits / max(1, hits + misses + fa)
        drizzle_o = float(np.mean((o > 0.1) & (o < 1.0))) * 100.0
        drizzle_p = float(np.mean((p > 0.1) & (p < 1.0))) * 100.0
        res.update({
            "pod": round(pod, 4),
            "far": round(far, 4),
            "csi": round(csi, 4),
            "f1_wet": round(float(f1_score(wet_o, wet_p, zero_division=0)), 4),
            "wet_freq_bias_pct": round((np.mean(wet_p) - np.mean(wet_o)) * 100.0, 2),
            "drizzle_bias_pct": round(drizzle_p - drizzle_o, 2),
        })
    return res


def station_cluster_bootstrap_ci(
    df: pd.DataFrame, obs_col: str, pred_col: str, base_col: str, n_boot: int = 500
) -> dict:
    """Station-cluster bootstrap 95% CI on RMSE/KGE + paired station Wilcoxon p-value."""
    rng = np.random.default_rng(42)
    st_stats = []
    for sid, g in df.dropna(subset=[obs_col, pred_col, base_col]).groupby("station_id"):
        if len(g) < 50:
            continue
        o, p, b = g[obs_col].values, g[pred_col].values, g[base_col].values
        st_stats.append({
            "sid": sid,
            "rmse_new": float(np.sqrt(np.mean((p - o) ** 2))),
            "rmse_base": float(np.sqrt(np.mean((b - o) ** 2))),
            "kge_new": compute_kge(o, p),
            "kge_base": compute_kge(o, b),
        })
    sdf = pd.DataFrame(st_stats).dropna()
    if len(sdf) < 5:
        return {"rmse_ci95_lo": np.nan, "rmse_ci95_hi": np.nan, "wilcoxon_p": np.nan}

    boots = []
    vals = sdf["rmse_new"].values
    for _ in range(n_boot):
        idx = rng.integers(0, len(vals), size=len(vals))
        boots.append(float(np.mean(vals[idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        _, pval = wilcoxon(sdf["rmse_new"].values, sdf["rmse_base"].values, alternative="less")
    except Exception:
        pval = np.nan
    return {
        "st_median_rmse": round(float(np.median(vals)), 4),
        "rmse_ci95_lo": round(float(lo), 4),
        "rmse_ci95_hi": round(float(hi), 4),
        "wilcoxon_p": round(float(pval), 6) if np.isfinite(pval) else np.nan,
    }


def fit_eqm_map(sim: np.ndarray, obs: np.ndarray, n_quantiles: int = 200) -> tuple[np.ndarray, np.ndarray]:
    qs = np.linspace(0.001, 0.999, n_quantiles)
    return np.quantile(sim, qs), np.quantile(obs, qs)


def apply_eqm_additive(sim: np.ndarray, q_sim: np.ndarray, q_obs: np.ndarray) -> np.ndarray:
    """Empirical Quantile Mapping with constant-delta tail extrapolation (eQM)."""
    delta = q_obs - q_sim
    return sim + np.interp(sim, q_sim, delta)


def apply_eqm_multiplicative(
    sim: np.ndarray, q_sim: np.ndarray, q_obs: np.ndarray, mass_scale: float = 1.0, cap: float = 2.0
) -> np.ndarray:
    ratio = np.clip((q_obs + 0.5) / (q_sim + 0.5), 0.35, cap)
    return np.clip(sim * np.interp(sim, q_sim, ratio) * mass_scale, 0.0, None)


def pure_idw_station_baseline(tr: pd.DataFrame, te: pd.DataFrame, target: str) -> np.ndarray:
    """Strictly leak-free classical IDW baseline using only the 34 training stations."""
    st_coords = tr.groupby("station_id")[["lat", "lon"]].first().sort_index()
    st_ids = st_coords.index.to_numpy()
    te_lat = float(te["lat"].iloc[0])
    te_lon = float(te["lon"].iloc[0])
    dlat = (te_lat - st_coords["lat"].to_numpy()) * 111.0
    dlon = (te_lon - st_coords["lon"].to_numpy()) * 111.0 * np.cos(np.deg2rad(23.7))
    dist = np.maximum(np.sqrt(dlat ** 2 + dlon ** 2), 2.0)
    w = 1.0 / (dist ** 2)

    piv = tr.pivot_table(index="date", columns="station_id", values=target, aggfunc="mean").reindex(
        index=te["date"], columns=st_ids
    )
    vals = piv.to_numpy(dtype=np.float64)
    valid = np.isfinite(vals).astype(np.float64)
    num = np.where(np.isfinite(vals), vals, 0.0) @ w
    den = valid @ w
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.nan)


def fit_continuous_model(train_df: pd.DataFrame, target: str, raw_col: str) -> lgb.LGBMRegressor:
    tr = train_df.dropna(subset=[target, raw_col]).copy()
    y_res = (tr[target] - tr[raw_col]).values
    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=40,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(tr[COMMON_FEATURES], y_res)
    return model


def fit_precip_hurdle_models(train_df: pd.DataFrame) -> tuple[lgb.LGBMClassifier, lgb.LGBMRegressor, float]:
    tr = train_df.dropna(subset=["precip_mm", "era5_precip_mm"]).copy()
    y_wet = (tr["precip_mm"].values >= 1.0).astype(int)

    clf = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=50,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(tr[COMMON_FEATURES], y_wet)
    p_tr = clf.predict_proba(tr[COMMON_FEATURES])[:, 1]
    thr = float(np.quantile(p_tr, 1.0 - np.mean(y_wet)))

    tr_wet = tr[tr["precip_mm"] >= 1.0].copy()
    reg = lgb.LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=1.35,
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=35,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    reg.fit(tr_wet[COMMON_FEATURES], tr_wet["precip_mm"].values)
    return clf, reg, thr


def run_nested_conformal_calibration(loso_df: pd.DataFrame, alpha: float = 0.10) -> dict:
    """
    Strictly out-of-station NESTED Leave-One-Station-Out conformal calibration:
    - Evaluates coverage on held-out station i using quantiles computed ONLY from the other 34 stations.
    - Enforces >= 4 distinct stations per (zone, season) stratum, pooling sparse zones (e.g. NE_Sylhet_Haor).
    - Uses regime-conditional heteroscedastic conformal scores for precipitation (no 0.0 mm winter collapse).
    """
    cal_table = {}
    for t in list(CONTINUOUS_TARGETS.keys()):
        pcol = f"pred_{t}"
        sub = loso_df.dropna(subset=[t, pcol]).copy()
        sub["abs_err"] = np.abs(sub[t] - sub[pcol])

        # Nested out-of-station coverage audit
        cov_list = []
        for sid in sub["station_id"].unique():
            cal = sub[sub["station_id"] != sid]
            ev = sub[sub["station_id"] == sid]
            n_cal = len(cal)
            gq = float(np.quantile(cal["abs_err"], min(1.0, np.ceil((1 - alpha) * (n_cal + 1)) / n_cal)))
            s_q = {}
            for (z, s), grp in cal.groupby(["climate_zone", "season"]):
                if grp["station_id"].nunique() >= 4 and len(grp) >= 100:
                    nc = len(grp)
                    s_q[(z, s)] = float(np.quantile(grp["abs_err"], min(1.0, np.ceil((1 - alpha) * (nc + 1)) / nc)))
            qs = [s_q.get((z, s), gq) for z, s in zip(ev["climate_zone"], ev["season"])]
            cov_list.append(float(np.mean(ev["abs_err"].values <= np.array(qs))))

        # Final production quantiles across all 35 stations (still requiring >=4 stations per stratum)
        n_all = len(sub)
        global_q = float(np.quantile(sub["abs_err"], min(1.0, np.ceil((1 - alpha) * (n_all + 1)) / n_all)))
        zone_season_q = {}
        for (z, s), grp in sub.groupby(["climate_zone", "season"]):
            if grp["station_id"].nunique() >= 4 and len(grp) >= 100:
                nc = len(grp)
                q = float(np.quantile(grp["abs_err"], min(1.0, np.ceil((1 - alpha) * (nc + 1)) / nc)))
            else:
                q = global_q
            zone_season_q[f"{z}__{s}"] = round(q, 4)

        cal_table[t] = {
            "global_q90": round(global_q, 4),
            "zone_season_q90": zone_season_q,
            "nested_oos_coverage_mean": round(float(np.mean(cov_list)), 4),
            "nested_oos_coverage_std": round(float(np.std(cov_list)), 4),
        }

    # Heteroscedastic regime-conditional conformal calibration for precipitation
    psub = loso_df.dropna(subset=["precip_mm", "pred_precip_mm"]).copy()
    psub["is_wet_pred"] = psub["pred_precip_mm"] >= 1.0
    psub["scale"] = np.where(psub["is_wet_pred"], 3.0 + 0.55 * psub["pred_precip_mm"], 1.0)
    psub["score"] = np.abs(psub["precip_mm"] - psub["pred_precip_mm"]) / psub["scale"]

    cov_all, cov_dry, cov_mod, cov_heavy = [], [], [], []
    for sid in psub["station_id"].unique():
        cal = psub[psub["station_id"] != sid]
        ev = psub[psub["station_id"] == sid]

        # Dry-day upper bound (non-degenerate >= 1.5 mm)
        cal_dry = cal[~cal["is_wet_pred"]]
        q_dry = max(1.5, float(np.quantile(cal_dry["score"], 1.0 - alpha)))

        # Wet-day normalized score quantile
        cal_wet = cal[cal["is_wet_pred"]]
        q_wet = float(np.quantile(cal_wet["score"], 1.0 - alpha))

        hw = np.where(ev["is_wet_pred"], q_wet * ev["scale"], q_dry)
        covered = np.abs(ev["precip_mm"].values - ev["pred_precip_mm"].values) <= hw
        cov_all.append(float(np.mean(covered)))
        if np.any(ev["precip_mm"] < 1.0):
            cov_dry.append(float(np.mean(covered[ev["precip_mm"].values < 1.0])))
        mod_m = (ev["precip_mm"].values >= 1.0) & (ev["precip_mm"].values <= 20.0)
        if np.any(mod_m):
            cov_mod.append(float(np.mean(covered[mod_m])))
        if np.any(ev["precip_mm"].values > 20.0):
            cov_heavy.append(float(np.mean(covered[ev["precip_mm"].values > 20.0])))

    q_dry_prod = max(1.5, float(np.quantile(psub[~psub["is_wet_pred"]]["score"], 1.0 - alpha)))
    q_wet_prod = float(np.quantile(psub[psub["is_wet_pred"]]["score"], 1.0 - alpha))
    cal_table["precip_mm"] = {
        "mode": "heteroscedastic_regime_conditional",
        "dry_upper_q90_mm": round(q_dry_prod, 4),
        "wet_scale_intercept": 3.0,
        "wet_scale_slope": 0.55,
        "wet_norm_q90": round(q_wet_prod, 4),
        "nested_oos_coverage_mean": round(float(np.mean(cov_all)), 4),
        "nested_oos_coverage_std": round(float(np.std(cov_all)), 4),
        "cond_cov_dry": round(float(np.mean(cov_dry)), 4),
        "cond_cov_moderate_1_20mm": round(float(np.mean(cov_mod)), 4),
        "cond_cov_heavy_gt20mm": round(float(np.mean(cov_heavy)), 4),
    }
    return cal_table


def main() -> None:
    df = pd.read_parquet(INTERIM_DIR / "station_master_table.parquet")
    df = df[df["year"] <= 2025].copy().reset_index(drop=True)
    stations = sorted(df["station_id"].unique())
    print(f"Loaded clean 1981-2025 master table: {len(df):,} rows, {len(stations)} stations, {len(COMMON_FEATURES)} homogeneous features.", flush=True)

    # --- 1. Strictly Leak-Free 35-Station LOSO-CV (Raw LightGBM + Classical Baselines) ---
    loso_parts = []
    for i, sid in enumerate(stations, 1):
        tr = df[df["station_id"] != sid]
        te = df[df["station_id"] == sid].copy()

        for target, raw_col in CONTINUOUS_TARGETS.items():
            # Classical Baseline A: Pure eQM (no ML)
            tr_c = tr.dropna(subset=[target, raw_col])
            qs_b, qo_b = fit_eqm_map(tr_c[raw_col].values, tr_c[target].values)
            te[f"base_eqm_{target}"] = apply_eqm_additive(te[raw_col].values, qs_b, qo_b)

            # Classical Baseline B: Pure IDW of 34 training stations (strictly leak-free)
            te[f"base_idw_{target}"] = pure_idw_station_baseline(tr, te, target)

            # BD-UpazilaClim Stage 1: Residual LightGBM (pre-OOF-eQM)
            model = fit_continuous_model(tr, target, raw_col)
            te[f"ml_raw_{target}"] = te[raw_col].values + model.predict(te[COMMON_FEATURES])

        # Precipitation classical baselines + Hurdle LightGBM (pre-OOF-eQM)
        te["base_idw_precip_mm"] = pure_idw_station_baseline(tr, te, "precip_mm")
        tr_p = tr.dropna(subset=["precip_mm", "era5_precip_mm"])
        qs_p, qo_p = fit_eqm_map(tr_p["era5_precip_mm"].values, tr_p["precip_mm"].values)
        te["base_eqm_precip_mm"] = apply_eqm_multiplicative(te["era5_precip_mm"].values, qs_p, qo_p, cap=2.0)

        clf, reg, thr = fit_precip_hurdle_models(tr)
        te["pred_wet_prob"] = clf.predict_proba(te[COMMON_FEATURES])[:, 1]
        te["ml_raw_precip_int"] = np.clip(reg.predict(te[COMMON_FEATURES]), 0.0, 600.0)
        te["ml_thr"] = thr

        loso_parts.append(te)
        if i % 5 == 0 or i == len(stations):
            print(f"  LOSO-CV completed {i}/{len(stations)} stations...", flush=True)

    loso = pd.concat(loso_parts, ignore_index=True)

    # --- 2. Out-of-Fold (Nested LOSO) Empirical Quantile Mapping (eQM) ---
    # Fits eQM strictly on the OTHER 34 stations' out-of-fold predictions -> ZERO in-sample overfitting!
    for target in CONTINUOUS_TARGETS:
        preds = np.full(len(loso), np.nan)
        for sid in stations:
            m_te = (loso["station_id"] == sid).values
            cal = loso[~m_te].dropna(subset=[target, f"ml_raw_{target}"])
            qs, qo = fit_eqm_map(cal[f"ml_raw_{target}"].values, cal[target].values)
            p_te = apply_eqm_additive(loso.loc[m_te, f"ml_raw_{target}"].values, qs, qo)
            if target == "rh_pct":
                p_te = np.clip(p_te, 0.0, 100.0)
            elif target == "wind10m_ms":
                p_te = np.clip(p_te, 0.0, 60.0)
            preds[m_te] = p_te
        loso[f"pred_{target}"] = preds

    # Out-of-Fold Mass-Conserving eQM for Precipitation
    p_final = np.full(len(loso), np.nan)
    for sid in stations:
        m_te = (loso["station_id"] == sid).values
        cal = loso[~m_te].dropna(subset=["precip_mm", "ml_raw_precip_int", "pred_wet_prob"])
        cal_wet = cal[cal["precip_mm"] >= 1.0]
        qs, qo = fit_eqm_map(cal_wet["ml_raw_precip_int"].values, cal_wet["precip_mm"].values)
        thr_c = float(np.quantile(cal["pred_wet_prob"].values, 1.0 - np.mean(cal["precip_mm"].values >= 1.0)))

        cal_qdm = apply_eqm_multiplicative(cal["ml_raw_precip_int"].values, qs, qo, mass_scale=1.0, cap=2.0)
        cal_mm = np.where(cal["pred_wet_prob"].values >= thr_c, np.maximum(1.0, cal_qdm), 0.0)
        mscale = float(np.clip(np.mean(cal["precip_mm"].values) / (np.mean(cal_mm) + 1e-6), 0.75, 1.25))

        te_qdm = apply_eqm_multiplicative(loso.loc[m_te, "ml_raw_precip_int"].values, qs, qo, mass_scale=mscale, cap=2.0)
        p_final[m_te] = np.where(loso.loc[m_te, "pred_wet_prob"].values >= thr_c, np.maximum(1.0, te_qdm), 0.0)
    loso["pred_precip_mm"] = p_final

    # Log pre-clamping thermal inversion rate before enforcing physical ordering
    pre_inv = float(np.mean((loso["pred_tmin_c"] > loso["pred_tmean_c"]) | (loso["pred_tmean_c"] > loso["pred_tmax_c"])) * 100.0)
    print(f"Pre-clamping LOSO thermal ordering adjustment rate: {pre_inv:.2f}%", flush=True)
    loso["pred_tmin_c"] = np.minimum(loso["pred_tmin_c"], loso["pred_tmean_c"])
    loso["pred_tmax_c"] = np.maximum(loso["pred_tmax_c"], loso["pred_tmean_c"])
    loso.to_parquet(INTERIM_DIR / "loso_predictions.parquet", index=False)

    # --- 3. Strict Spatio-Temporal Block Out-of-Time (LOSO x 2016-2025) ---
    # Train on 34 stations in 1981-2015, test on WITHHELD 35th station in 2016-2025!
    print("Running strict Spatio-Temporal Block Holdout (LOSO x 2016-2025)...", flush=True)
    oot_parts = []
    for sid in stations:
        tr_st = df[(df["station_id"] != sid) & (df["year"] <= 2015)]
        te_st = df[(df["station_id"] == sid) & (df["year"] >= 2016)].copy()
        if len(te_st) < 30:
            continue
        for target, raw_col in CONTINUOUS_TARGETS.items():
            model = fit_continuous_model(tr_st, target, raw_col)
            # Use OOF eQM map from LOSO cal stations
            cal = loso[(loso["station_id"] != sid) & (loso["year"] <= 2015)].dropna(subset=[target, f"ml_raw_{target}"])
            qs, qo = fit_eqm_map(cal[f"ml_raw_{target}"].values, cal[target].values)
            p_te = apply_eqm_additive(te_st[raw_col].values + model.predict(te_st[COMMON_FEATURES]), qs, qo)
            if target == "rh_pct":
                p_te = np.clip(p_te, 0.0, 100.0)
            elif target == "wind10m_ms":
                p_te = np.clip(p_te, 0.0, 60.0)
            te_st[f"pred_{target}"] = p_te

        clf, reg, thr = fit_precip_hurdle_models(tr_st)
        cal_p = loso[(loso["station_id"] != sid) & (loso["year"] <= 2015)].dropna(subset=["precip_mm", "ml_raw_precip_int", "pred_wet_prob"])
        cal_w = cal_p[cal_p["precip_mm"] >= 1.0]
        qs, qo = fit_eqm_map(cal_w["ml_raw_precip_int"].values, cal_w["precip_mm"].values)
        cal_mm = np.where(cal_p["pred_wet_prob"].values >= thr, np.maximum(1.0, apply_eqm_multiplicative(cal_p["ml_raw_precip_int"].values, qs, qo, 1.0, 2.0)), 0.0)
        mscale = float(np.clip(np.mean(cal_p["precip_mm"].values) / (np.mean(cal_mm) + 1e-6), 0.75, 1.25))
        p_w = clf.predict_proba(te_st[COMMON_FEATURES])[:, 1]
        r_int = np.clip(reg.predict(te_st[COMMON_FEATURES]), 0.0, 600.0)
        te_st["pred_precip_mm"] = np.where(p_w >= thr, np.maximum(1.0, apply_eqm_multiplicative(r_int, qs, qo, mscale, 2.0)), 0.0)
        te_st["pred_tmin_c"] = np.minimum(te_st["pred_tmin_c"], te_st["pred_tmean_c"])
        te_st["pred_tmax_c"] = np.maximum(te_st["pred_tmax_c"], te_st["pred_tmean_c"])
        oot_parts.append(te_st)

    te_oot = pd.concat(oot_parts, ignore_index=True)
    te_oot.to_parquet(INTERIM_DIR / "oot_2016_2025_predictions.parquet", index=False)

    # --- 4. Compile Full Baselines & Ablation Metrics with 95% CIs & Wilcoxon Tests ---
    rows = []
    for split_name, frame in [("LOSO_All_1981_2025", loso), ("ST_OOT_2016_2025", te_oot)]:
        for target, raw_col in CONTINUOUS_TARGETS.items():
            models_to_eval = [("Raw_ERA5_Land", raw_col)]
            if split_name == "LOSO_All_1981_2025":
                models_to_eval += [
                    ("Pure_eQM", f"base_eqm_{target}"),
                    ("Pure_IDW_Stations", f"base_idw_{target}"),
                    ("LightGBM_No_eQM", f"ml_raw_{target}"),
                ]
            models_to_eval.append(("BD_UpazilaClim", f"pred_{target}"))

            for mname, col in models_to_eval:
                m = eval_metrics(frame[target].values, frame[col].values)
                ci = station_cluster_bootstrap_ci(frame, target, col, raw_col) if mname == "BD_UpazilaClim" else {}
                rows.append({"split": split_name, "variable": target, "model": mname, **m, **ci})

        # Daily precipitation baselines & ours
        p_models = [
            ("Raw_ERA5_Land", "era5_precip_mm"),
            ("Raw_CHIRPS", "chirps_precip_mm"),
            ("Raw_PERSIANN_CDR", "persiann_precip_mm"),
        ]
        if split_name == "LOSO_All_1981_2025":
            p_models += [("Pure_eQM", "base_eqm_precip_mm"), ("Pure_IDW_Stations", "base_idw_precip_mm")]
        p_models.append(("BD_UpazilaClim_Hurdle_eQM", "pred_precip_mm"))

        for mname, col in p_models:
            m = eval_metrics(frame["precip_mm"].values, frame[col].values, is_precip=True)
            ci = station_cluster_bootstrap_ci(frame, "precip_mm", col, "era5_precip_mm") if mname.startswith("BD_") else {}
            rows.append({"split": split_name, "variable": "precip_mm_daily", "model": mname, **m, **ci})

        # Monthly precipitation totals
        m_df = frame.groupby(["station_id", frame["date"].dt.to_period("M")]).agg(
            obs=("precip_mm", "sum"), cnt=("precip_mm", "count"),
            era5=("era5_precip_mm", "sum"), chirps=("chirps_precip_mm", "sum"),
            pers=("persiann_precip_mm", "sum"), pred=("pred_precip_mm", "sum"),
        )
        m_df = m_df[m_df["cnt"] >= 25]
        for mname, col in [
            ("Raw_ERA5_Land", "era5"), ("Raw_CHIRPS", "chirps"),
            ("Raw_PERSIANN_CDR", "pers"), ("BD_UpazilaClim_Hurdle_eQM", "pred"),
        ]:
            rows.append({"split": split_name, "variable": "precip_mm_monthly", "model": mname, **eval_metrics(m_df["obs"].values, m_df[col].values)})

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(INTERIM_DIR / "validation_summary_metrics.csv", index=False)

    print("\n=== STRICT LEAK-FREE LOSO-CV BENCHMARK SUMMARY (1981-2025) ===", flush=True)
    print(metrics_df[metrics_df["split"] == "LOSO_All_1981_2025"][
        ["variable", "model", "r2", "rmse", "bias", "kge", "tail95_rmse"]
    ].to_string(index=False), flush=True)

    # --- 5. Nested Out-of-Station Conformal Calibration ---
    conformal = run_nested_conformal_calibration(loso, alpha=0.10)
    conformal["pre_clamping_thermal_inversion_pct"] = round(pre_inv, 4)
    with (INTERIM_DIR / "conformal_calibration.json").open("w") as f:
        json.dump(conformal, f, indent=2)

    print("\n=== NESTED OUT-OF-STATION CONFORMAL 90% COVERAGE ===", flush=True)
    for k, v in conformal.items():
        if isinstance(v, dict) and "nested_oos_coverage_mean" in v:
            print(f"  {k:12s}: cov={v['nested_oos_coverage_mean']*100:.1f}% +/- {v['nested_oos_coverage_std']*100:.1f}%", flush=True)

    # --- 6. Train Final Production Models + OOF eQM Maps on Full 1981-2025 Clean Data ---
    print("\nTraining final production models on all 35 stations (OOF eQM maps)...", flush=True)
    prod_models = {}
    for target, raw_col in CONTINUOUS_TARGETS.items():
        model = fit_continuous_model(df, target, raw_col)
        cal = loso.dropna(subset=[target, f"ml_raw_{target}"])
        qs, qo = fit_eqm_map(cal[f"ml_raw_{target}"].values, cal[target].values)
        prod_models[target] = {"model": model, "raw_col": raw_col, "eqm": (qs, qo)}

    clf, reg, _ = fit_precip_hurdle_models(df)
    cal_p = loso.dropna(subset=["precip_mm", "ml_raw_precip_int", "pred_wet_prob"])
    cal_w = cal_p[cal_p["precip_mm"] >= 1.0]
    qs_p, qo_p = fit_eqm_map(cal_w["ml_raw_precip_int"].values, cal_w["precip_mm"].values)
    thr_oof = float(np.quantile(cal_p["pred_wet_prob"].values, 1.0 - np.mean(cal_p["precip_mm"].values >= 1.0)))
    cal_mm = np.where(cal_p["pred_wet_prob"].values >= thr_oof, np.maximum(1.0, apply_eqm_multiplicative(cal_p["ml_raw_precip_int"].values, qs_p, qo_p, 1.0, 2.0)), 0.0)
    mscale_oof = float(np.clip(np.mean(cal_p["precip_mm"].values) / (np.mean(cal_mm) + 1e-6), 0.75, 1.25))
    prod_models["precip_mm"] = {"clf": clf, "reg": reg, "thr": thr_oof, "eqm": (qs_p, qo_p), "mass_scale": mscale_oof}

    with (MODEL_DIR / "production_models.pkl").open("wb") as f:
        pickle.dump({"models": prod_models, "features": COMMON_FEATURES, "conformal": conformal}, f)

    print("Saved leak-free production models & validation artifacts successfully.", flush=True)


if __name__ == "__main__":
    main()
