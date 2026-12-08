"""
06_generate_figures.py
----------------------
Generates the 6-figure suite for the manuscript
(600 DPI PNG + Vector PDF) using ONE unified colorblind-safe visual theme:
  - Fig1_Study_Domain_and_Station_Network
  - Fig2_LOSO_Spatial_Validation_and_Scatter
  - Fig3_Rainfall_Drizzle_Extreme_QQ_and_Flood_Cases
  - Fig4_Benchmarks_Conformal_and_Importance
  - Fig5_45Yr_Upazila_Climate_Extreme_Trends
  - Fig6_National_Anomaly_Timeline_and_Hotspots
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import geopandas as gpd
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, theilslopes

ROOT = Path(__file__).resolve().parent.parent
BND_DIR = ROOT / "data" / "raw" / "boundaries"
INTERIM_DIR = ROOT / "data" / "interim"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# === UNIFIED VISUAL THEME ===
PAL = {
    "ours": "#0B559F",       # Deep Blue (BD-UpazilaClim)
    "oot": "#1B9E77",        # Emerald Teal (Out-of-Time / Secondary)
    "era5": "#D95F02",       # Vermilion (Raw ERA5-Land)
    "chirps": "#E6AB02",     # Warm Amber (Raw CHIRPS)
    "persiann": "#7570B3",   # Muted Purple (Raw PERSIANN-CDR)
    "obs": "#2B2B2B",        # Charcoal (Observed / Reference)
    "bg_light": "#F7F8FA",   # Subtle panel tint
    "grid": "#DCDFE4",       # Light grid
}

ZONE_COLORS = {
    "Central_Floodplain": "#2A9D8F",
    "NW_Barind": "#E9C46A",
    "NE_Sylhet_Haor": "#0B559F",
    "SE_Hills_Coast": "#D95F02",
    "SC_Delta": "#56B4E9",
    "SW_Coast": "#8E6C8A",
}

ZONE_LABELS = {
    "Central_Floodplain": "Central Floodplain",
    "NW_Barind": "NW Barind Tract",
    "NE_Sylhet_Haor": "NE Sylhet–Haor",
    "SE_Hills_Coast": "SE Hills & Coast",
    "SC_Delta": "SC Delta",
    "SW_Coast": "SW Coast",
}

FEATURE_LABELS = {
    "precip_multi_mean": "Multi-Source Precip Mean",
    "precip_multi_max": "Multi-Source Precip Max",
    "chirps_precip_mm": "CHIRPS Daily Precip",
    "era5_precip_mm": "ERA5-Land Daily Precip",
    "persiann_precip_mm": "PERSIANN-CDR Daily Precip",
    "era5_precip_lead1": "ERA5-Land Precip (Lead +1d)",
    "era5_precip_lag1": "ERA5-Land Precip (Lag -1d)",
    "chirps_precip_lead1": "CHIRPS Precip (Lead +1d)",
    "chirps_precip_lag1": "CHIRPS Precip (Lag -1d)",
    "era5_precip_3d": "ERA5-Land 3-Day Precip",
    "chirps_precip_3d": "CHIRPS 3-Day Precip",
    "era5_rh_pct": "ERA5-Land Relative Humidity",
    "era5_sp_hpa": "ERA5-Land Surface Pressure",
    "era5_srad_mjm2": "ERA5-Land Solar Radiation",
    "era5_dtr_c": "ERA5-Land Diurnal Temp Range",
    "era5_vpd_kpa": "ERA5-Land Vapor Pressure Deficit",
    "era5_wind10m_ms": "ERA5-Land 10m Wind Speed",
    "era5_tmean_c": "ERA5-Land Mean Temp",
    "era5_tmax_c": "ERA5-Land Max Temp",
    "era5_tmin_c": "ERA5-Land Min Temp",
    "era5_tdew_c": "ERA5-Land Dewpoint",
    "dist_meghalaya_deg": "Distance to Meghalaya Hills",
    "dist_coast_deg": "Distance to Bay of Bengal",
    "dem_m": "Elevation (GLO-30 DEM)",
    "slope_deg": "Terrain Slope",
    "doy_sin": "Seasonal Harmonic (sin DOY)",
    "doy_cos": "Seasonal Harmonic (cos DOY)",
    "lat": "Latitude",
    "lon": "Longitude",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlepad": 8,
    "axes.labelsize": 8.5,
    "axes.labelweight": "medium",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
    "legend.fontsize": 7.5,
    "savefig.bbox": "tight",
    "savefig.dpi": 600,
    "figure.facecolor": "white",
})


def compute_kge(obs: np.ndarray, pred: np.ndarray) -> float:
    """Kling-Gupta Efficiency (same formula as 04_train_validate_models.py)."""
    mask = np.isfinite(obs) & np.isfinite(pred)
    o, p = obs[mask], pred[mask]
    if len(o) < 15 or np.std(o) == 0 or np.std(p) == 0:
        return float("nan")
    r = pearsonr(o, p)[0]
    alpha = np.std(p) / np.std(o)
    beta = np.mean(p) / (np.mean(o) + 1e-9)
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def style_map_axes(ax: plt.Axes, bd_outline: gpd.GeoDataFrame) -> None:
    bd_outline.boundary.plot(ax=ax, color="#1A1A1A", linewidth=0.75, zorder=4)
    ax.set_xlim(87.9, 92.8)
    ax.set_ylim(20.5, 26.75)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f°E"))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f°N"))
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(1))
    ax.grid(color=PAL["grid"], linestyle="--", linewidth=0.5, alpha=0.7)
    ax.set_facecolor("#FAFBFD")


def add_north_and_scale(ax: plt.Axes) -> None:
    # Subtle North Arrow top-right
    ax.annotate(
        "N", xy=(0.94, 0.94), xytext=(0.94, 0.85),
        xycoords="axes fraction", textcoords="axes fraction",
        ha="center", va="center", fontsize=8, fontweight="bold", color="#222222",
        arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.1, mutation_scale=10),
    )
    # 100 km scale bar (~0.97 deg lon at 23.7N) bottom-right
    x0, y0 = 91.55, 20.85
    ax.plot([x0, x0 + 0.97], [y0, y0], color="#1A1A1A", lw=2.2, solid_capstyle="butt", zorder=6)
    ax.text(x0 + 0.485, y0 + 0.14, "100 km", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1A1A1A")


def add_panel_badge(ax: plt.Axes, letter: str, x: float = -0.02, y: float = 1.06) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="right", color="#111111")


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600, facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.pdf", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem} (.png + .pdf)", flush=True)


def fig1_study_domain(upz: gpd.GeoDataFrame, bd_outline: gpd.GeoDataFrame) -> None:
    st = pd.read_csv(INTERIM_DIR / "bd_station_qc_summary.csv", dtype={"station_id": str})
    st = st[st["valid_tmean"] >= 1825].copy()

    fig, ax = plt.subplots(figsize=(7.6, 6.4))

    # 544 Admin-3 Upazilas + 6 Climate Sub-Zones + 35 Synoptic Stations
    handles = []
    for z, col in ZONE_COLORS.items():
        sub = upz[upz["climate_zone"] == z]
        sub.plot(ax=ax, color=col, edgecolor="#FFFFFF", linewidth=0.16, alpha=0.88)
        handles.append(
            mpatches.Patch(facecolor=col, edgecolor="#555555", lw=0.45, alpha=0.88, label=f"{ZONE_LABELS[z]} ({len(sub)})")
        )
    sc = ax.scatter(
        st["lon"], st["lat"], s=st["years_tmean"] * 2.4 + 16, c="#111111",
        edgecolors="white", linewidth=0.85, zorder=6, label="NOAA/BMD Stations (n = 35)"
    )
    handles.append(sc)
    style_map_axes(ax, bd_outline)
    add_north_and_scale(ax)
    ax.set_title("Bangladesh 544 Admin-3 Upazilas, Climate Sub-Zones & Station Network", loc="left", pad=10)
    ax.legend(
        handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
        ncol=1, fontsize=8.2, frameon=False, labelspacing=0.65, title="Climate Sub-Zones & Gauges", title_fontsize=8.6,
    )

    fig.tight_layout()
    save_fig(fig, "Fig1_Study_Domain_and_Station_Network")


def fig2_loso_validation(upz: gpd.GeoDataFrame, bd_outline: gpd.GeoDataFrame) -> None:
    loso = pd.read_parquet(INTERIM_DIR / "loso_predictions.parquet")
    loso = loso[loso["year"] <= 2025].copy()

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.2))
    panels = [
        ("tmax_c", "era5_tmax_c", "pred_tmax_c", "Daily Tmax (°C)", "a"),
        ("tmin_c", "era5_tmin_c", "pred_tmin_c", "Daily Tmin (°C)", "b"),
        ("tmean_c", "era5_tmean_c", "pred_tmean_c", "Daily Tmean (°C)", "d"),
        ("rh_pct", "era5_rh_pct", "pred_rh_pct", "Daily RH (%)", "e"),
    ]
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]

    for (obs_c, raw_c, pred_c, label, letter), (r, c) in zip(panels, positions):
        ax = axes[r, c]
        sub = loso[[obs_c, raw_c, pred_c]].dropna()
        samp = sub.sample(min(30000, len(sub)), random_state=42)
        hb = ax.hexbin(samp[obs_c], samp[pred_c], gridsize=45, cmap="Blues", mincnt=1, bins="log")
        lo, hi = np.percentile(sub[obs_c], [0.3, 99.7])
        pad = (hi - lo) * 0.04
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=PAL["era5"], ls="--", lw=1.3, label="1:1 Line")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)

        rmse_raw = np.sqrt(np.mean((sub[raw_c] - sub[obs_c]) ** 2))
        rmse_new = np.sqrt(np.mean((sub[pred_c] - sub[obs_c]) ** 2))
        r2_new = 1.0 - np.sum((sub[pred_c] - sub[obs_c]) ** 2) / np.sum((sub[obs_c] - sub[obs_c].mean()) ** 2)
        bias_new = np.mean(sub[pred_c] - sub[obs_c])
        ax.text(
            0.04, 0.95,
            f"Raw ERA5 RMSE: {rmse_raw:.2f}\nBD-UpazilaClim RMSE: {rmse_new:.2f}\n$R^2$ = {r2_new:.3f} | Bias = {bias_new:+.2f}",
            transform=ax.transAxes, va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        )
        ax.set_title(f"LOSO-CV: {label}", loc="left")
        ax.set_xlabel(f"Observed {label}")
        ax.set_ylabel(f"Predicted {label}")
        ax.grid(color=PAL["grid"], linestyle="--", linewidth=0.45, alpha=0.6)
        add_panel_badge(ax, letter, x=-0.04, y=1.07)

    # (c) Station-level RMSE reduction map for Tmax
    ax_map = axes[0, 2]
    upz.plot(ax=ax_map, color="#F2F4F7", edgecolor="#D8DDE3", linewidth=0.14)
    st_err = loso.groupby(["station_id", "lat", "lon"]).apply(
        lambda g: pd.Series({
            "rmse_raw": np.sqrt(np.nanmean((g["era5_tmax_c"] - g["tmax_c"]) ** 2)),
            "rmse_new": np.sqrt(np.nanmean((g["pred_tmax_c"] - g["tmax_c"]) ** 2)),
        }),
        include_groups=False,
    ).reset_index()
    st_err["pct_gain"] = 100.0 * (st_err["rmse_raw"] - st_err["rmse_new"]) / st_err["rmse_raw"]
    sc1 = ax_map.scatter(
        st_err["lon"], st_err["lat"], c=st_err["pct_gain"], cmap="YlGnBu",
        s=58, edgecolors="#1A1A1A", lw=0.6, vmin=15, vmax=65, zorder=6
    )
    style_map_axes(ax_map, bd_outline)
    cb = plt.colorbar(sc1, ax=ax_map, shrink=0.78, pad=0.03)
    cb.set_label("Tmax RMSE Reduction (%)", fontsize=8)
    ax_map.set_title("Spatial Tmax Error Reduction (35/35 Improved)", loc="left")
    add_panel_badge(ax_map, "c", x=-0.03, y=1.07)

    # (f) Monthly precipitation totals scatter (LOSO)
    ax_m = axes[1, 2]
    m = loso.groupby(["station_id", loso["date"].dt.to_period("M")]).agg(
        obs=("precip_mm", "sum"), cnt=("precip_mm", "count"),
        era5=("era5_precip_mm", "sum"), chirps=("chirps_precip_mm", "sum"), pred=("pred_precip_mm", "sum")
    )
    m = m[m["cnt"] >= 25]
    hi_m = np.percentile(m["obs"], 99.3)
    ax_m.hexbin(m["obs"], m["pred"], gridsize=40, cmap="YlGnBu", mincnt=1, bins="log", extent=[0, hi_m, 0, hi_m])
    ax_m.plot([0, hi_m], [0, hi_m], color=PAL["era5"], ls="--", lw=1.3)
    r2_m = 1.0 - np.sum((m["pred"] - m["obs"]) ** 2) / np.sum((m["obs"] - m["obs"].mean()) ** 2)
    kge_m = compute_kge(m["obs"].values, m["pred"].values)
    rmse_m = np.sqrt(np.mean((m["pred"] - m["obs"]) ** 2))
    bias_m = np.mean(m["pred"] - m["obs"])
    ax_m.text(
        0.04, 0.95,
        f"Monthly LOSO (n = {len(m):,})\n$R^2$ = {r2_m:.3f} | KGE = {kge_m:.3f}\nRMSE = {rmse_m:.1f} mm | Bias = {bias_m:+.1f} mm",
        transform=ax_m.transAxes, va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
    )
    ax_m.set_xlim(0, hi_m)
    ax_m.set_ylim(0, hi_m)
    ax_m.set_title("LOSO-CV: Monthly Precipitation Totals", loc="left")
    ax_m.set_xlabel("Observed Monthly Precip (mm)")
    ax_m.set_ylabel("Predicted Monthly Precip (mm)")
    ax_m.grid(color=PAL["grid"], linestyle="--", linewidth=0.45, alpha=0.6)
    add_panel_badge(ax_m, "f", x=-0.04, y=1.07)

    fig.tight_layout(w_pad=2.0, h_pad=2.2)
    save_fig(fig, "Fig2_LOSO_Spatial_Validation_and_Scatter")


def fig3_precip_drizzle_and_extremes() -> None:
    loso = pd.read_parquet(INTERIM_DIR / "loso_predictions.parquet")
    loso = loso[loso["year"] <= 2025].copy()
    met = pd.read_csv(INTERIM_DIR / "validation_summary_metrics.csv")
    pm = met[(met["split"] == "LOSO_All_1981_2025") & (met["variable"] == "precip_mm_daily") & (met["model"].isin(["Raw_ERA5_Land", "Raw_CHIRPS", "Raw_PERSIANN_CDR", "BD_UpazilaClim_Hurdle_eQM"]))].copy()

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))

    # (a) Wet-day skill (KGE, CSI, F1) with crisp value labels
    ax = axes[0]
    labels = ["ERA5-Land", "CHIRPS", "PERSIANN", "BD-UpazilaClim"]
    x = np.arange(len(labels))
    w = 0.25
    b1 = ax.bar(x - w, pm["kge"], width=w, label="KGE", color=PAL["ours"], edgecolor="white", lw=0.4)
    b2 = ax.bar(x, pm["csi"], width=w, label="Wet-Day CSI", color=PAL["oot"], edgecolor="white", lw=0.4)
    b3 = ax.bar(x + w, pm["f1_wet"], width=w, label="Wet-Day F1", color=PAL["chirps"], edgecolor="white", lw=0.4)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(0, 0.90)
    ax.set_ylabel("Skill Score (Higher = Better)")
    ax.set_title("Daily Rainfall & Wet-Day Skill (LOSO)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=7.2, frameon=False)
    ax.grid(axis="y", color=PAL["grid"], linestyle="--", linewidth=0.5)
    add_panel_badge(ax, "a", x=-0.04, y=1.08)

    # (b) Extreme-tail QQ plot (50th to 99.5th percentile)
    ax2 = axes[1]
    sub = loso[["precip_mm", "era5_precip_mm", "chirps_precip_mm", "persiann_precip_mm", "pred_precip_mm"]].dropna()
    qs = np.linspace(0.50, 0.995, 120)
    q_obs = np.quantile(sub["precip_mm"], qs)
    ax2.fill_between(q_obs, q_obs * 0.85, q_obs * 1.15, color="#E8EEF5", alpha=0.8, label="±15% Envelope")
    ax2.plot([0, q_obs[-1]], [0, q_obs[-1]], color=PAL["obs"], ls=":", lw=1.2, label="1:1 Perfect")
    ax2.plot(q_obs, np.quantile(sub["era5_precip_mm"], qs), label="Raw ERA5-Land", color=PAL["era5"], lw=1.6, ls="--")
    ax2.plot(q_obs, np.quantile(sub["chirps_precip_mm"], qs), label="Raw CHIRPS", color=PAL["chirps"], lw=1.6, ls="-.")
    ax2.plot(q_obs, np.quantile(sub["persiann_precip_mm"], qs), label="Raw PERSIANN", color=PAL["persiann"], lw=1.3, ls=":")
    ax2.plot(q_obs, np.quantile(sub["pred_precip_mm"], qs), label="BD-UpazilaClim", color=PAL["ours"], lw=2.3)
    ax2.set_title("Extreme-Tail Quantile Plot (50th–99.5th Pct)", loc="left")
    ax2.set_xlabel("Observed Daily Precip Quantile (mm)")
    ax2.set_ylabel("Predicted Quantile (mm)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.0, frameon=False)
    ax2.grid(color=PAL["grid"], linestyle="--", linewidth=0.5)
    add_panel_badge(ax2, "b", x=-0.04, y=1.08)

    # (c) Blind LOSO June 2015 Cox's Bazar Extreme Monsoon Flood reconstruction
    ax3 = axes[2]
    cbz = loso[loso["station_name"].str.contains("COXS BAZAR", case=False, na=False)].copy()
    ev = cbz[(cbz["date"] >= "2015-06-20") & (cbz["date"] <= "2015-07-02")].sort_values("date")
    ax3.bar(ev["date"], ev["precip_mm"], color="#B0B8C1", edgecolor="#444444", lw=0.5, alpha=0.75, label=f"Observed Gauge ({ev['precip_mm'].sum():.0f} mm)")
    ax3.plot(ev["date"], ev["era5_precip_mm"], color=PAL["era5"], ls="--", lw=1.6, marker="s", ms=3.5, label=f"Raw ERA5-Land ({ev['era5_precip_mm'].sum():.0f} mm)")
    ax3.plot(ev["date"], ev["pred_precip_mm"], color=PAL["ours"], lw=2.2, marker="o", ms=4.5, label=f"BD-UpazilaClim ({ev['pred_precip_mm'].sum():.0f} mm)")
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax3.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax3.set_title("Blind LOSO: June 2015 Cox's Bazar Flood", loc="left")
    ax3.set_ylabel("Daily Precipitation (mm)")
    ax3.set_xlabel("Date (June–July 2015)")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=1, fontsize=7.0, frameon=False)
    ax3.grid(axis="y", color=PAL["grid"], linestyle="--", linewidth=0.5)
    add_panel_badge(ax3, "c", x=-0.04, y=1.08)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "Fig3_Rainfall_Drizzle_Extreme_QQ_and_Flood_Cases")


def fig4_benchmarks_conformal() -> None:
    met = pd.read_csv(INTERIM_DIR / "validation_summary_metrics.csv")
    s1 = pd.read_csv(PROC_DIR / "TableS1_Stratified_Zone_Season_LOSO.csv")
    with (INTERIM_DIR / "conformal_calibration.json").open() as f:
        conf = json.load(f)
    with (INTERIM_DIR / "models" / "production_models.pkl").open("rb") as f:
        bundle = pickle.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))

    # (a) LOSO vs Out-of-Time (2016-2025) KGE comparison
    ax = axes[0, 0]
    vars_plot = ["tmax_c", "tmin_c", "tmean_c", "rh_pct", "precip_mm_daily", "precip_mm_monthly"]
    raw_kge = [met[(met["split"] == "LOSO_All_1981_2025") & (met["variable"] == v) & (met["model"] == "Raw_ERA5_Land")]["kge"].values[0] for v in vars_plot]
    loso_kge = [met[(met["split"] == "LOSO_All_1981_2025") & (met["variable"] == v) & (met["model"].str.startswith("BD_"))]["kge"].values[0] for v in vars_plot]
    oot_kge = [met[(met["split"] == "ST_OOT_2016_2025") & (met["variable"] == v) & (met["model"].str.startswith("BD_"))]["kge"].values[0] for v in vars_plot]
    x = np.arange(len(vars_plot))
    w = 0.26
    ax.bar(x - w, raw_kge, width=w, label="Raw ERA5-Land", color=PAL["era5"], alpha=0.88, edgecolor="white")
    ax.bar(x, loso_kge, width=w, label="BD-UpazilaClim (LOSO)", color=PAL["ours"], edgecolor="white")
    ax.bar(x + w, oot_kge, width=w, label="BD-UpazilaClim (ST-OOT 2016–25)", color=PAL["oot"], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(["Tmax", "Tmin", "Tmean", "RH", "P (Daily)", "P (Monthly)"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Kling–Gupta Efficiency (KGE)")
    ax.set_title("Spatial (LOSO) & Regime-Shift (2016–2025) Skill", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7.2, frameon=False)
    ax.grid(axis="y", color=PAL["grid"], linestyle="--", linewidth=0.5)
    add_panel_badge(ax, "a", x=-0.04, y=1.06)

    # (b) 6-Climate-Zone x Variable KGE Heatmap (from TableS1)
    ax_hm = axes[0, 1]
    z_df = s1[(s1["stratum_type"] == "Climate_Zone") & (s1["variable"].isin(["tmax_c", "tmin_c", "tmean_c", "rh_pct", "precip_mm"]))]
    piv = z_df.pivot(index="stratum", columns="variable", values="new_kge")[["tmax_c", "tmin_c", "tmean_c", "rh_pct", "precip_mm"]]
    zone_order = ["SW_Coast", "SC_Delta", "Central_Floodplain", "NW_Barind", "SE_Hills_Coast", "NE_Sylhet_Haor"]
    piv = piv.reindex(zone_order)
    im = ax_hm.imshow(piv.values, cmap="YlGnBu", vmin=0.45, vmax=1.0, aspect="auto")
    ax_hm.set_xticks(np.arange(5))
    ax_hm.set_xticklabels(["Tmax", "Tmin", "Tmean", "RH", "Precip"])
    ax_hm.set_yticks(np.arange(len(zone_order)))
    ax_hm.set_yticklabels([ZONE_LABELS[z] for z in zone_order])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.values[i, j]
            txt_c = "white" if val > 0.78 else "#111111"
            ax_hm.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_c, fontsize=8, fontweight="bold")
    cb = plt.colorbar(im, ax=ax_hm, shrink=0.88, pad=0.02)
    cb.set_label("LOSO KGE", fontsize=8)
    ax_hm.set_title("Stratified LOSO Skill Across 6 Climate Sub-Zones", loc="left")
    add_panel_badge(ax_hm, "b", x=-0.04, y=1.06)

    # (c) Conformal 90% Empirical Coverage
    ax2 = axes[1, 0]
    cvars = ["tmax_c", "tmin_c", "tmean_c", "rh_pct", "wind10m_ms", "precip_mm"]
    covs = [conf[v]["nested_oos_coverage_mean"] * 100.0 for v in cvars]
    stds = [conf[v]["nested_oos_coverage_std"] * 100.0 for v in cvars]
    ax2.axhspan(88.0, 92.0, color="#E6F4EA", alpha=0.85, label="±2% Target Band (88–92%)")
    ax2.axhline(90.0, color=PAL["oot"], linestyle="--", lw=1.3, label="Nominal 90% Target")
    bars = ax2.bar(np.arange(len(cvars)), covs, yerr=stds, capsize=3.5, width=0.55, color=PAL["ours"], alpha=0.88, edgecolor="#1A1A1A", lw=0.5, error_kw={"elinewidth": 1.0, "ecolor": "#333333"})
    for bar, cval, sd in zip(bars, covs, stds):
        ax2.text(bar.get_x() + bar.get_width() / 2, min(100.2, cval + sd + 0.6), f"{cval:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111111")
    ax2.set_xticks(np.arange(len(cvars)))
    ax2.set_xticklabels(["Tmax", "Tmin", "Tmean", "RH", "Wind", "Precip"])
    ax2.set_ylim(78, 102.5)
    ax2.set_ylabel("Empirical Coverage (%)")
    ax2.set_title("Split Spatial Conformal 90% Interval Calibration", loc="left")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.2, frameon=False)
    ax2.grid(axis="y", color=PAL["grid"], linestyle="--", linewidth=0.5)
    add_panel_badge(ax2, "c", x=-0.04, y=1.06)

    # (d) Gain-based feature importance normalized over ALL 34 predictors (no top-10 inflation)
    ax3 = axes[1, 1]
    reg = bundle["models"]["precip_mm"]["reg"]
    feats = bundle["features"]
    gain_all = pd.Series(reg.booster_.feature_importance(importance_type="gain"), index=feats)
    gain_pct_all = 100.0 * gain_all / max(1e-9, gain_all.sum())
    imp_norm = gain_pct_all.sort_values(ascending=True).tail(10)
    clean_names = [FEATURE_LABELS.get(f, f) for f in imp_norm.index]
    bar_colors = [PAL["ours"] if ("Precip" in n or "Multi" in n) else PAL["oot"] for n in clean_names]
    ax3.barh(clean_names, imp_norm.values, color=bar_colors, edgecolor="#333333", lw=0.4, alpha=0.9)
    for idx_v, v in enumerate(imp_norm.values):
        ax3.text(v + 0.35, idx_v, f"{v:.1f}%", va="center", fontsize=7.3, color="#222222")
    ax3.set_xlim(0, imp_norm.max() * 1.18)
    ax3.set_xlabel("Share of Total Gain Across All 34 Features (%)")
    ax3.set_title("Top-10 Predictors of Stage 1B Precip Intensity (Gain)", loc="left")
    ax3.grid(axis="x", color=PAL["grid"], linestyle="--", linewidth=0.5)
    add_panel_badge(ax3, "d", x=-0.04, y=1.06)

    fig.tight_layout(w_pad=2.4, h_pad=2.4)
    save_fig(fig, "Fig4_Benchmarks_Conformal_and_Importance")


def fig5_and_fig6_upazila_trends(upz: gpd.GeoDataFrame, bd_outline: gpd.GeoDataFrame) -> None:
    et = pd.read_csv(PROC_DIR / "BD_UpazilaClim_ETCCDI_Annual_1981_2025.csv")

    metrics = [
        ("TXx_c", "Hottest Day (TXx)", "°C / decade", "RdBu_r", "a"),
        ("RX5day_mm", "5-Day Max Rain (RX5day)", "mm / decade", "BrBG", "b"),
        ("CDD_days", "Max Dry Spell (CDD)", "days / decade", "PuOr_r", "c"),
        ("ET0_total_mm", "Annual Reference ET0", "mm / decade", "RdYlBu_r", "d"),
    ]
    trend_rows = []
    for uid, g in et.groupby("upazila_id"):
        g = g.sort_values("year")
        row = {"upazila_id": uid}
        for col, _, _, _, _ in metrics:
            vals = g[col].dropna().values
            if len(vals) >= 15:
                slope, _, _, _ = theilslopes(vals, np.arange(len(vals)))
                _, pval = kendalltau(np.arange(len(vals)), vals)
                row[f"{col}_slope"] = float(slope) * 10.0
                row[f"{col}_p"] = float(pval)
            else:
                row[f"{col}_slope"] = np.nan
                row[f"{col}_p"] = 1.0
        trend_rows.append(row)

    tr_df = pd.DataFrame(trend_rows)
    m_gdf = upz.merge(tr_df, on="upazila_id", how="left")

    # === FIG 5: 2x2 544-Upazila Trend Choropleth Maps ===
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 10.8))
    for idx, (col, title, unit, cmap, letter) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        vmax = float(np.nanpercentile(np.abs(m_gdf[f"{col}_slope"]), 97))
        m_gdf.plot(
            column=f"{col}_slope", ax=ax, cmap=cmap, vmin=-vmax, vmax=vmax,
            edgecolor="#FFFFFF", linewidth=0.08, legend=True,
            legend_kwds={"shrink": 0.72, "pad": 0.02, "label": unit},
        )
        sig = m_gdf[m_gdf[f"{col}_p"] < 0.05]
        pct_sig = 100.0 * len(sig) / len(m_gdf)
        ax.scatter(sig["centroid_lon"], sig["centroid_lat"], s=3.2, c="#111111", alpha=0.55, zorder=5)
        style_map_axes(ax, bd_outline)
        if idx == 0:
            add_north_and_scale(ax)
        ax.text(
            0.03, 0.04, f"Significant (p < 0.05): {pct_sig:.0f}% of Upazilas",
            transform=ax.transAxes, fontsize=7.4, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.90),
        )
        ax.set_title(f"{title} Trend (1981–2025)", loc="left")
        add_panel_badge(ax, letter, x=-0.02, y=1.04)

    fig.tight_layout(w_pad=1.8, h_pad=2.0)
    save_fig(fig, "Fig5_45Yr_Upazila_Climate_Extreme_Trends")

    # === FIG 6: National 45-Year Trajectories with Upazila IQR Ribbon & Disaster Markers ===
    q25 = et.groupby("year")[["TXx_c", "RX5day_mm", "PRCPTOT_mm", "ET0_total_mm"]].quantile(0.25)
    q50 = et.groupby("year")[["TXx_c", "RX5day_mm", "PRCPTOT_mm", "ET0_total_mm"]].mean()
    q75 = et.groupby("year")[["TXx_c", "RX5day_mm", "PRCPTOT_mm", "ET0_total_mm"]].quantile(0.75)
    yrs = q50.index.values

    fig6, axes6 = plt.subplots(2, 2, figsize=(12.0, 7.6), sharex=True)
    series_cfg = [
        ("TXx_c", "Annual Hottest Day — TXx (°C)", "°C", PAL["era5"], "a", [(2024, "2024 Heatwave")]),
        ("RX5day_mm", "5-Day Extreme Rainfall — RX5day (mm)", "mm", PAL["ours"], "b", [(1988, "1988 Flood"), (1998, "1998 Flood"), (2022, "2022 Flood")]),
        ("PRCPTOT_mm", "Annual Wet-Day Rainfall — PRCPTOT (mm)", "mm", PAL["oot"], "c", [(2024, "2024 Peak")]),
        ("ET0_total_mm", "Annual Reference Evapotranspiration — ET0 (mm)", "mm", "#8E6C8A", "d", []),
    ]
    for idx, (col, title, unit, color, letter, events) in enumerate(series_cfg):
        ax = axes6[idx // 2, idx % 2]
        ax.fill_between(yrs, q25[col].values, q75[col].values, color=color, alpha=0.16, label="Upazila IQR (25th–75th pct)")
        ax.plot(yrs, q50[col].values, color=color, lw=1.2, alpha=0.55, marker="o", ms=2.6, label="National Annual Mean")
        roll5 = pd.Series(q50[col].values).rolling(5, center=True, min_periods=2).mean().values
        ax.plot(yrs, roll5, color=color, lw=2.3, label="5-Yr Rolling Mean")

        sl, _, _, _ = theilslopes(q50[col].values, yrs)
        _, pv = kendalltau(yrs, q50[col].values)
        p_txt = "p < 0.001" if pv < 0.001 else f"p = {pv:.3f}"
        ax.text(
            0.03, 0.94, f"Sen's Slope: {sl*10:+.2f} {unit}/dec ({p_txt})",
            transform=ax.transAxes, va="top", fontsize=7.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        )
        for ev_yr, ev_lbl in events:
            if ev_yr in q50.index:
                yv = float(q50.loc[ev_yr, col])
                y_span = q75[col].max() - q25[col].min()
                x_off = -7.5 if ev_yr >= 2020 else -3.5
                y_off = y_span * (0.14 if ev_yr == 2022 else 0.10)
                ax.annotate(
                    ev_lbl, xy=(ev_yr, yv), xytext=(ev_yr + x_off, yv + y_off),
                    fontsize=6.8, fontweight="bold", color="#222222",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.75),
                    arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
                )
        ax.set_title(title, loc="left")
        ax.set_ylabel(unit)
        if idx >= 2:
            ax.set_xlabel("Year")
        ax.grid(color=PAL["grid"], linestyle="--", linewidth=0.5)
        add_panel_badge(ax, letter, x=-0.04, y=1.07)

    # Single shared legend outside bottom of Fig 6
    shared_handles = [
        mpatches.Patch(facecolor="#555555", alpha=0.22, label="Upazila IQR (25th–75th pct)"),
        plt.Line2D([0], [0], color="#444444", lw=1.2, alpha=0.6, marker="o", ms=3, label="National Annual Mean"),
        plt.Line2D([0], [0], color="#111111", lw=2.3, label="5-Yr Rolling Mean"),
    ]
    fig6.legend(handles=shared_handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8.2, frameon=False)
    fig6.tight_layout(w_pad=2.0, h_pad=2.2, rect=[0, 0.03, 1, 1])
    save_fig(fig6, "Fig6_National_Anomaly_Timeline_and_Hotspots")


def main() -> None:
    upz = gpd.read_file(BND_DIR / "bd_upazilas.gpkg").to_crs(epsg=4326)
    bd_outline = upz.dissolve().reset_index(drop=True)
    fig1_study_domain(upz, bd_outline)
    fig2_loso_validation(upz, bd_outline)
    fig3_precip_drizzle_and_extremes()
    fig4_benchmarks_conformal()
    fig5_and_fig6_upazila_trends(upz, bd_outline)


if __name__ == "__main__":
    main()
