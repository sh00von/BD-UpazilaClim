# BD-UpazilaClim (1981–2025)

**BD-UpazilaClim: A 45-year daily climate and extreme weather dataset for Bangladesh (1981–2025)**

## Overview
`BD-UpazilaClim` harmonizes multi-source satellite and reanalysis products (`ERA5-Land`, `CHIRPS`, `PERSIANN-CDR`) with 35 QC-validated Bangladesh synoptic weather stations (NOAA GSOD/ISD, 173,112 station-days) using a **Hybrid Two-Stage Hurdle + out-of-fold Empirical Quantile Mapping (eQM) + Nested Spatial Conformal Uncertainty** pipeline.

### Key Features
* **Spatial Coverage:** All **544 Bangladesh Admin-3 Upazilas/Thanas** across 6 climate sub-zones (`Central_Floodplain`, `NW_Barind`, `NE_Sylhet_Haor`, `SE_Hills_Coast`, `SC_Delta`, `SW_Coast`).
* **Temporal Coverage:** Exact 45 complete calendar years (**1981-01-01 through 2025-12-31**, **8,941,184** daily Upazila rows; 0.00% NaNs; 0 physical violations).
* **9 Daily Hydro-Climatic Variables:** `tmax_c`, `tmin_c`, `tmean_c`, `precip_mm`, `rh_pct`, `wind10m_ms`, `srad_mjm2`, `vpd_kpa`, and **FAO-56 Penman–Monteith `et0_mm`**, plus calibrated **90% Conformal Prediction intervals** (`_q05`, `_q95`).
* **27 WMO/ETCCDI Annual Climate Extreme Indices:** `PRCPTOT`, `RX1day`, `RX5day`, `SDII`, `R10mm`, `R20mm`, `R50mm`, `R95pTOT`, `R99pTOT`, `CDD`, `CWD`, `TXx`, `TNx`, `TXn`, `TNn`, `DTR`, `TX90p`, `TN90p`, `TX10p`, `TN10p`, `SU25`, `SU35`, `TR20`, `WSDI`, `CSDI`, `ET0_total`, and `VPD_mean`.

## Reproducibility Pipeline
```bash
# Phase 1: Boundaries & NOAA station download + WMO QC
python src/00_get_upazila_boundaries.py
python src/01_download_noaa_stations.py
python src/02_qc_stations.py

# Phase 2: Google Earth Engine extraction (requires GEE Cloud Project ID)
python gee/02_extract_station_covariates.py --project <YOUR_GEE_PROJECT>
python gee/03_extract_544_upazilas_yearly.py --project <YOUR_GEE_PROJECT>

# Phase 3: Master table, 35-station LOSO-CV, OOT (2016-2025) & conformal calibration
python src/03_build_master_feature_table.py
python src/04_train_validate_models.py

# Phase 4 & 5: Final 544-Upazila dataset, WMO/ETCCDI extremes, audits & 6 figures
python src/05_generate_upazila_dataset.py
python src/07_supplementary_audits.py
python src/06_generate_figures.py
```

## Quickstart
See `USAGE.py` for a short Python example to load the five decade-partitioned daily files (`BD_UpazilaClim_Daily_1981_1989.parquet`, `BD_UpazilaClim_Daily_1990_1999.parquet`, `BD_UpazilaClim_Daily_2000_2009.parquet`, `BD_UpazilaClim_Daily_2010_2019.parquet`, `BD_UpazilaClim_Daily_2020_2025.parquet`, combined with `pyarrow.dataset`) and `BD_UpazilaClim_ETCCDI_Annual_1981_2025.csv`.
