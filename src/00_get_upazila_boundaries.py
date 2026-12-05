"""
00_get_upazila_boundaries.py
----------------------------
Downloads open Bangladesh Admin-3 (Upazila) boundaries from geoBoundaries
(CC-BY-4.0, direct API), cleans topology, assigns 6 climate sub-zones,
computes centroids and area (km^2), and saves:
  - data/raw/boundaries/bd_upazilas.gpkg
  - data/raw/boundaries/bd_upazilas_meta.csv
"""

from __future__ import annotations

from pathlib import Path
import geopandas as gpd
import requests

ROOT = Path(__file__).resolve().parent.parent
BND_DIR = ROOT / "data" / "raw" / "boundaries"
BND_DIR.mkdir(parents=True, exist_ok=True)

GEOBOUNDARIES_API = "https://www.geoboundaries.org/api/current/gbOpen/BGD/ADM3/"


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


def main() -> None:
    print(f"Querying geoBoundaries API: {GEOBOUNDARIES_API} ...", flush=True)
    meta = requests.get(GEOBOUNDARIES_API, timeout=60).json()
    dl_url = meta["gjDownloadURL"]
    print(f"Downloading BGD ADM3 GeoJSON from: {dl_url} ...", flush=True)

    gj_path = BND_DIR / "geoBoundaries-BGD-ADM3.geojson"
    r = requests.get(dl_url, timeout=120)
    r.raise_for_status()
    gj_path.write_bytes(r.content)

    gdf = gpd.read_file(gj_path).to_crs(epsg=4326)
    gdf["geometry"] = gdf["geometry"].buffer(0)

    # Compute accurate area in km^2 using UTM Zone 46N (EPSG:32646)
    gdf_utm = gdf.to_crs(epsg=32646)
    gdf["area_km2"] = (gdf_utm.geometry.area / 1e6).round(3)
    centroids = gdf_utm.geometry.centroid.to_crs(epsg=4326)
    gdf["centroid_lon"] = centroids.x.round(5)
    gdf["centroid_lat"] = centroids.y.round(5)
    gdf["climate_zone"] = [
        assign_climate_zone(lat, lon)
        for lat, lon in zip(gdf["centroid_lat"], gdf["centroid_lon"])
    ]

    # Standardize ID & Name columns
    name_col = "shapeName" if "shapeName" in gdf.columns else gdf.columns[0]
    id_col = "shapeID" if "shapeID" in gdf.columns else name_col
    gdf["upazila_id"] = [f"BD_UPZ_{i+1:03d}" for i in range(len(gdf))]
    gdf["upazila_name"] = gdf[name_col].astype(str).str.strip()
    gdf["source_id"] = gdf[id_col].astype(str).str.strip()

    keep_cols = [
        "upazila_id",
        "upazila_name",
        "source_id",
        "climate_zone",
        "centroid_lat",
        "centroid_lon",
        "area_km2",
        "geometry",
    ]
    gdf = gdf[keep_cols].copy()

    gpkg_path = BND_DIR / "bd_upazilas.gpkg"
    csv_path = BND_DIR / "bd_upazilas_meta.csv"
    gdf.to_file(gpkg_path, driver="GPKG")
    gdf.drop(columns=["geometry"]).to_csv(csv_path, index=False)

    print(f"Saved {len(gdf)} Upazila polygons to {gpkg_path}", flush=True)
    print("Upazilas per climate zone:", flush=True)
    print(gdf["climate_zone"].value_counts().to_string(), flush=True)


if __name__ == "__main__":
    main()
