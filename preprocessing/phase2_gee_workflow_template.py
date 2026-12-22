"""Phase 2 Google Earth Engine (GEE) workflow template — DRY-RUN ONLY.

Does NOT execute any downloads or exports automatically.
Before running:
  1. Install client: .venv/bin/pip install earthengine-api
  2. Authenticate:   .venv/bin/earthengine authenticate
  3. Set GEE_PROJECT_ID below to your registered Google Cloud Project ID.
  4. Review estimated export sizes in results/phase2_data_source_report.md.
  5. Flip EXECUTE_EXPORTS = True only after approving storage and AOI/date windows.

Target AOI: Similipal Biosphere Reserve, Mayurbhanj, Odisha, India
Projected CRS for local metric analysis: EPSG:32645 (UTM Zone 45N)
"""

# Safety guard — keep False until authenticated & approved
EXECUTE_EXPORTS = False
GEE_PROJECT_ID = "sonic-platform-458519-a6"

# Approximate Similipal Biosphere Reserve bounding box [lon_min, lat_min, lon_max, lat_max]
SIMILIPAL_BBOX = [85.95, 21.45, 86.75, 22.25]
TARGET_CRS = "EPSG:32645"

# Documented candidate Odisha / Similipal wildfire windows (verify exact dates against FSI/GWIS!)
EVENT_WINDOWS = {
    "similipal_2021": {
        "pre": ("2021-01-01", "2021-02-05"),
        "fire": ("2021-02-06", "2021-04-30"),
        "post": ("2021-05-01", "2021-05-31"),
    },
    "similipal_2023": {
        "pre": ("2023-01-01", "2023-02-15"),
        "fire": ("2023-02-16", "2023-04-15"),
        "post": ("2023-04-16", "2023-05-15"),
    },
    "similipal_2024": {
        "pre": ("2024-03-01", "2024-04-15"),
        "fire": ("2024-04-16", "2024-05-05"),
        "post": ("2024-05-06", "2024-05-31"),
    },
}


def build_collections():
    """Returns configured GEE collections (call ONLY after ee.Initialize(project=GEE_PROJECT_ID))."""
    import ee

    aoi = ee.Geometry.Rectangle(SIMILIPAL_BBOX)

    # --- 1. Sentinel-2 L2A Harmonized (10m/20m native; scale factor 0.0001) ---
    def prep_s2(img):
        scl = img.select("SCL")
        # Keep clear vegetation/bare/water/dark-area; mask no-data(0), saturated(1), shadow(3), clouds(8,9,10)
        clear = scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
        scaled = img.select(["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]).multiply(0.0001)
        nbr = scaled.normalizedDifference(["B8A", "B12"]).rename("NBR")
        return scaled.addBands(nbr).addBands(scl).updateMask(clear).copyProperties(img, ["system:time_start"])

    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
        .map(prep_s2)
    )

    # --- 2. Landsat 8/9 Collection 2 Level-2 (30m native; scale 0.0000275, offset -0.2) ---
    def prep_landsat(img):
        qa = img.select("QA_PIXEL")
        # Mask fill(0), dilated cloud(1), cirrus(2), cloud(3), cloud shadow(4)
        mask = (
            qa.bitwiseAnd(1 << 0).eq(0)
            .And(qa.bitwiseAnd(1 << 1).eq(0))
            .And(qa.bitwiseAnd(1 << 2).eq(0))
            .And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0))
        )
        optical = img.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]).multiply(0.0000275).add(-0.2)
        nbr = optical.normalizedDifference(["SR_B5", "SR_B7"]).rename("NBR")
        return optical.addBands(nbr).updateMask(mask).copyProperties(img, ["system:time_start"])

    l89_col = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
        .filterBounds(aoi)
        .filter(ee.Filter.lt("CLOUD_COVER", 40))
        .map(prep_landsat)
    )

    # --- 3. MODIS MOD09GA Surface Reflectance (500m native; scale 0.0001) ---
    def prep_modis(img):
        state = img.select("state_1km")
        # Mask clouds (bits 0-1 == 0) and cloud shadow (bit 2 == 0)
        clear = state.bitwiseAnd(3).eq(0).And(state.bitwiseAnd(1 << 2).eq(0))
        refl = img.select([
            "sur_refl_b01", "sur_refl_b02", "sur_refl_b03", "sur_refl_b04",
            "sur_refl_b05", "sur_refl_b06", "sur_refl_b07",
        ]).multiply(0.0001)
        nbr = refl.normalizedDifference(["sur_refl_b02", "sur_refl_b07"]).rename("NBR")
        return refl.addBands(nbr).updateMask(clear).copyProperties(img, ["system:time_start"])

    modis_col = ee.ImageCollection("MODIS/061/MOD09GA").filterBounds(aoi).map(prep_modis)

    # --- 4. Coarse Reference Only (NOT high-res ground truth!) ---
    mcd64a1 = ee.ImageCollection("MODIS/061/MCD64A1").filterBounds(aoi)  # 500m monthly BurnDate
    globfire = ee.FeatureCollection("JRC/GWIS/GlobFire/v2/FinalPerimeters").filterBounds(aoi)

    # --- 5. Terrain & HydroSHEDS Watersheds ---
    # Note: compute slope/aspect in metric projection (TARGET_CRS), never in degrees!
    cop_dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(aoi).select("DEM").mosaic().setDefaultProjection(crs="EPSG:4326", scale=30)
    srtm_dem = ee.Image("USGS/SRTMGL1_003").clip(aoi)
    hydro_l12 = ee.FeatureCollection("WWF/HydroSHEDS/v1/Basins/hybas_12").filterBounds(aoi)

    return {
        "aoi": aoi,
        "s2": s2_col,
        "l89": l89_col,
        "modis": modis_col,
        "mcd64a1": mcd64a1,
        "globfire": globfire,
        "cop_dem": cop_dem,
        "srtm_dem": srtm_dem,
        "hydro_l12": hydro_l12,
    }


def main():
    if not EXECUTE_EXPORTS:
        print("DRY RUN ONLY: Authenticate GEE and review phase2_data_source_report.md before enabling exports.")
        print(f"Configured AOI: {SIMILIPAL_BBOX} | Target CRS: {TARGET_CRS} | Events: {list(EVENT_WINDOWS)}")
        return

    import ee
    ee.Initialize(project=GEE_PROJECT_ID)
    cols = build_collections()
    for name, cfg in EVENT_WINDOWS.items():
        s2_pre = cols["s2"].filterDate(*cfg["pre"]).size().getInfo()
        s2_post = cols["s2"].filterDate(*cfg["post"]).size().getInfo()
        l89_pre = cols["l89"].filterDate(*cfg["pre"]).size().getInfo()
        l89_post = cols["l89"].filterDate(*cfg["post"]).size().getInfo()
        mod_pre = cols["modis"].filterDate(*cfg["pre"]).size().getInfo()
        mod_post = cols["modis"].filterDate(*cfg["post"]).size().getInfo()
        print(f"{name}: S2({s2_pre}/{s2_post}) | L89({l89_pre}/{l89_post}) | MODIS({mod_pre}/{mod_post})")


if __name__ == "__main__":
    main()
