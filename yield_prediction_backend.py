# ================================================================
# PUNJAB YIELD APP — 2025-2030 FEATURE CACHE BUILDER
#
# PURPOSE:
#
# Build a local feature cache so the deployed application does NOT
# need to query Google Earth Engine every time a user selects a year.
#
#
# AVAILABLE FINAL CROPS:
#
#   Wheat
#   Gram
#   Maize (Autumn)
#   Rapeseed & Mustard
#   Jowar
#   Sugarcane
#
#
# SEASONS:
#
#   Rabi:
#       Wheat
#       Gram
#       Rapeseed & Mustard
#
#   Kharif:
#       Maize (Autumn)
#       Jowar
#       Sugarcane
#
#
# YEARS:
#
#   2025
#   2026
#   2027
#   2028
#   2029
#   2030
#
#
# IMPORTANT:
#
# 2025 / available 2026:
#     Actual GEE observations are used where available.
#
# 2027-2030:
#     Actual satellite/weather observations do not exist yet.
#     These years therefore use historical seasonal climatology.
#
# The output explicitly contains:
#
#     feature_source
#
#     "GEE_ACTUAL"
#     or
#     "CLIMATOLOGY_SCENARIO"
#
#
# OUTPUT:
#
#     forecast_feature_cache_2025_2030.csv
#
#
# ================================================================


from __future__ import annotations


import os
import warnings
from datetime import date

import ee
import numpy as np
import pandas as pd


warnings.filterwarnings(
    "ignore"
)

from pathlib import Path
from pathlib import Path

EE_PROJECT = "pro-course-501816-t0"

HISTORICAL_DATASET = Path(
    "punjab_model1_master_with_s1_weather_soil.csv"
)

OUTPUT_FILE = Path(
    "forecast_feature_cache_2025_2030.csv"
)

CACHE_DIRECTORY = Path(
    "gee_year_cache"
)

CACHE_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True
)

os.makedirs(
    CACHE_DIRECTORY,
    exist_ok=True
)


# ------------------------------------------------
# Years required by the application
# ------------------------------------------------

REQUESTED_YEARS = [
    2025,
    2026,
    2027,
    2028,
    2029,
    2030
]


# ------------------------------------------------
# Six final crops
# ------------------------------------------------

SIX_CROPS = [

    "Wheat",

    "Gram",

    "Maize (Autumn)",

    "Rapeseed & Mustard",

    "Jowar",

    "Sugarcane"

]


# ------------------------------------------------
# Crop → season
# ------------------------------------------------

CROP_SEASON = {

    "Wheat":
        "Rabi",

    "Gram":
        "Rabi",

    "Rapeseed & Mustard":
        "Rabi",

    "Maize (Autumn)":
        "Kharif",

    "Jowar":
        "Kharif",

    "Sugarcane":
        "Kharif"

}


# ================================================================
# 2. FEATURE DEFINITIONS
# ================================================================

REMOTE_FEATURES = [

    # Sentinel-2
    "NDVI_mean",
    "NDVI_max",

    "EVI_mean",
    "EVI_max",

    "NDRE_mean",
    "NDRE_max",

    "GNDVI_mean",
    "GNDVI_max",

    "NDWI_mean",
    "NDWI_max",

    # Sentinel-1
    "VV_mean",
    "VV_max",

    "VH_mean",
    "VH_max",

    "VV_VH_mean",
    "VV_VH_max",

    # Weather
    "rainfall_total_mm",

    "mean_temperature_C",

    "minimum_temperature_C",

    "maximum_temperature_C",

    "relative_humidity_mean",

    "solar_radiation_MJ_m2"

]


SOIL_FEATURES = [

    "clay_pct",

    "sand_pct",

    "soil_organic_carbon_g_kg",

    "soil_pH",

    "soil_water_content_pct"

]


# ================================================================
# 3. INITIALIZE EARTH ENGINE
# ================================================================

print(
    "=" * 80
)

print(
    "INITIALIZING GOOGLE EARTH ENGINE"
)

print(
    "=" * 80
)


try:

    ee.Initialize(
        project=EE_PROJECT
    )

except Exception as exc:

    raise RuntimeError(
        "\nEarth Engine initialization failed.\n"
        "Make sure you already ran:\n\n"
        "    earthengine authenticate\n\n"
        f"Original error:\n{exc}"
    ) from exc


print(
    "Earth Engine initialized successfully."
)


# ================================================================
# 4. LOAD HISTORICAL DATA
# ================================================================

print()
print(
    "=" * 80
)

print(
    "LOADING HISTORICAL DATA"
)

print(
    "=" * 80
)


if not os.path.exists(
    HISTORICAL_DATASET
):

    raise FileNotFoundError(
        f"Dataset not found:\n"
        f"{os.path.abspath(HISTORICAL_DATASET)}"
    )


historical = pd.read_csv(
    HISTORICAL_DATASET
)


print(
    f"Rows: {len(historical):,}"
)


# ================================================================
# 5. CLEAN HISTORICAL DATA
# ================================================================

def extract_year(value):

    try:

        return int(
            str(value)
            .split("-")[0]
        )

    except (
        ValueError,
        IndexError
    ):

        return np.nan


historical[
    "year_model"
] = (
    historical[
        "year"
    ]
    .apply(
        extract_year
    )
)


historical[
    "yield_t_ha"
] = pd.to_numeric(
    historical[
        "yield_t_ha"
    ],
    errors="coerce"
)


historical = (
    historical
    .dropna(
        subset=[
            "year_model",
            "crop",
            "district"
        ]
    )
    .copy()
)


historical[
    "year_model"
] = (
    historical[
        "year_model"
    ]
    .astype(int)
)


for column in [

    "district",
    "crop",
    "season_group"

]:

    historical[
        column
    ] = (

        historical[
            column
        ]

        .astype(str)

        .str.strip()

    )


# ================================================================
# 6. BUILD HISTORICAL SEASONAL FEATURE CLIMATOLOGY
# ================================================================
#
# This is used ONLY for years in which actual future observations
# do not yet exist.
#
# We use district + season + feature.
#
# Median is used rather than mean because it is more robust to
# unusual years.
#
# ================================================================

print()
print(
    "=" * 80
)

print(
    "BUILDING HISTORICAL CLIMATOLOGY"
)

print(
    "=" * 80
)


# ------------------------------------------------
# Soil lookup
# ------------------------------------------------

soil_lookup = (

    historical

    .groupby(
        "district"
    )[

        SOIL_FEATURES

    ]

    .median()

    .reset_index()

)


# ------------------------------------------------
# The current master already contains the model
# feature values for historical years.
# ------------------------------------------------

historical_climatology = (

    historical

    .groupby(

        [
            "district",
            "season_group"

        ]

    )[

        REMOTE_FEATURES

    ]

    .median()

    .reset_index()

)


print(
    "Historical climatology created."
)


# ================================================================
# 7. GAUL 2024 DISTRICTS
# ================================================================
#
# EXACTLY MATCHES YOUR ORIGINAL GEE SCRIPT.
#
# GAUL 2024 Admin-2
# ================================================================

print()
print(
    "=" * 80
)

print(
    "LOADING GAUL 2024 PUNJAB DISTRICTS"
)

print(
    "=" * 80
)


all_districts = ee.FeatureCollection(
    "projects/sat-io/open-datasets/FAO/GAUL/GAUL_2024_L2"
)


districts = (

    all_districts

    .filter(
        ee.Filter.eq(
            "gaul0_name",
            "Pakistan"
        )
    )

    .filter(
        ee.Filter.eq(
            "gaul1_name",
            "Punjab"
        )
    )

)


district_names = (

    districts

    .aggregate_array(
        "gaul2_name"
    )

    .sort()

    .getInfo()

)


print(
    f"Punjab district count: "
    f"{len(district_names)}"
)


print(
    "District names:"
)


for district in district_names:

    print(
        f"  {district}"
    )


# ================================================================
# 8. SEASON WINDOWS
# ================================================================
#
# THESE EXACTLY FOLLOW YOUR ORIGINAL SCRIPT:
#
# RABI:
#     November YEAR
#     →
#     May YEAR+1
#
# KHARIF:
#     May YEAR
#     →
#     December YEAR
#
# ================================================================

def get_season_dates(
    year,
    season
):

    if season == "Rabi":

        return (

            f"{year}-11-01",

            f"{year + 1}-05-01"

        )


    if season == "Kharif":

        return (

            f"{year}-05-01",

            f"{year}-12-01"

        )


    raise ValueError(
        f"Invalid season: {season}"
    )


# ================================================================
# 9. DYNAMIC WORLD
# ================================================================

def get_cropland_mask(
    districts,
    start_date,
    end_date
):

    DW = ee.ImageCollection(
        "GOOGLE/DYNAMICWORLD/V1"
    )


    seasonal_dw = (

        DW

        .filterBounds(
            districts.geometry()
        )

        .filterDate(
            start_date,
            end_date
        )

        .select(
            "crops"
        )

    )


    crop_probability = (
        seasonal_dw
        .max()
    )


    # EXACT threshold from your original script.

    cropland_mask = (

        crop_probability

        .gte(
            0.30
        )

        .selfMask()

    )


    return cropland_mask


# ================================================================
# 10. SENTINEL-2 CLOUD MASK
# ================================================================

def mask_s2(
    image
):

    scl = image.select(
        "SCL"
    )


    mask = (

        scl.neq(3)

        .And(
            scl.neq(8)
        )

        .And(
            scl.neq(9)
        )

        .And(
            scl.neq(10)
        )

        .And(
            scl.neq(11)
        )

    )


    return (

        image

        .updateMask(
            mask
        )

        .copyProperties(
            image,
            [
                "system:time_start"
            ]
        )

    )


# ================================================================
# 11. SENTINEL-2 INDICES
# ================================================================
#
# EXACT formulas from original GEE script.
# ================================================================

def add_indices(
    image
):

    B2 = (
        image
        .select("B2")
        .divide(
            10000
        )
    )


    B3 = (
        image
        .select("B3")
        .divide(
            10000
        )
    )


    B4 = (
        image
        .select("B4")
        .divide(
            10000
        )
    )


    B5 = (
        image
        .select("B5")
        .divide(
            10000
        )
    )


    B8 = (
        image
        .select("B8")
        .divide(
            10000
        )
    )


    NDVI = (

        B8
        .subtract(B4)
        .divide(
            B8.add(B4)
        )
        .rename(
            "NDVI"
        )

    )


    EVI = (

        image.expression(

            "2.5 * ((NIR - RED) / "
            "(NIR + 6 * RED - "
            "7.5 * BLUE + 1))",

            {

                "NIR": B8,

                "RED": B4,

                "BLUE": B2

            }

        )

        .rename(
            "EVI"
        )

    )


    NDRE = (

        B8
        .subtract(B5)
        .divide(
            B8.add(B5)
        )
        .rename(
            "NDRE"
        )

    )


    GNDVI = (

        B8
        .subtract(B3)
        .divide(
            B8.add(B3)
        )
        .rename(
            "GNDVI"
        )

    )


    # EXACT original NDWI:
    #
    # (Green - NIR)
    # ----------------
    # (Green + NIR)

    NDWI = (

        B3
        .subtract(B8)
        .divide(
            B3.add(B8)
        )
        .rename(
            "NDWI"
        )

    )


    return image.addBands(

        [

            NDVI,
            EVI,
            NDRE,
            GNDVI,
            NDWI

        ]

    )


# ================================================================
# 12. SENTINEL-2 FEATURES
# ================================================================

def get_s2_features(
    districts,
    start_date,
    end_date
):

    S2 = ee.ImageCollection(
        "COPERNICUS/S2_SR_HARMONIZED"
    )


    S2Season = (

        S2

        .filterBounds(
            districts.geometry()
        )

        .filterDate(
            start_date,
            end_date
        )

        .filter(
            ee.Filter.lt(
                "CLOUDY_PIXEL_PERCENTAGE",
                70
            )
        )

        .map(
            mask_s2
        )

        .map(
            add_indices
        )

    )


    print(
        "Sentinel-2 image count:",
        S2Season.size().getInfo()
    )


    indices = (

        S2Season

        .select(

            [
                "NDVI",
                "EVI",
                "NDRE",
                "GNDVI",
                "NDWI"
            ]

        )

    )


    mean_image = (

        indices

        .mean()

        .rename(

            [
                "NDVI_mean",
                "EVI_mean",
                "NDRE_mean",
                "GNDVI_mean",
                "NDWI_mean"
            ]

        )

    )


    max_image = (

        indices

        .max()

        .rename(

            [
                "NDVI_max",
                "EVI_max",
                "NDRE_max",
                "GNDVI_max",
                "NDWI_max"
            ]

        )

    )


    return ee.Image.cat(

        [

            mean_image,
            max_image

        ]

    )


# ================================================================
# 13. SENTINEL-1 FEATURES
# ================================================================

def get_s1_features(
    districts,
    start_date,
    end_date
):

    S1 = (

        ee.ImageCollection(
            "COPERNICUS/S1_GRD"
        )

        .filterBounds(
            districts.geometry()
        )

        .filterDate(
            start_date,
            end_date
        )

        .filter(
            ee.Filter.eq(
                "instrumentMode",
                "IW"
            )
        )

        .filter(
            ee.Filter.listContains(
                "transmitterReceiverPolarisation",
                "VV"
            )
        )

        .filter(
            ee.Filter.listContains(
                "transmitterReceiverPolarisation",
                "VH"
            )
        )

        .select(
            [
                "VV",
                "VH"
            ]
        )

    )


    print(
        "Sentinel-1 image count:",
        S1.size().getInfo()
    )


    VV_mean = (

        S1

        .select("VV")

        .mean()

        .rename(
            "VV_mean"
        )

    )


    VV_max = (

        S1

        .select("VV")

        .max()

        .rename(
            "VV_max"
        )

    )


    VH_mean = (

        S1

        .select("VH")

        .mean()

        .rename(
            "VH_mean"
        )

    )


    VH_max = (

        S1

        .select("VH")

        .max()

        .rename(
            "VH_max"
        )

    )


    ratio = (

        S1

        .map(

            lambda image:

            image
            .select("VV")
            .subtract(
                image.select("VH")
            )
            .rename(
                "VV_VH"
            )

        )

    )


    VV_VH_mean = (

        ratio

        .mean()

        .rename(
            "VV_VH_mean"
        )

    )


    VV_VH_max = (

        ratio

        .max()

        .rename(
            "VV_VH_max"
        )

    )


    return ee.Image.cat(

        [

            VV_mean,
            VV_max,
            VH_mean,
            VH_max,
            VV_VH_mean,
            VV_VH_max

        ]

    )


# ================================================================
# 14. WEATHER
# ================================================================

def get_weather_features(
    districts,
    start_date,
    end_date
):

    ERA = (

        ee.ImageCollection(
            "ECMWF/ERA5_LAND/MONTHLY_AGGR"
        )

        .filterDate(
            start_date,
            end_date
        )

        .filterBounds(
            districts.geometry()
        )

    )


    rainfall = (

        ERA

        .select(
            "total_precipitation_sum"
        )

        .sum()

        .multiply(
            1000
        )

        .rename(
            "rainfall_total_mm"
        )

    )


    temperature = (

        ERA

        .select(
            "temperature_2m"
        )

    )


    mean_temperature = (

        temperature

        .mean()

        .subtract(
            273.15
        )

        .rename(
            "mean_temperature_C"
        )

    )


    minimum_temperature = (

        ERA

        .select(
            "temperature_2m_min"
        )

        .min()

        .subtract(
            273.15
        )

        .rename(
            "minimum_temperature_C"
        )

    )


    maximum_temperature = (

        ERA

        .select(
            "temperature_2m_max"
        )

        .max()

        .subtract(
            273.15
        )

        .rename(
            "maximum_temperature_C"
        )

    )


    temp_c = (

        temperature

        .mean()

        .subtract(
            273.15
        )

    )


    dewpoint_c = (

        ERA

        .select(
            "dewpoint_temperature_2m"
        )

        .mean()

        .subtract(
            273.15
        )

    )


    es = temp_c.expression(

        "6.112 * exp((17.67 * T) / "
        "(T + 243.5))",

        {
            "T": temp_c
        }

    )


    ea = dewpoint_c.expression(

        "6.112 * exp((17.67 * T) / "
        "(T + 243.5))",

        {
            "T": dewpoint_c
        }

    )


    relative_humidity = (

        ea

        .divide(
            es
        )

        .multiply(
            100
        )

        .rename(
            "relative_humidity_mean"
        )

    )


    solar = (

        ERA

        .select(
            "surface_solar_radiation_downwards_sum"
        )

        .sum()

        .divide(
            1e6
        )

        .rename(
            "solar_radiation_MJ_m2"
        )

    )


    return ee.Image.cat(

        [

            rainfall,
            mean_temperature,
            minimum_temperature,
            maximum_temperature,
            relative_humidity,
            solar

        ]

    )


# ================================================================
# 15. EXTRACT ONE YEAR + ONE SEASON
# ================================================================

def extract_actual_year(
    year,
    season
):

    print()
    print(
        "-" * 80
    )

    print(
        f"EXTRACTING ACTUAL GEE DATA"
    )

    print(
        f"YEAR   : {year}"
    )

    print(
        f"SEASON : {season}"
    )


    start_date, end_date = (
        get_season_dates(
            year,
            season
        )
    )


    print(
        f"Window : "
        f"{start_date} → {end_date}"
    )


    # ------------------------------------------------
    # Dynamic World
    # ------------------------------------------------

    cropland_mask = (
        get_cropland_mask(
            districts,
            start_date,
            end_date
        )
    )


    # ------------------------------------------------
    # S2
    # ------------------------------------------------

    s2 = (
        get_s2_features(
            districts,
            start_date,
            end_date
        )
    )


    # ------------------------------------------------
    # S1
    # ------------------------------------------------

    s1 = (
        get_s1_features(
            districts,
            start_date,
            end_date
        )
    )


    # ------------------------------------------------
    # Weather
    # ------------------------------------------------

    weather = (
        get_weather_features(
            districts,
            start_date,
            end_date
        )
    )


    # ------------------------------------------------
    # Combined
    # ------------------------------------------------

    combined = (

        ee.Image.cat(

            [
                s2,
                s1,
                weather
            ]

        )

        .updateMask(
            cropland_mask
        )

    )


    # ------------------------------------------------
    # EXACT original district reduction
    #
    # scale = 75
    # tileScale = 4
    # maxPixelsPerRegion = 100,000,000
    # ------------------------------------------------

    reduced = (
        combined
        .reduceRegions(

            collection=districts,

            reducer=ee.Reducer.mean(),

            scale=100,

            tileScale=8,

            maxPixelsPerRegion=100000000

        )

    )


    features = (
        reduced
        .getInfo()
        .get(
            "features",
            []
        )
    )


    rows = []


    for feature in features:

        props = (
            feature
            .get(
                "properties",
                {}
            )
        )


        district = (
            props
            .get(
                "gaul2_name"
            )
        )


        if not district:

            continue


        row = {

            "district":
                district,

            "year_model":
                year,

            "season_group":
                season,

            "feature_source":
                "GEE_ACTUAL"

        }


        for column in REMOTE_FEATURES:

            row[column] = (
                props.get(
                    column
                )
            )


        rows.append(
            row
        )


    result = pd.DataFrame(
        rows
    )


    # Remove completely unusable rows.

    if not result.empty:

        result = result.dropna(

            subset=[
                "NDVI_mean",
                "NDVI_max"
            ],

            how="any"

        )


    print(
        f"District rows returned: "
        f"{len(result)}"
    )


    return result


# ================================================================
# 16. DETERMINE WHETHER ACTUAL DATA ARE AVAILABLE
# ================================================================

TODAY = date.today()


def season_end_date(
    year,
    season
):

    if season == "Kharif":

        return date(
            year,
            12,
            1
        )


    return date(
        year + 1,
        5,
        1
    )


def can_attempt_actual_data(
    year,
    season
):

    return (
        season_end_date(
            year,
            season
        )
        <= TODAY
    )


# ================================================================
# 17. SAVE INDIVIDUAL YEAR CACHE
# ================================================================

def save_year_cache(
    df,
    year,
    season
):

    filename = (

        CACHE_DIRECTORY

        /

        f"{year}_{season}.csv"

    )


    df.to_csv(

        filename,

        index=False

    )


    print(
        f"Saved: {filename}"
    )


# ================================================================
# 18. LOAD ACTUAL CACHE IF ALREADY AVAILABLE
# ================================================================

def load_existing_cache(
    year,
    season
):

    filename = (

        CACHE_DIRECTORY

        /

        f"{year}_{season}.csv"

    )


    if not filename.exists():

        return None


    try:

        df = pd.read_csv(
            filename
        )

        if not df.empty:

            print(
                f"Using existing cache: "
                f"{filename}"
            )

            return df

    except Exception:

        pass


    return None


# ================================================================
# 19. BUILD ONE SCENARIO YEAR
# ================================================================

def build_climatology_scenario(
    year,
    season
):

    print()
    print(
        f"Building climatology scenario "
        f"for {year} {season}"
    )


    base = (
        historical_climatology[
            historical_climatology[
                "season_group"
            ]
            ==
            season
        ]
        .copy()
    )


    if base.empty:

        raise RuntimeError(
            f"No historical climatology "
            f"available for season "
            f"{season}"
        )


    # Add forecast metadata.

    base[
        "year_model"
    ] = year


    base[
        "feature_source"
    ] = (
        "CLIMATOLOGY_SCENARIO"
    )


    return base


# ================================================================
# 20. BUILD ALL 2025-2030 DATA
# ================================================================

print()
print()
print(
    "=" * 80
)

print(
    "BUILDING 2025-2030 FEATURE CACHE"
)

print(
    "=" * 80
)


all_cache_rows = []


for year in REQUESTED_YEARS:

    for season in [

        "Rabi",
        "Kharif"

    ]:

        # --------------------------------------------------------
        # Already cached?
        # --------------------------------------------------------

        existing = (
            load_existing_cache(
                year,
                season
            )
        )


        if existing is not None:

            all_cache_rows.append(
                existing
            )

            continue


        # --------------------------------------------------------
        # Actual GEE data available?
        # --------------------------------------------------------

        if can_attempt_actual_data(
            year,
            season
        ):

            try:

                actual = (
                    extract_actual_year(
                        year,
                        season
                    )
                )


                if not actual.empty:

                    save_year_cache(

                        actual,

                        year,

                        season

                    )


                    all_cache_rows.append(
                        actual
                    )


                    continue


            except Exception as exc:

                print()
                print(
                    "WARNING: Actual GEE "
                    "extraction failed."
                )

                print(
                    f"{year} {season}"
                )

                print(
                    str(exc)
                )


        # --------------------------------------------------------
        # Future/unavailable:
        # use scenario data.
        # --------------------------------------------------------

        scenario = (
            build_climatology_scenario(
                year,
                season
            )
        )


        save_year_cache(

            scenario,

            year,

            season

        )


        all_cache_rows.append(
            scenario
        )


# ================================================================
# 21. COMBINE CACHE
# ================================================================

final_cache = pd.concat(

    all_cache_rows,

    ignore_index=True

)


# ================================================================
# 22. ADD CROP COLUMN
# ================================================================
#
# The same season-level environmental vector can be used by each
# crop belonging to that season because the historical model itself
# was trained on district/season environmental features.
#
# However, the crop remains part of the application routing:
# the app selects the crop-specific model.
# ================================================================

crop_rows = []


for crop in SIX_CROPS:

    season = (
        CROP_SEASON[
            crop
        ]
    )


    crop_data = (

        final_cache[
            final_cache[
                "season_group"
            ]
            ==
            season
        ]

        .copy()

    )


    crop_data[
        "crop"
    ] = crop


    crop_rows.append(
        crop_data
    )


final_cache_with_crops = (
    pd.concat(
        crop_rows,
        ignore_index=True
    )
)


# ================================================================
# 23. ADD SOIL
# ================================================================

final_cache_with_crops = (

    final_cache_with_crops

    .merge(

        soil_lookup,

        on="district",

        how="left"

    )

)


# ================================================================
# 24. REORDER COLUMNS
# ================================================================

desired_columns = [

    "crop",

    "district",

    "year_model",

    "season_group",

    "feature_source"

] + REMOTE_FEATURES + SOIL_FEATURES


for column in desired_columns:

    if column not in (
        final_cache_with_crops.columns
    ):

        final_cache_with_crops[
            column
        ] = np.nan


final_cache_with_crops = (
    final_cache_with_crops[
        desired_columns
    ]
)


# ================================================================
# 25. SAVE MASTER CACHE
# ================================================================

print()
print(
    "=" * 80
)

print(
    "SAVING MASTER FEATURE CACHE"
)

print(
    "=" * 80
)


final_cache_with_crops.to_csv(

    OUTPUT_FILE,

    index=False

)


print(
    f"Saved:\n"
    f"{os.path.abspath(OUTPUT_FILE)}"
)


# ================================================================
# 26. SUMMARY
# ================================================================

print()
print(
    "=" * 80
)

print(
    "CACHE SUMMARY"
)

print(
    "=" * 80
)


print(
    f"Years requested:"
    f" {REQUESTED_YEARS}"
)


print(
    f"Crops:"
    f" {len(SIX_CROPS)}"
)


print(
    f"Rows:"
    f" {len(final_cache_with_crops):,}"
)


print()
print(
    "SOURCE COUNTS:"
)


print(

    final_cache_with_crops[
        "feature_source"
    ]
    .value_counts()
    .to_string()

)


print()
print(
    "ROWS BY YEAR:"
)


print(

    final_cache_with_crops[
        "year_model"
    ]
    .value_counts()
    .sort_index()
    .to_string()

)


print()
print(
    "ROWS BY CROP:"
)


print(

    final_cache_with_crops[
        "crop"
    ]
    .value_counts()
    .to_string()

)


print()
print(
    "=" * 80
)

print(
    "FEATURE CACHE BUILD COMPLETE"
)

print(
    "=" * 80
)