# ================================================================
# ALL REMAINING CROP-SPECIFIC EXTRA TREES MODELS
#
# PURPOSE:
#   Test all crops NOT already included in the previous
#   major-crop experiment.
#
# APPROACH:
#   One model per crop
#
# FEATURES:
#   district
#   year_model
#   Sentinel-2
#   Sentinel-1
#   Weather
#   Soil
#
# REMOVED:
#   crop
#   season_group
#
# TARGET:
#   log1p(yield_t_ha)
#
# TRAIN:
#   2016–2023
#
# TEST:
#   2024
#
# IMPORTANT:
#   Crops are NOT removed because of low R².
#   They are evaluated first.
#
# ================================================================


import os
import re
import pickle
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


warnings.filterwarnings("ignore")


# ================================================================
# 1. SETTINGS
# ================================================================

DATASET_PATH = (
    "punjab_model1_master_with_s1_weather_soil.csv"
)


OUTPUT_DIR = (
    "remaining_crop_extratrees"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ------------------------------------------------
# TARGET TRANSFORMATION
# ------------------------------------------------

USE_LOG_TARGET = True


# ------------------------------------------------
# TEMPORAL SPLIT
# ------------------------------------------------

TRAIN_YEARS = list(
    range(2016, 2024)
)

TEST_YEARS = [
    2024
]


# ------------------------------------------------
# MINIMUM DATA REQUIREMENTS
#
# These are only used to decide whether a crop
# has enough data for a dedicated model.
# ------------------------------------------------

MIN_TRAIN_ROWS = 50

MIN_TEST_ROWS = 10


# ================================================================
# 2. CROPS ALREADY TESTED
# ================================================================
#
# These are the 15 crops from the previous major-crop experiment.
#
# The script will automatically test everything else.
# ================================================================

ALREADY_TESTED_CROPS = [

    "Wheat",

    "Rice",

    "Cotton",

    "Sugarcane",

    "Maize (Autumn)",

    "Maize (Spring)",

    "Rapeseed & Mustard",

    "Bajra",

    "Jowar",

    "Gram",

    "Moong",

    "Sesamum",

    "Tobacco",

    "Groundnut",

    "Barley"

]


# ================================================================
# 3. EXTRA TREES SETTINGS
# ================================================================
#
# These are the same baseline settings that produced our
# previous Extra Trees result.
#
# We are NOT doing Optuna here.
# ================================================================

EXTRA_TREES_PARAMS = {

    "n_estimators":
        500,

    "max_depth":
        None,

    "min_samples_split":
        2,

    "min_samples_leaf":
        1,

    "max_features":
        0.8,

    "bootstrap":
        False,

    "random_state":
        42,

    "n_jobs":
        -1

}


# ================================================================
# 4. FEATURES
# ================================================================

# ------------------------------------------------
# CATEGORICAL
#
# Crop is removed.
# Season is removed.
# District stays because district is part of the
# observation identity.
# ------------------------------------------------

categorical_features = [

    "district"

]


# ------------------------------------------------
# NUMERICAL
# ------------------------------------------------

numerical_features = [

    # ============================================================
    # TIME
    # ============================================================

    "year_model",


    # ============================================================
    # SENTINEL-2
    # ============================================================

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


    # ============================================================
    # SENTINEL-1
    # ============================================================

    "VV_mean",
    "VV_max",

    "VH_mean",
    "VH_max",

    "VV_VH_mean",
    "VV_VH_max",


    # ============================================================
    # WEATHER
    # ============================================================

    "rainfall_total_mm",

    "mean_temperature_C",

    "minimum_temperature_C",

    "maximum_temperature_C",

    "relative_humidity_mean",

    "solar_radiation_MJ_m2",


    # ============================================================
    # SOIL
    # ============================================================

    "clay_pct",

    "sand_pct",

    "soil_organic_carbon_g_kg",

    "soil_pH",

    "soil_water_content_pct"

]


ALL_FEATURES = (
    categorical_features
    +
    numerical_features
)


# ================================================================
# 5. LOAD DATASET
# ================================================================

print("=" * 80)

print(
    "LOADING FIXED VERIFIED MASTER DATASET"
)

print("=" * 80)


if not os.path.exists(
    DATASET_PATH
):

    raise FileNotFoundError(

        f"\nDataset not found:\n"
        f"{os.path.abspath(DATASET_PATH)}"

    )


df = pd.read_csv(
    DATASET_PATH
)


print(
    f"Rows    : {len(df):,}"
)

print(
    f"Columns : {len(df)}"
)


# ================================================================
# 6. BASIC CLEANING
# ================================================================

print()
print(
    "=" * 80
)

print(
    "BASIC CLEANING"
)

print(
    "=" * 80
)


# ------------------------------------------------
# Remove completely empty rows
# ------------------------------------------------

df = df.dropna(
    how="all"
).copy()


# ------------------------------------------------
# Extract year
# ------------------------------------------------

def extract_year(
    value
):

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


df["year_model"] = (
    df["year"]
    .apply(
        extract_year
    )
)


df = df.dropna(
    subset=[
        "year_model"
    ]
).copy()


df["year_model"] = (
    df["year_model"]
    .astype(int)
)


# ------------------------------------------------
# Convert yield
# ------------------------------------------------

df["yield_t_ha"] = pd.to_numeric(
    df["yield_t_ha"],
    errors="coerce"
)


df = df.dropna(
    subset=[
        "yield_t_ha"
    ]
).copy()


# ------------------------------------------------
# Remove negative targets
# ------------------------------------------------

negative_count = (
    df["yield_t_ha"] < 0
).sum()


if negative_count > 0:

    print(
        f"Removing {negative_count} "
        f"negative-yield rows."
    )

    df = df[
        df["yield_t_ha"] >= 0
    ].copy()


# ------------------------------------------------
# Replace infinite numeric values
# ------------------------------------------------

numeric_columns = (
    df
    .select_dtypes(
        include=[np.number]
    )
    .columns
)


df[numeric_columns] = (
    df[numeric_columns]
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
)


# ------------------------------------------------
# Clean categorical values
# ------------------------------------------------

for col in [

    "district",
    "crop",
    "season_group"

]:

    if col in df.columns:

        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
        )


print(
    f"Rows after cleaning: "
    f"{len(df):,}"
)


# ================================================================
# 7. REQUIRED COLUMN CHECK
# ================================================================

required_columns = (

    ALL_FEATURES

    +

    [
        "crop",
        "season_group",
        "year",
        "yield_t_ha"
    ]

)


missing_columns = [

    col

    for col in required_columns

    if col not in df.columns

]


if missing_columns:

    raise ValueError(

        "Missing required columns:\n"
        +
        "\n".join(
            missing_columns
        )

    )


# ================================================================
# 8. FIND ALL CROPS
# ================================================================

all_crops = (
    sorted(
        df["crop"]
        .dropna()
        .unique()
        .tolist()
    )
)


remaining_crops = [

    crop

    for crop in all_crops

    if crop
    not in
    ALREADY_TESTED_CROPS

]


print()
print(
    "=" * 80
)

print(
    "CROP INVENTORY"
)

print(
    "=" * 80
)


print(
    f"Total unique crops in dataset: "
    f"{len(all_crops)}"
)


print(
    f"Previously tested major crops: "
    f"{len(ALREADY_TESTED_CROPS)}"
)


print(
    f"Remaining crops to test: "
    f"{len(remaining_crops)}"
)


print()
print(
    "REMAINING CROPS:"
)


for i, crop in enumerate(
    remaining_crops,
    start=1
):

    count = int(
        (
            df["crop"]
            ==
            crop
        ).sum()
    )

    print(
        f"{i:>3}. "
        f"{crop:<30} "
        f"{count:>5} rows"
    )


# ================================================================
# 9. TRAIN / TEST SPLIT
# ================================================================

train_df = df[
    df["year_model"]
    .isin(
        TRAIN_YEARS
    )
].copy()


test_df = df[
    df["year_model"]
    .isin(
        TEST_YEARS
    )
].copy()


print()
print(
    "=" * 80
)

print(
    "TEMPORAL SPLIT"
)

print(
    "=" * 80
)


print(
    f"Training years : "
    f"{TRAIN_YEARS}"
)


print(
    f"Testing years  : "
    f"{TEST_YEARS}"
)


print(
    f"Training rows  : "
    f"{len(train_df):,}"
)


print(
    f"Testing rows   : "
    f"{len(test_df):,}"
)


# ================================================================
# 10. PREPROCESSOR CREATOR
# ================================================================

def create_preprocessor():

    # ------------------------------------------------------------
    # Categorical
    # ------------------------------------------------------------

    categorical_pipeline = Pipeline(

        steps=[

            (
                "imputer",

                SimpleImputer(
                    strategy=
                    "most_frequent"
                )

            ),

            (
                "onehot",

                OneHotEncoder(

                    handle_unknown=
                    "ignore",

                    sparse_output=
                    False

                )

            )

        ]

    )


    # ------------------------------------------------------------
    # Numerical
    # ------------------------------------------------------------

    numerical_pipeline = Pipeline(

        steps=[

            (
                "imputer",

                SimpleImputer(
                    strategy=
                    "median"
                )

            )

        ]

    )


    # ------------------------------------------------------------
    # Combined
    # ------------------------------------------------------------

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "categorical",

                categorical_pipeline,

                categorical_features

            ),

            (
                "numerical",

                numerical_pipeline,

                numerical_features

            )

        ],

        remainder="drop"

    )


    return preprocessor


# ================================================================
# 11. FEATURE FAMILY CLASSIFIER
# ================================================================

def get_feature_family(
    feature_name
):

    # ------------------------------------------------------------
    # District
    # ------------------------------------------------------------

    if feature_name.startswith(
        "categorical__district_"
    ):

        return "District"


    # ------------------------------------------------------------
    # Year
    # ------------------------------------------------------------

    if feature_name.startswith(
        "numerical__year_model"
    ):

        return "Year"


    # ------------------------------------------------------------
    # Sentinel-2
    # ------------------------------------------------------------

    if any(

        feature_name.startswith(
            "numerical__"
            +
            prefix
        )

        for prefix in [

            "NDVI",
            "EVI",
            "NDRE",
            "GNDVI",
            "NDWI"

        ]

    ):

        return "Sentinel-2"


    # ------------------------------------------------------------
    # Sentinel-1
    # ------------------------------------------------------------

    if any(

        feature_name.startswith(
            "numerical__"
            +
            prefix
        )

        for prefix in [

            "VV_",
            "VH_"

        ]

    ):

        return "Sentinel-1"


    # ------------------------------------------------------------
    # Weather
    # ------------------------------------------------------------

    if any(

        feature_name.startswith(
            "numerical__"
            +
            prefix
        )

        for prefix in [

            "rainfall",
            "mean_temperature",
            "minimum_temperature",
            "maximum_temperature",
            "relative_humidity",
            "solar_radiation"

        ]

    ):

        return "Weather"


    # ------------------------------------------------------------
    # Soil
    # ------------------------------------------------------------

    if any(

        feature_name.startswith(
            "numerical__"
            +
            prefix
        )

        for prefix in [

            "clay",
            "sand",
            "soil_"

        ]

    ):

        return "Soil"


    return "Other"


# ================================================================
# 12. SAFE FILENAMES
# ================================================================

def safe_filename(
    text
):

    return re.sub(

        r"[^A-Za-z0-9_-]+",

        "_",

        text

    ).strip(
        "_"
    )


# ================================================================
# 13. RESULT STORAGE
# ================================================================

all_metrics = []

all_predictions = []

all_feature_importance = []

all_family_importance = []


# ================================================================
# 14. LOOP THROUGH REMAINING CROPS
# ================================================================

for crop_name in remaining_crops:


    print()
    print()
    print(
        "#" * 80
    )

    print(
        f"CROP: {crop_name}"
    )

    print(
        "#" * 80
    )


    # ------------------------------------------------------------
    # Crop-specific train/test data
    # ------------------------------------------------------------

    crop_train = train_df[
        train_df[
            "crop"
        ]
        ==
        crop_name
    ].copy()


    crop_test = test_df[
        test_df[
            "crop"
        ]
        ==
        crop_name
    ].copy()


    train_count = len(
        crop_train
    )


    test_count = len(
        crop_test
    )


    print(
        f"Training rows: "
        f"{train_count}"
    )


    print(
        f"Testing rows : "
        f"{test_count}"
    )


    # ============================================================
    # SAMPLE CHECK
    # ============================================================

    if train_count < MIN_TRAIN_ROWS:

        print(
            f"SKIPPED — training rows "
            f"< {MIN_TRAIN_ROWS}"
        )


        all_metrics.append({

            "crop":
                crop_name,

            "status":
                "INSUFFICIENT_TRAIN_DATA",

            "train_rows":
                train_count,

            "test_rows":
                test_count,

            "MAE_t_ha":
                np.nan,

            "RMSE_t_ha":
                np.nan,

            "R2":
                np.nan,

            "data_tier":
                "INSUFFICIENT_DATA"

        })


        continue


    if test_count < MIN_TEST_ROWS:

        print(
            f"SKIPPED — testing rows "
            f"< {MIN_TEST_ROWS}"
        )


        all_metrics.append({

            "crop":
                crop_name,

            "status":
                "INSUFFICIENT_TEST_DATA",

            "train_rows":
                train_count,

            "test_rows":
                test_count,

            "MAE_t_ha":
                np.nan,

            "RMSE_t_ha":
                np.nan,

            "R2":
                np.nan,

            "data_tier":
                "INSUFFICIENT_DATA"

        })


        continue


    # ============================================================
    # BUILD INPUTS
    # ============================================================

    X_train = crop_train[
        ALL_FEATURES
    ].copy()


    X_test = crop_test[
        ALL_FEATURES
    ].copy()


    y_train_raw = (
        crop_train[
            "yield_t_ha"
        ]
        .astype(float)
        .values
    )


    y_test_raw = (
        crop_test[
            "yield_t_ha"
        ]
        .astype(float)
        .values
    )


    # ============================================================
    # LOG TARGET
    # ============================================================

    if USE_LOG_TARGET:

        y_train = np.log1p(
            y_train_raw
        )

    else:

        y_train = (
            y_train_raw
        )


    # ============================================================
    # PREPROCESSING
    # ============================================================

    preprocessor = (
        create_preprocessor()
    )


    # ============================================================
    # EXTRA TREES
    # ============================================================

    model = ExtraTreesRegressor(
        **EXTRA_TREES_PARAMS
    )


    # ============================================================
    # PIPELINE
    # ============================================================

    pipeline = Pipeline(

        steps=[

            (
                "preprocessor",

                preprocessor

            ),

            (
                "model",

                model

            )

        ]

    )


    # ============================================================
    # TRAIN
    # ============================================================

    print(
        "Training..."
    )


    pipeline.fit(

        X_train,

        y_train

    )


    print(
        "Training complete."
    )


    # ============================================================
    # PREDICT
    # ============================================================

    predictions_model_scale = (
        pipeline.predict(
            X_test
        )
    )


    if USE_LOG_TARGET:

        predictions = np.expm1(
            predictions_model_scale
        )

    else:

        predictions = (
            predictions_model_scale
        )


    # Prevent impossible negative yields.

    predictions = np.maximum(
        predictions,
        0
    )


    # ============================================================
    # METRICS
    # ============================================================

    mae = mean_absolute_error(

        y_test_raw,

        predictions

    )


    rmse = np.sqrt(

        mean_squared_error(

            y_test_raw,

            predictions

        )

    )


    r2 = r2_score(

        y_test_raw,

        predictions

    )


    # ============================================================
    # CLASSIFY CROP BY PERFORMANCE
    # ============================================================

    if r2 >= 0.60:

        performance_tier = (
            "STRONG"
        )

    elif r2 >= 0.30:

        performance_tier = (
            "MODERATE"
        )

    elif r2 >= 0.00:

        performance_tier = (
            "WEAK"
        )

    else:

        performance_tier = (
            "POOR"
        )


    # ============================================================
    # PRINT RESULT
    # ============================================================

    print()
    print(
        "RESULTS"
    )


    print(
        f"MAE  : "
        f"{mae:.4f} t/ha"
    )


    print(
        f"RMSE : "
        f"{rmse:.4f} t/ha"
    )


    print(
        f"R²   : "
        f"{r2:.4f}"
    )


    print(
        f"Tier : "
        f"{performance_tier}"
    )


    # ============================================================
    # SAVE METRICS
    # ============================================================

    all_metrics.append({

        "crop":
            crop_name,

        "status":
            "TRAINED",

        "train_rows":
            train_count,

        "test_rows":
            test_count,

        "MAE_t_ha":
            mae,

        "RMSE_t_ha":
            rmse,

        "R2":
            r2,

        "data_tier":
            performance_tier

    })


    # ============================================================
    # PREDICTIONS
    # ============================================================

    prediction_df = crop_test[

        [
            "district",
            "crop",
            "year",
            "season_group",
            "yield_t_ha"
        ]

    ].copy()


    prediction_df[
        "Predicted_Yield_t_ha"
    ] = predictions


    prediction_df[
        "Absolute_Error_t_ha"
    ] = (

        prediction_df[
            "yield_t_ha"
        ]

        -

        prediction_df[
            "Predicted_Yield_t_ha"
        ]

    ).abs()


    prediction_df[
        "Signed_Error_t_ha"
    ] = (

        prediction_df[
            "Predicted_Yield_t_ha"
        ]

        -

        prediction_df[
            "yield_t_ha"
        ]

    )


    prediction_df = (
        prediction_df
        .rename(

            columns={

                "yield_t_ha":
                    "Actual_Yield_t_ha"

            }

        )
    )


    all_predictions.append(
        prediction_df
    )


    # ============================================================
    # FEATURE IMPORTANCE
    # ============================================================

    feature_names = (

        pipeline
        .named_steps[
            "preprocessor"
        ]
        .get_feature_names_out()

    )


    importances = (

        pipeline
        .named_steps[
            "model"
        ]
        .feature_importances_

    )


    importance_df = pd.DataFrame({

        "crop":
            crop_name,

        "feature":
            feature_names,

        "importance":
            importances

    })


    # Determine family
    importance_df[
        "feature_family"
    ] = (

        importance_df[
            "feature"
        ]

        .apply(
            get_feature_family
        )

    )


    importance_df = (

        importance_df

        .sort_values(

            "importance",

            ascending=False

        )

        .reset_index(
            drop=True
        )

    )


    all_feature_importance.append(
        importance_df
    )


    # ============================================================
    # FEATURE FAMILY IMPORTANCE
    # ============================================================

    family_df = (

        importance_df

        .groupby(

            [
                "crop",
                "feature_family"

            ],

            as_index=False

        )[
            "importance"
        ]

        .sum()

        .sort_values(

            "importance",

            ascending=False

        )

        .reset_index(
            drop=True
        )

    )


    all_family_importance.append(
        family_df
    )


    print()
    print(
        "FEATURE FAMILY IMPORTANCE:"
    )


    print(
        family_df.to_string(
            index=False
        )
    )


    # ============================================================
    # SAVE MODEL
    # ============================================================

    model_filename = (

        safe_filename(
            crop_name
        )

        +

        "_ExtraTrees.pkl"

    )


    model_path = os.path.join(

        OUTPUT_DIR,

        model_filename

    )


    with open(
        model_path,
        "wb"
    ) as f:

        pickle.dump(
            pipeline,
            f
        )


    print()
    print(
        f"Model saved: "
        f"{model_path}"
    )


# ================================================================
# 15. COMBINE RESULTS
# ================================================================

print()
print()
print(
    "=" * 80
)

print(
    "COMBINING REMAINING CROP RESULTS"
)

print(
    "=" * 80
)


metrics_df = pd.DataFrame(
    all_metrics
)


predictions_df = (

    pd.concat(

        all_predictions,

        ignore_index=True

    )

    if all_predictions

    else pd.DataFrame()

)


importance_df = (

    pd.concat(

        all_feature_importance,

        ignore_index=True

    )

    if all_feature_importance

    else pd.DataFrame()

)


family_df = (

    pd.concat(

        all_family_importance,

        ignore_index=True

    )

    if all_family_importance

    else pd.DataFrame()

)


# ================================================================
# 16. TRAINED CROPS
# ================================================================

trained_metrics = (

    metrics_df[

        metrics_df[
            "status"
        ]
        ==
        "TRAINED"

    ]

    .copy()

)


# ================================================================
# 17. SORT BY R²
# ================================================================

if not trained_metrics.empty:

    trained_metrics = (

        trained_metrics

        .sort_values(

            "R2",

            ascending=False

        )

        .reset_index(
            drop=True
        )

    )


# ================================================================
# 18. PRINT ALL RESULTS
# ================================================================

print()
print(
    "=" * 80
)

print(
    "ALL REMAINING CROP RESULTS"
)

print(
    "=" * 80
)


if not trained_metrics.empty:

    print(

        trained_metrics[
            [
                "crop",
                "train_rows",
                "test_rows",
                "MAE_t_ha",
                "RMSE_t_ha",
                "R2",
                "data_tier"
            ]

        ]

        .to_string(
            index=False
        )

    )


# ================================================================
# 19. PERFORMANCE COUNTS
# ================================================================

if not trained_metrics.empty:

    print()
    print(
        "=" * 80
    )

    print(
        "PERFORMANCE TIER COUNTS"
    )

    print(
        "=" * 80
    )


    tier_counts = (

        trained_metrics[
            "data_tier"
        ]

        .value_counts()

    )


    print(
        tier_counts.to_string()
    )


# ================================================================
# 20. MACRO AND MEDIAN R²
# ================================================================

if not trained_metrics.empty:

    macro_r2 = (
        trained_metrics[
            "R2"
        ]
        .mean()
    )


    median_r2 = (
        trained_metrics[
            "R2"
        ]
        .median()
    )


    macro_mae = (
        trained_metrics[
            "MAE_t_ha"
        ]
        .mean()
    )


    macro_rmse = (
        trained_metrics[
            "RMSE_t_ha"
        ]
        .mean()
    )


else:

    macro_r2 = np.nan
    median_r2 = np.nan
    macro_mae = np.nan
    macro_rmse = np.nan


print()
print(
    "=" * 80
)

print(
    "REMAINING CROP MACRO RESULTS"
)

print(
    "=" * 80
)


print(
    f"Macro-average MAE  : "
    f"{macro_mae:.4f} t/ha"
)


print(
    f"Macro-average RMSE : "
    f"{macro_rmse:.4f} t/ha"
)


print(
    f"Macro-average R²   : "
    f"{macro_r2:.4f}"
)


print(
    f"Median crop R²     : "
    f"{median_r2:.4f}"
)


# ================================================================
# 21. LOWEST AND HIGHEST R²
# ================================================================

if not trained_metrics.empty:

    print()
    print(
        "=" * 80
    )

    print(
        "BEST REMAINING CROPS"
    )

    print(
        "=" * 80
    )


    print(

        trained_metrics[
            [
                "crop",
                "train_rows",
                "test_rows",
                "R2"
            ]
        ]

        .head(10)

        .to_string(
            index=False
        )

    )


    print()
    print(
        "=" * 80
    )

    print(
        "WORST REMAINING CROPS"
    )

    print(
        "=" * 80
    )


    print(

        trained_metrics[
            [
                "crop",
                "train_rows",
                "test_rows",
                "R2"
            ]
        ]

        .sort_values(
            "R2",
            ascending=True
        )

        .head(10)

        .to_string(
            index=False
        )

    )


# ================================================================
# 22. AVERAGE FEATURE-FAMILY IMPORTANCE
# ================================================================

if not family_df.empty:

    average_family = (

        family_df

        .groupby(

            "feature_family",

            as_index=False

        )[

            "importance"

        ]

        .mean()

        .sort_values(

            "importance",

            ascending=False

        )

        .reset_index(
            drop=True
        )

    )


    print()
    print(
        "=" * 80
    )

    print(
        "AVERAGE FEATURE-FAMILY IMPORTANCE"
    )

    print(
        "=" * 80
    )


    print(
        average_family.to_string(
            index=False
        )
    )


else:

    average_family = (
        pd.DataFrame()
    )


# ================================================================
# 23. POOLED PERFORMANCE
# ================================================================

if not predictions_df.empty:

    actual = (
        predictions_df[
            "Actual_Yield_t_ha"
        ]
        .values
    )


    predicted = (
        predictions_df[
            "Predicted_Yield_t_ha"
        ]
        .values
    )


    pooled_mae = (
        mean_absolute_error(
            actual,
            predicted
        )
    )


    pooled_rmse = np.sqrt(

        mean_squared_error(
            actual,
            predicted
        )

    )


    pooled_r2 = (
        r2_score(
            actual,
            predicted
        )
    )

else:

    pooled_mae = np.nan
    pooled_rmse = np.nan
    pooled_r2 = np.nan


print()
print(
    "=" * 80
)

print(
    "POOLED REMAINING-CROP PERFORMANCE"
)

print(
    "=" * 80
)


print(
    f"Pooled MAE  : "
    f"{pooled_mae:.4f} t/ha"
)


print(
    f"Pooled RMSE : "
    f"{pooled_rmse:.4f} t/ha"
)


print(
    f"Pooled R²   : "
    f"{pooled_r2:.4f}"
)


# ================================================================
# 24. SAVE RESULTS
# ================================================================

print()
print(
    "=" * 80
)

print(
    "SAVING RESULTS"
)

print(
    "=" * 80
)


metrics_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "remaining_crop_metrics.csv"
    ),

    index=False

)


if not trained_metrics.empty:

    trained_metrics.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "remaining_crop_trained_metrics.csv"
        ),

        index=False

    )


if not predictions_df.empty:

    predictions_df.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "remaining_crop_predictions.csv"
        ),

        index=False

    )


if not importance_df.empty:

    importance_df.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "remaining_crop_feature_importance.csv"
        ),

        index=False

    )


if not family_df.empty:

    family_df.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "remaining_crop_feature_family_importance.csv"
        ),

        index=False

    )


if not average_family.empty:

    average_family.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "remaining_crop_average_family_importance.csv"
        ),

        index=False

    )


# ================================================================
# 25. SUMMARY FILE
# ================================================================

summary = pd.DataFrame({

    "metric": [

        "number_of_remaining_crops",
        "number_successfully_trained",
        "macro_MAE_t_ha",
        "macro_RMSE_t_ha",
        "macro_R2",
        "median_crop_R2",
        "pooled_MAE_t_ha",
        "pooled_RMSE_t_ha",
        "pooled_R2"

    ],

    "value": [

        len(remaining_crops),

        len(trained_metrics),

        macro_mae,

        macro_rmse,

        macro_r2,

        median_r2,

        pooled_mae,

        pooled_rmse,

        pooled_r2

    ]

})


summary.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "remaining_crop_summary.csv"
    ),

    index=False

)


# ================================================================
# 26. FINAL MESSAGE
# ================================================================

print()
print(
    "=" * 80
)

print(
    "ALL REMAINING CROP MODELS COMPLETE"
)

print(
    "=" * 80
)


print()
print(
    f"Remaining crops considered: "
    f"{len(remaining_crops)}"
)


print(
    f"Crops successfully trained: "
    f"{len(trained_metrics)}"
)


print()
print(
    "No crop was removed because of low R²."
)


print(
    "Crops were skipped only when their train/test"
)


print(
    "sample counts were below the minimum thresholds."
)


print()
print(
    "Output directory:"
)


print(
    os.path.abspath(
        OUTPUT_DIR
    )
)


print()
print(
    "=" * 80
)