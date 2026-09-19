# ================================================================
# MAJOR CROP-SPECIFIC XGBOOST MODELS
#
# PURPOSE:
#   Train a separate model for each major crop.
#
# IMPORTANT:
#   Crop is NOT a feature inside its own model.
#   Season is also removed because the crop defines the context
#   and season is often constant for a given crop.
#
# FEATURES:
#   district
#   year
#   Sentinel-2
#   Sentinel-1
#   Weather
#   Soil
#
# TARGET:
#   Optional log1p(yield)
#
# TRAIN:
#   2016–2022
#
# TEST:
#   2023–2024
#
# OUTPUT:
#   - individual model files
#   - crop metrics
#   - pooled major-crop metrics
#   - predictions
#   - feature importance
#   - feature-family importance
# ================================================================


import os
import re
import pickle
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBRegressor


warnings.filterwarnings("ignore")


# ================================================================
# 1. SETTINGS
# ================================================================

DATASET_PATH = (
    "punjab_model1_master_with_s1_weather_soil.csv"
)

OUTPUT_DIR = "major_crop_models"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ------------------------------------------------
# Target transformation
#
# True:
#   train on log1p(yield)
#
# False:
#   train on raw yield
# ------------------------------------------------

USE_LOG_TARGET = True


# ------------------------------------------------
# Temporal split
# ------------------------------------------------

TRAIN_YEARS = list(
    range(2016, 2024)
)

TEST_YEARS = [
    2024
]


# ------------------------------------------------
# Minimum data requirements
#
# We don't want to train a separate model for
# a crop with almost no observations.
# ------------------------------------------------

MIN_TRAIN_ROWS = 50
MIN_TEST_ROWS = 10


# ------------------------------------------------
# Major crops
# ------------------------------------------------

MAJOR_CROPS = [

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
# 2. XGBOOST SETTINGS
# ================================================================
#
# Same settings for every crop.
#
# We are testing the MODEL STRUCTURE, not hyperparameters.
# Optuna comes later.
# ================================================================

XGB_PARAMS = {

    "objective":
        "reg:squarederror",

    "n_estimators":
        500,

    "learning_rate":
        0.05,

    "max_depth":
        6,

    "min_child_weight":
        2,

    "subsample":
        0.85,

    "colsample_bytree":
        0.85,

    "reg_alpha":
        0.0,

    "reg_lambda":
        1.0,

    "gamma":
        0.0,

    "random_state":
        42,

    "n_jobs":
        -1,

    "tree_method":
        "hist"
}


# ================================================================
# 3. FEATURES
# ================================================================

# ------------------------------------------------
# Categorical features
#
# Crop is intentionally NOT included.
# Season is intentionally NOT included.
# ------------------------------------------------

categorical_features = [

    "district"

]


# ------------------------------------------------
# Numerical features
# ------------------------------------------------

numerical_features = [

    # Time
    "year_model",

    # -----------------------------
    # Sentinel-2
    # -----------------------------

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

    # -----------------------------
    # Sentinel-1
    # -----------------------------

    "VV_mean",
    "VV_max",

    "VH_mean",
    "VH_max",

    "VV_VH_mean",
    "VV_VH_max",

    # -----------------------------
    # Weather
    # -----------------------------

    "rainfall_total_mm",

    "mean_temperature_C",

    "minimum_temperature_C",

    "maximum_temperature_C",

    "relative_humidity_mean",

    "solar_radiation_MJ_m2",

    # -----------------------------
    # Soil
    # -----------------------------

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
# 4. LOAD DATASET
# ================================================================

print("=" * 75)
print("LOADING FIXED VERIFIED MASTER DATASET")
print("=" * 75)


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
# 5. BASIC CLEANING
# ================================================================

print()
print("=" * 75)
print("BASIC CLEANING")
print("=" * 75)


# Remove completely empty rows

df = df.dropna(
    how="all"
).copy()


# ------------------------------------------------
# Extract numerical year
# ------------------------------------------------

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
# Yield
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
# Remove impossible negative yields
# ------------------------------------------------

negative_rows = (
    df["yield_t_ha"] < 0
).sum()


if negative_rows > 0:

    print(
        f"Removing {negative_rows} "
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
# Clean categorical strings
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
# 6. CHECK REQUIRED COLUMNS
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
# 7. SHOW AVAILABLE MAJOR CROPS
# ================================================================

print()
print("=" * 75)
print("MAJOR CROP AVAILABILITY")
print("=" * 75)


crop_counts = (
    df["crop"]
    .value_counts()
)


for crop in MAJOR_CROPS:

    total = int(
        crop_counts.get(
            crop,
            0
        )
    )


    print(
        f"{crop:<25} "
        f"{total:>5} total rows"
    )


# ================================================================
# 8. TRAIN / TEST DATA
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
print("=" * 75)
print("GLOBAL TEMPORAL SPLIT")
print("=" * 75)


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
# 9. PREPROCESSOR
# ================================================================

def create_preprocessor():

    # Categorical pipeline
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

                    sparse_output=False
                )
            )

        ]

    )


    # Numerical pipeline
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


    # Combined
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
# 10. FEATURE-FAMILY CLASSIFIER
# ================================================================

def get_feature_family(
    feature_name
):

    if feature_name.startswith(
        "categorical__district_"
    ):

        return "District"


    if feature_name.startswith(
        "numerical__year_model"
    ):

        return "Year"


    # Sentinel-2
    if any(
        feature_name.startswith(
            f"numerical__{prefix}"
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


    # Sentinel-1
    if any(
        feature_name.startswith(
            f"numerical__{prefix}"
        )

        for prefix in [
            "VV_",
            "VH_"
        ]
    ):

        return "Sentinel-1"


    # Weather
    if any(
        feature_name.startswith(
            f"numerical__{prefix}"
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


    # Soil
    if any(
        feature_name.startswith(
            f"numerical__{prefix}"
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
# 11. SAFE FILE NAME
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
# 12. STORAGE
# ================================================================

all_crop_metrics = []

all_predictions = []

all_feature_importance = []

all_family_importance = []

model_summary = []


trained_models = {}


# ================================================================
# 13. LOOP THROUGH MAJOR CROPS
# ================================================================

for crop_name in MAJOR_CROPS:


    print()
    print()
    print("#" * 75)
    print(
        f"CROP MODEL: {crop_name}"
    )
    print("#" * 75)


    # ------------------------------------------------------------
    # Crop-specific data
    # ------------------------------------------------------------

    crop_train = train_df[
        train_df["crop"]
        ==
        crop_name
    ].copy()


    crop_test = test_df[
        test_df["crop"]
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


    # ------------------------------------------------------------
    # Check data requirements
    # ------------------------------------------------------------

    if train_count < MIN_TRAIN_ROWS:

        print(
            "SKIPPED: "
            f"training rows < "
            f"{MIN_TRAIN_ROWS}"
        )

        model_summary.append({

            "crop":
                crop_name,

            "status":
                "SKIPPED_TRAIN_TOO_SMALL",

            "train_rows":
                train_count,

            "test_rows":
                test_count,

            "MAE_t_ha":
                np.nan,

            "RMSE_t_ha":
                np.nan,

            "R2":
                np.nan

        })

        continue


    if test_count < MIN_TEST_ROWS:

        print(
            "SKIPPED: "
            f"testing rows < "
            f"{MIN_TEST_ROWS}"
        )

        model_summary.append({

            "crop":
                crop_name,

            "status":
                "SKIPPED_TEST_TOO_SMALL",

            "train_rows":
                train_count,

            "test_rows":
                test_count,

            "MAE_t_ha":
                np.nan,

            "RMSE_t_ha":
                np.nan,

            "R2":
                np.nan

        })

        continue


    # ------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------

    X_crop_train = crop_train[
        ALL_FEATURES
    ].copy()


    X_crop_test = crop_test[
        ALL_FEATURES
    ].copy()


    y_crop_train_raw = (
        crop_train[
            "yield_t_ha"
        ]
        .astype(float)
        .values
    )


    y_crop_test_raw = (
        crop_test[
            "yield_t_ha"
        ]
        .astype(float)
        .values
    )


    # ------------------------------------------------------------
    # Target
    # ------------------------------------------------------------

    if USE_LOG_TARGET:

        y_crop_train = np.log1p(
            y_crop_train_raw
        )

    else:

        y_crop_train = (
            y_crop_train_raw
        )


    # ------------------------------------------------------------
    # Build pipeline
    # ------------------------------------------------------------

    preprocessor = (
        create_preprocessor()
    )


    model = XGBRegressor(
        **XGB_PARAMS
    )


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


    # ------------------------------------------------------------
    # Train
    # ------------------------------------------------------------

    print(
        "Training..."
    )


    pipeline.fit(

        X_crop_train,

        y_crop_train

    )


    print(
        "Training complete."
    )


    # ------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------

    predictions_model = (
        pipeline.predict(
            X_crop_test
        )
    )


    # Reverse log transform
    if USE_LOG_TARGET:

        predictions = (
            np.expm1(
                predictions_model
            )
        )

    else:

        predictions = (
            predictions_model
        )


    # No negative yields
    predictions = np.maximum(
        predictions,
        0
    )


    # ------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------

    mae = mean_absolute_error(
        y_crop_test_raw,
        predictions
    )


    rmse = np.sqrt(
        mean_squared_error(
            y_crop_test_raw,
            predictions
        )
    )


    r2 = r2_score(
        y_crop_test_raw,
        predictions
    )


    # ------------------------------------------------------------
    # Print crop result
    # ------------------------------------------------------------

    print()
    print(
        f"{crop_name} RESULTS"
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


    # ------------------------------------------------------------
    # Prediction table
    # ------------------------------------------------------------

    crop_predictions = crop_test[

        [
            "district",
            "crop",
            "year",
            "season_group",
            "yield_t_ha"
        ]

    ].copy()


    crop_predictions[
        "Predicted_Yield_t_ha"
    ] = predictions


    crop_predictions[
        "Absolute_Error_t_ha"
    ] = (

        crop_predictions[
            "yield_t_ha"
        ]

        -

        crop_predictions[
            "Predicted_Yield_t_ha"
        ]

    ).abs()


    crop_predictions[
        "Signed_Error_t_ha"
    ] = (

        crop_predictions[
            "Predicted_Yield_t_ha"
        ]

        -

        crop_predictions[
            "yield_t_ha"
        ]

    )


    crop_predictions = (
        crop_predictions.rename(

            columns={

                "yield_t_ha":
                    "Actual_Yield_t_ha"

            }

        )
    )


    crop_predictions[
        "model_crop"
    ] = crop_name


    all_predictions.append(
        crop_predictions
    )


    # ------------------------------------------------------------
    # Crop metric record
    # ------------------------------------------------------------

    all_crop_metrics.append({

        "crop":
            crop_name,

        "train_rows":
            train_count,

        "test_rows":
            test_count,

        "MAE_t_ha":
            mae,

        "RMSE_t_ha":
            rmse,

        "R2":
            r2

    })


    model_summary.append({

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
            r2

    })


    # ------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------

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


    # ------------------------------------------------------------
    # Feature-family importance
    # ------------------------------------------------------------

    family_df = (

        importance_df

        .groupby(
            [
                "crop",
                "feature_family"
            ],
            as_index=False
        )

        ["importance"]

        .sum()

    )


    family_df = (
        family_df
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


    # ------------------------------------------------------------
    # Print family importance
    # ------------------------------------------------------------

    print()
    print(
        "FEATURE FAMILY IMPORTANCE:"
    )


    print(
        family_df.to_string(
            index=False
        )
    )


    # ------------------------------------------------------------
    # Save crop model
    # ------------------------------------------------------------

    filename = (
        safe_filename(
            crop_name
        )
        +
        "_xgboost.pkl"
    )


    model_path = os.path.join(
        OUTPUT_DIR,
        filename
    )


    with open(
        model_path,
        "wb"
    ) as f:

        pickle.dump(
            pipeline,
            f
        )


    trained_models[
        crop_name
    ] = model_path


    print()
    print(
        f"Model saved: "
        f"{model_path}"
    )


# ================================================================
# 14. COMBINE RESULTS
# ================================================================

print()
print()
print("=" * 75)
print("COMBINING MAJOR CROP RESULTS")
print("=" * 75)


summary_df = pd.DataFrame(
    model_summary
)


crop_metrics_df = pd.DataFrame(
    all_crop_metrics
)


if all_predictions:

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

else:

    predictions_df = pd.DataFrame()


if all_feature_importance:

    feature_importance_df = (
        pd.concat(
            all_feature_importance,
            ignore_index=True
        )
    )

else:

    feature_importance_df = (
        pd.DataFrame()
    )


if all_family_importance:

    family_importance_df = (
        pd.concat(
            all_family_importance,
            ignore_index=True
        )
    )

else:

    family_importance_df = (
        pd.DataFrame()
    )


# ================================================================
# 15. MAJOR-CROP SUMMARY
# ================================================================

print()
print("=" * 75)
print("MAJOR CROP RESULTS")
print("=" * 75)


if not crop_metrics_df.empty:

    crop_metrics_df = (
        crop_metrics_df
        .sort_values(
            "R2",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )


    print(
        crop_metrics_df.to_string(
            index=False
        )
    )


# ================================================================
# 16. POOLED PERFORMANCE ACROSS MAJOR CROPS
# ================================================================
#
# This is NOT the main metric.
#
# It simply combines all predictions from the individually trained
# crop models.
# ================================================================

if not predictions_df.empty:

    pooled_actual = (
        predictions_df[
            "Actual_Yield_t_ha"
        ]
        .values
    )


    pooled_predicted = (
        predictions_df[
            "Predicted_Yield_t_ha"
        ]
        .values
    )


    pooled_mae = mean_absolute_error(
        pooled_actual,
        pooled_predicted
    )


    pooled_rmse = np.sqrt(
        mean_squared_error(
            pooled_actual,
            pooled_predicted
        )
    )


    pooled_r2 = r2_score(
        pooled_actual,
        pooled_predicted
    )


else:

    pooled_mae = np.nan
    pooled_rmse = np.nan
    pooled_r2 = np.nan


# ================================================================
# 17. MACRO CROP METRICS
# ================================================================
#
# Every crop gets equal importance here.
#
# This is useful because otherwise Sugarcane can dominate pooled
# metrics simply because its yield values are much larger.
# ================================================================

if not crop_metrics_df.empty:

    macro_mae = (
        crop_metrics_df[
            "MAE_t_ha"
        ]
        .mean()
    )


    macro_rmse = (
        crop_metrics_df[
            "RMSE_t_ha"
        ]
        .mean()
    )


    macro_r2 = (
        crop_metrics_df[
            "R2"
        ]
        .mean()
    )


    median_r2 = (
        crop_metrics_df[
            "R2"
        ]
        .median()
    )

else:

    macro_mae = np.nan
    macro_rmse = np.nan
    macro_r2 = np.nan
    median_r2 = np.nan


# ================================================================
# 18. PRINT OVERALL SUMMARY
# ================================================================

print()
print("=" * 75)
print("CROP-SPECIFIC MODEL SUMMARY")
print("=" * 75)


print(
    f"Pooled MAE       : "
    f"{pooled_mae:.4f} t/ha"
)


print(
    f"Pooled RMSE      : "
    f"{pooled_rmse:.4f} t/ha"
)


print(
    f"Pooled R²        : "
    f"{pooled_r2:.4f}"
)


print()
print(
    f"Macro-average MAE: "
    f"{macro_mae:.4f} t/ha"
)


print(
    f"Macro-average RMSE: "
    f"{macro_rmse:.4f} t/ha"
)


print(
    f"Macro-average R² : "
    f"{macro_r2:.4f}"
)


print(
    f"Median crop R²   : "
    f"{median_r2:.4f}"
)


# ================================================================
# 19. MOST IMPORTANT:
# FEATURE-FAMILY SUMMARY ACROSS CROPS
# ================================================================
#
# We calculate average family importance across the trained crop
# models.
# ================================================================

if not family_importance_df.empty:

    family_summary = (

        family_importance_df

        .groupby(
            "feature_family",
            as_index=False
        )

        ["importance"]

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
    print("=" * 75)
    print(
        "AVERAGE FEATURE-FAMILY IMPORTANCE "
        "ACROSS CROP MODELS"
    )
    print("=" * 75)


    print(
        family_summary.to_string(
            index=False
        )
    )

else:

    family_summary = (
        pd.DataFrame()
    )


# ================================================================
# 20. SAVE OUTPUT FILES
# ================================================================

print()
print("=" * 75)
print("SAVING RESULTS")
print("=" * 75)


summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "model_summary.csv"
    ),
    index=False
)


crop_metrics_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "crop_metrics.csv"
    ),
    index=False
)


if not predictions_df.empty:

    predictions_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "all_predictions.csv"
        ),
        index=False
    )


if not feature_importance_df.empty:

    feature_importance_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "feature_importance.csv"
        ),
        index=False
    )


if not family_importance_df.empty:

    family_importance_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "feature_family_importance.csv"
        ),
        index=False
    )


if not family_summary.empty:

    family_summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "average_family_importance.csv"
        ),
        index=False
    )


# ================================================================
# 21. FINAL MESSAGE
# ================================================================

print()
print("=" * 75)
print("CROP-SPECIFIC EXPERIMENT COMPLETE")
print("=" * 75)


print()
print(
    f"Trained crop models: "
    f"{len(trained_models)}"
)


print()
print(
    "Saved folder:"
)


print(
    os.path.abspath(
        OUTPUT_DIR
    )
)


print()
print(
    "IMPORTANT:"
)


print(
    "Crop and season were NOT used as model features."
)


print(
    "Each model was trained only on its own crop."
)


print(
    "The temporal split remained "
    "2016–2022 -> 2023–2024."
)


print()
print("=" * 75)