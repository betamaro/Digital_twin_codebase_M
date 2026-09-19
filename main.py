# ================================================================
# MODEL 1 — BASELINE CROP YIELD ESTIMATION
# LOG-TRANSFORMED TARGET
#
# DATA:
#   Punjab yield
#   Sentinel-2
#   Sentinel-1
#   Weather
#   Soil
#
# TARGET USED FOR TRAINING:
#   log1p(yield_t_ha)
#
# FINAL METRICS:
#   calculated on original yield_t_ha scale
#
# TRAIN:
#   2016–2022
#
# TEST:
#   2023–2024
#
# MODEL:
#   XGBoost Regressor
# ================================================================


import os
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

# IMPORTANT:
# Use the corrected / verified master dataset.
DATASET_PATH = "punjab_model1_master_with_s1_weather_soil.csv"

MODEL_OUTPUT = "xgboost_model1_log_yield.pkl"
PREDICTIONS_OUTPUT = "model1_log_test_predictions.csv"
FEATURE_IMPORTANCE_OUTPUT = "model1_log_feature_importance.csv"
CROP_METRICS_OUTPUT = "model1_log_crop_metrics.csv"


TRAIN_YEARS = list(range(2016, 2023))
TEST_YEARS = [2023, 2024]

RANDOM_STATE = 42


# ================================================================
# 2. LOAD DATASET
# ================================================================

print("=" * 70)
print("LOADING MODEL 1 DATASET")
print("=" * 70)


if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found:\n{os.path.abspath(DATASET_PATH)}"
    )


df = pd.read_csv(DATASET_PATH)


print(
    f"Rows    : {len(df):,}"
)

print(
    f"Columns : {len(df)}"
)


# ================================================================
# 3. BASIC CLEANING
# ================================================================

print()
print("=" * 70)
print("BASIC CLEANING")
print("=" * 70)


# ------------------------------------------------
# Remove completely empty rows
# ------------------------------------------------

df = df.dropna(
    how="all"
).copy()


# ------------------------------------------------
# Convert year
#
# Examples:
#   2016-17 -> 2016
#   2023-24 -> 2023
#   2016    -> 2016
# ------------------------------------------------

def extract_year(value):
    try:
        return int(
            str(value).split("-")[0]
        )

    except (
        ValueError,
        IndexError
    ):
        return np.nan


df["year_model"] = df[
    "year"
].apply(
    extract_year
)


# Remove rows where year could not be parsed
df = df.dropna(
    subset=["year_model"]
).copy()


df["year_model"] = (
    df["year_model"]
    .astype(int)
)


# ------------------------------------------------
# Convert target to numeric
# ------------------------------------------------

df["yield_t_ha"] = pd.to_numeric(
    df["yield_t_ha"],
    errors="coerce"
)


# Remove rows without target
df = df.dropna(
    subset=["yield_t_ha"]
).copy()


# ------------------------------------------------
# Remove invalid negative yields
# ------------------------------------------------
#
# Crop yield in t/ha should not be negative.
# We remove any accidental negative target.
# ------------------------------------------------

negative_yield_count = (
    df["yield_t_ha"] < 0
).sum()


if negative_yield_count > 0:

    print(
        f"Removing {negative_yield_count} "
        f"rows with negative yield."
    )

    df = df[
        df["yield_t_ha"] >= 0
    ].copy()


# ------------------------------------------------
# Remove infinite numerical values
# ------------------------------------------------

numeric_columns = df.select_dtypes(
    include=[np.number]
).columns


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
    f"Rows after cleaning: {len(df):,}"
)


# ================================================================
# 4. CHECK REQUIRED COLUMNS
# ================================================================

required_columns = [

    "district",
    "crop",
    "season_group",
    "year_model",
    "yield_t_ha",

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

    "soil_water_content_pct",
]


missing_required = [
    col
    for col in required_columns
    if col not in df.columns
]


if missing_required:

    raise ValueError(
        "The following required columns are missing:\n"
        + "\n".join(missing_required)
    )


# ================================================================
# 5. TRAIN / TEST SPLIT
# ================================================================

print()
print("=" * 70)
print("TRAIN / TEST SPLIT")
print("=" * 70)


train_df = df[
    df["year_model"].isin(
        TRAIN_YEARS
    )
].copy()


test_df = df[
    df["year_model"].isin(
        TEST_YEARS
    )
].copy()


if train_df.empty:
    raise ValueError(
        "Training dataset is empty."
    )


if test_df.empty:
    raise ValueError(
        "Testing dataset is empty."
    )


print(
    f"Training years: {TRAIN_YEARS}"
)

print(
    f"Testing years : {TEST_YEARS}"
)

print(
    f"Training rows : {len(train_df):,}"
)

print(
    f"Testing rows  : {len(test_df):,}"
)


# ================================================================
# 6. SHOW TARGET DISTRIBUTION BEFORE / AFTER LOG
# ================================================================

print()
print("=" * 70)
print("TARGET DISTRIBUTION")
print("=" * 70)


print(
    f"Raw training yield mean   : "
    f"{train_df['yield_t_ha'].mean():.4f} t/ha"
)

print(
    f"Raw training yield median : "
    f"{train_df['yield_t_ha'].median():.4f} t/ha"
)

print(
    f"Raw training yield max    : "
    f"{train_df['yield_t_ha'].max():.4f} t/ha"
)


# ================================================================
# 7. DEFINE FEATURES
# ================================================================

# ------------------------------------------------
# Categorical
# ------------------------------------------------

categorical_features = [
    "district",
    "crop",
    "season_group",
]


# ------------------------------------------------
# Numerical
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

    "soil_water_content_pct",
]


print()
print("=" * 70)
print("FEATURE SET")
print("=" * 70)


print()
print("Categorical features:")

for feature in categorical_features:
    print(
        f"  - {feature}"
    )


print()
print("Numerical features:")

for feature in numerical_features:
    print(
        f"  - {feature}"
    )


print()
print(
    f"Number of categorical features: "
    f"{len(categorical_features)}"
)


print(
    f"Number of numerical features: "
    f"{len(numerical_features)}"
)


print(
    f"Total raw input features: "
    f"{len(categorical_features) + len(numerical_features)}"
)


# ================================================================
# 8. CREATE X / y
# ================================================================

X_train = train_df[
    categorical_features
    +
    numerical_features
].copy()


X_test = test_df[
    categorical_features
    +
    numerical_features
].copy()


# ------------------------------------------------
# IMPORTANT:
#
# y_train_raw is the real yield.
#
# y_train is the transformed target used by
# XGBoost.
#
# log1p(y) = log(1 + y)
# ------------------------------------------------

y_train_raw = train_df[
    "yield_t_ha"
].values


y_test_raw = test_df[
    "yield_t_ha"
].values


y_train = np.log1p(
    y_train_raw
)


print()
print("=" * 70)
print("TARGET TRANSFORMATION")
print("=" * 70)


print(
    "Training target:"
)

print(
    "    log1p(yield_t_ha)"
)


print()
print(
    "Examples:"
)


example_values = np.array([
    1.0,
    2.0,
    5.0,
    10.0,
    50.0,
    80.0,
    100.0
])


for value in example_values:

    transformed = np.log1p(
        value
    )

    print(
        f"    {value:7.2f} "
        f"-> {transformed:7.4f}"
    )


# ================================================================
# 9. PREPROCESSING
# ================================================================

print()
print("=" * 70)
print("PREPROCESSING")
print("=" * 70)


# ------------------------------------------------
# Categorical pipeline
# ------------------------------------------------

categorical_pipeline = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )

    ]
)


# ------------------------------------------------
# Numerical pipeline
# ------------------------------------------------

numerical_pipeline = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        )

    ]
)


# ------------------------------------------------
# Combined preprocessor
# ------------------------------------------------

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


# ================================================================
# 10. XGBOOST MODEL
# ================================================================

model = XGBRegressor(

    # We now train on log1p(yield)
    objective="reg:squarederror",

    n_estimators=500,

    learning_rate=0.05,

    max_depth=6,

    min_child_weight=2,

    subsample=0.85,

    colsample_bytree=0.85,

    reg_alpha=0.0,

    reg_lambda=1.0,

    gamma=0.0,

    random_state=RANDOM_STATE,

    n_jobs=-1,

    tree_method="hist"
)


# ================================================================
# 11. COMPLETE PIPELINE
# ================================================================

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


# ================================================================
# 12. TRAIN
# ================================================================

print()
print("=" * 70)
print("TRAINING XGBOOST — LOG TARGET")
print("=" * 70)


print(
    "Model target = log1p(yield_t_ha)"
)


print(
    "Training started..."
)


pipeline.fit(
    X_train,
    y_train
)


print(
    "Training complete."
)


# ================================================================
# 13. PREDICTIONS
# ================================================================

print()
print("=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)


# Model predicts LOG(YIELD)
y_pred_log = pipeline.predict(
    X_test
)


# ------------------------------------------------
# Convert back to original t/ha units
#
# inverse of:
#     log1p(y)
#
# is:
#     expm1(y)
# ------------------------------------------------

y_pred = np.expm1(
    y_pred_log
)


# Numerical safety:
# yield cannot be negative.
y_pred = np.maximum(
    y_pred,
    0
)


# ================================================================
# 14. OVERALL METRICS
# ================================================================
#
# IMPORTANT:
#
# Metrics are calculated using:
#
#     actual raw yield
#     predicted raw yield
#
# NOT log values.
# ================================================================

mae = mean_absolute_error(
    y_test_raw,
    y_pred
)


rmse = np.sqrt(
    mean_squared_error(
        y_test_raw,
        y_pred
    )
)


r2 = r2_score(
    y_test_raw,
    y_pred
)


print()
print("=" * 70)
print("MODEL 1 TEST RESULTS — ORIGINAL YIELD SCALE")
print("=" * 70)


print(
    f"MAE  : {mae:.4f} t/ha"
)


print(
    f"RMSE : {rmse:.4f} t/ha"
)


print(
    f"R²   : {r2:.4f}"
)


# ================================================================
# 15. PREDICTION TABLE
# ================================================================

predictions = test_df[
    [
        "district",
        "crop",
        "year",
        "season_group",
        "yield_t_ha"
    ]
].copy()


predictions[
    "Predicted_Yield_t_ha"
] = y_pred


predictions[
    "Absolute_Error_t_ha"
] = (
    predictions[
        "yield_t_ha"
    ]
    -
    predictions[
        "Predicted_Yield_t_ha"
    ]
).abs()


predictions[
    "Signed_Error_t_ha"
] = (
    predictions[
        "Predicted_Yield_t_ha"
    ]
    -
    predictions[
        "yield_t_ha"
    ]
)


predictions = predictions.rename(
    columns={
        "yield_t_ha":
            "Actual_Yield_t_ha"
    }
)


predictions = predictions.sort_values(
    [
        "year",
        "district",
        "crop"
    ]
).reset_index(
    drop=True
)


print()
print("=" * 70)
print("SAMPLE PREDICTIONS")
print("=" * 70)


print(
    predictions
    .head(30)
    .to_string(
        index=False
    )
)


# ================================================================
# 16. CROP-BY-CROP METRICS
# ================================================================

print()
print("=" * 70)
print("CROP-BY-CROP RESULTS")
print("=" * 70)


crop_results = []


for crop_name, group in predictions.groupby(
    "crop"
):

    actual = group[
        "Actual_Yield_t_ha"
    ].values


    predicted = group[
        "Predicted_Yield_t_ha"
    ].values


    crop_mae = mean_absolute_error(
        actual,
        predicted
    )


    crop_rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )


    # R² is unstable for tiny groups.
    if len(group) >= 2:

        try:

            crop_r2 = r2_score(
                actual,
                predicted
            )

        except Exception:

            crop_r2 = np.nan

    else:

        crop_r2 = np.nan


    crop_results.append({

        "crop":
            crop_name,

        "MAE_t_ha":
            crop_mae,

        "RMSE_t_ha":
            crop_rmse,

        "R2":
            crop_r2,

        "test_rows":
            len(group)

    })


crop_metrics = pd.DataFrame(
    crop_results
).sort_values(
    "MAE_t_ha"
).reset_index(
    drop=True
)


print(
    crop_metrics.to_string(
        index=False
    )
)


# ================================================================
# 17. FEATURE IMPORTANCE
# ================================================================

print()
print("=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)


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


feature_importance = pd.DataFrame({

    "feature":
        feature_names,

    "importance":
        importances

})


feature_importance = (
    feature_importance
    .sort_values(
        "importance",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


print(
    feature_importance
    .head(40)
    .to_string(
        index=False
    )
)


# ================================================================
# 18. IMPORTANCE SUM
# ================================================================

importance_sum = (
    feature_importance[
        "importance"
    ]
    .sum()
)


print()
print(
    f"Feature importance sum: "
    f"{importance_sum:.6f}"
)


# ================================================================
# 19. SAVE MODEL
# ================================================================

print()
print("=" * 70)
print("SAVING OUTPUTS")
print("=" * 70)


with open(
    MODEL_OUTPUT,
    "wb"
) as f:

    pickle.dump(
        pipeline,
        f
    )


print(
    f"Model saved: "
    f"{MODEL_OUTPUT}"
)


# ================================================================
# 20. SAVE TEST PREDICTIONS
# ================================================================

predictions.to_csv(
    PREDICTIONS_OUTPUT,
    index=False
)


print(
    f"Predictions saved: "
    f"{PREDICTIONS_OUTPUT}"
)


# ================================================================
# 21. SAVE FEATURE IMPORTANCE
# ================================================================

feature_importance.to_csv(
    FEATURE_IMPORTANCE_OUTPUT,
    index=False
)


print(
    f"Feature importance saved: "
    f"{FEATURE_IMPORTANCE_OUTPUT}"
)


# ================================================================
# 22. SAVE CROP METRICS
# ================================================================

crop_metrics.to_csv(
    CROP_METRICS_OUTPUT,
    index=False
)


print(
    f"Crop metrics saved: "
    f"{CROP_METRICS_OUTPUT}"
)


# ================================================================
# 23. FINAL SUMMARY
# ================================================================

print()
print("=" * 70)
print("FINAL MODEL 1 SUMMARY")
print("=" * 70)


print(
    f"Training rows : "
    f"{len(train_df):,}"
)


print(
    f"Testing rows  : "
    f"{len(test_df):,}"
)


print(
    f"Raw features  : "
    f"{len(categorical_features) + len(numerical_features)}"
)


print(
    f"Transformed features: "
    f"{len(feature_names):,}"
)


print()
print(
    "TARGET TRANSFORMATION:"
)

print(
    "  Training: log1p(yield_t_ha)"
)

print(
    "  Prediction: expm1(log_prediction)"
)

print(
    "  Metrics: original t/ha scale"
)


print()
print(
    f"MAE           : "
    f"{mae:.4f} t/ha"
)


print(
    f"RMSE          : "
    f"{rmse:.4f} t/ha"
)


print(
    f"R²            : "
    f"{r2:.4f}"
)


print()
print(
    "FILES SAVED:"
)


print(
    f"  - {MODEL_OUTPUT}"
)


print(
    f"  - {PREDICTIONS_OUTPUT}"
)


print(
    f"  - {FEATURE_IMPORTANCE_OUTPUT}"
)


print(
    f"  - {CROP_METRICS_OUTPUT}"
)


print()
print("=" * 70)
print("LOG-TARGET MODEL COMPLETE")
print("=" * 70)