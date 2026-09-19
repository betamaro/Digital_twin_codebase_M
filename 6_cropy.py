# ================================================================
# FINAL SIX-CROP CROP-SPECIFIC EXTRA TREES MODELS
#
# CROPS:
#   1. Wheat
#   2. Jowar
#   3. Maize (Autumn)
#   4. Kharif Fodder
#   5. Cucumber
#   6. Phalsa
#
# APPROACH:
#   One independent model per crop
#
# FEATURES:
#   District
#   Year
#   Sentinel-2
#   Sentinel-1
#   Weather
#   Soil
#
# REMOVED:
#   Crop
#   Season Group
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
# MODEL:
#   Extra Trees Regressor
#
# OUTPUT:
#   - 6 individual model files
#   - crop metrics
#   - predictions
#   - feature importance
#   - feature-family importance
#   - overall six-crop summary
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
    "six_crop_extratrees_models"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ------------------------------------------------
# Target transformation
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
# ------------------------------------------------

MIN_TRAIN_ROWS = 50
MIN_TEST_ROWS = 10


# ================================================================
# 2. FINAL SIX CROPS
# ================================================================

SIX_CROPS = [

    # ------------------------------------------------
    # Final selected crops
    # ------------------------------------------------

    "Wheat",

    "Gram",

    "Maize (Autumn)",

    "Rapeseed & Mustard",

    "Jowar",

    "Sugarcane"

]


# ================================================================
# 3. EXTRA TREES PARAMETERS
# ================================================================
#
# These are the same baseline parameters that produced
# our previous best Extra Trees experiment.
#
# We are intentionally NOT using Optuna here.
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
# Categorical
#
# Crop is NOT included.
# Season is NOT included.
# District IS retained.
# ------------------------------------------------

categorical_features = [

    "district"

]


# ------------------------------------------------
# Numerical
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
print("LOADING SIX-CROP DATASET")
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
print("=" * 80)
print("BASIC CLEANING")
print("=" * 80)


# ------------------------------------------------
# Remove completely empty rows
# ------------------------------------------------

df = df.dropna(
    how="all"
).copy()


# ------------------------------------------------
# Extract numerical year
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
# Convert target to numeric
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
# Remove negative yields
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
# Replace infinities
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
# Clean string columns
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
        "The following required columns are missing:\n"
        +
        "\n".join(
            missing_columns
        )
    )


# ================================================================
# 8. CHECK SIX CROPS
# ================================================================

print()
print("=" * 80)
print("SIX-CROP AVAILABILITY")
print("=" * 80)


crop_counts = (
    df["crop"]
    .value_counts()
)


for crop in SIX_CROPS:

    total_rows = int(
        crop_counts.get(
            crop,
            0
        )
    )

    print(
        f"{crop:<25} "
        f"{total_rows:>5} total rows"
    )


# ================================================================
# 9. GLOBAL TRAIN / TEST SPLIT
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
print("=" * 80)
print("GLOBAL TEMPORAL SPLIT")
print("=" * 80)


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
# 10. PREPROCESSOR
# ================================================================

def create_preprocessor():

    # ------------------------------------------------------------
    # Categorical pipeline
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
    # Numerical pipeline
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
    # Combined preprocessor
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

    # District
    if feature_name.startswith(
        "categorical__district_"
    ):

        return "District"


    # Year
    if feature_name.startswith(
        "numerical__year_model"
    ):

        return "Year"


    # Sentinel-2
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


    # Sentinel-1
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


    # Weather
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


    # Soil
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
# 12. SAFE FILE NAME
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
# 13. STORAGE
# ================================================================

all_metrics = []

all_predictions = []

all_feature_importance = []

all_family_importance = []

trained_models = {}


# ================================================================
# 14. TRAIN SIX MODELS
# ================================================================

for crop_name in SIX_CROPS:


    print()
    print()
    print("#" * 80)
    print(
        f"CROP MODEL: {crop_name}"
    )
    print("#" * 80)


    # ------------------------------------------------------------
    # Crop-specific train/test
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
    # Data checks
    # ------------------------------------------------------------

    if train_count < MIN_TRAIN_ROWS:

        print(
            f"SKIPPED — training rows "
            f"< {MIN_TRAIN_ROWS}"
        )

        all_metrics.append({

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
            f"SKIPPED — testing rows "
            f"< {MIN_TEST_ROWS}"
        )

        all_metrics.append({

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


    # ============================================================
    # CREATE X / y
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
    # TARGET TRANSFORMATION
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
    # PREPROCESSOR
    # ============================================================

    preprocessor = (
        create_preprocessor()
    )


    # ============================================================
    # MODEL
    # ============================================================

    model = ExtraTreesRegressor(
        **EXTRA_TREES_PARAMS
    )


    # ============================================================
    # COMPLETE PIPELINE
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

    print()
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
    # TEST PREDICTIONS
    # ============================================================

    predicted_model_scale = (
        pipeline.predict(
            X_test
        )
    )


    if USE_LOG_TARGET:

        predictions = (
            np.expm1(
                predicted_model_scale
            )
        )

    else:

        predictions = (
            predicted_model_scale
        )


    # Prevent negative yields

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
    # PRINT RESULTS
    # ============================================================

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


    # ============================================================
    # STORE METRICS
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
            r2

    })


    # ============================================================
    # PREDICTION TABLE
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
    # FEATURE-FAMILY IMPORTANCE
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
    # SAVE INDIVIDUAL MODEL
    # ============================================================

    filename = (

        safe_filename(
            crop_name
        )

        +

        "_ExtraTrees.pkl"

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
# 15. COMBINE RESULTS
# ================================================================

print()
print()
print("=" * 80)
print("COMBINING SIX-CROP RESULTS")
print("=" * 80)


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


feature_importance_df = (

    pd.concat(

        all_feature_importance,

        ignore_index=True

    )

    if all_feature_importance

    else pd.DataFrame()

)


family_importance_df = (

    pd.concat(

        all_family_importance,

        ignore_index=True

    )

    if all_family_importance

    else pd.DataFrame()

)


# ================================================================
# 16. TRAINED CROPS ONLY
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
# 17. CROP RESULTS
# ================================================================

print()
print("=" * 80)
print("SIX-CROP RESULTS")
print("=" * 80)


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


    print(

        trained_metrics[
            [
                "crop",
                "train_rows",
                "test_rows",
                "MAE_t_ha",
                "RMSE_t_ha",
                "R2"
            ]
        ]

        .to_string(
            index=False
        )

    )


# ================================================================
# 18. MACRO METRICS
# ================================================================

if not trained_metrics.empty:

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

else:

    macro_mae = np.nan
    macro_rmse = np.nan
    macro_r2 = np.nan
    median_r2 = np.nan


print()
print("=" * 80)
print("MACRO / MEDIAN PERFORMANCE")
print("=" * 80)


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
# 19. POOLED PERFORMANCE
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


    pooled_mae = (
        mean_absolute_error(
            pooled_actual,
            pooled_predicted
        )
    )


    pooled_rmse = np.sqrt(

        mean_squared_error(
            pooled_actual,
            pooled_predicted
        )

    )


    pooled_r2 = (
        r2_score(
            pooled_actual,
            pooled_predicted
        )
    )

else:

    pooled_mae = np.nan
    pooled_rmse = np.nan
    pooled_r2 = np.nan


print()
print("=" * 80)
print("POOLED SIX-CROP PERFORMANCE")
print("=" * 80)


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
# 20. AVERAGE FEATURE-FAMILY IMPORTANCE
# ================================================================

if not family_importance_df.empty:

    average_family = (

        family_importance_df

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

else:

    average_family = (
        pd.DataFrame()
    )


print()
print("=" * 80)
print("AVERAGE FEATURE-FAMILY IMPORTANCE")
print("=" * 80)


if not average_family.empty:

    print(
        average_family.to_string(
            index=False
        )
    )


# ================================================================
# 21. SAVE RESULTS
# ================================================================

print()
print("=" * 80)
print("SAVING OUTPUTS")
print("=" * 80)


metrics_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "six_crop_metrics.csv"
    ),

    index=False

)


if not predictions_df.empty:

    predictions_df.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "six_crop_predictions.csv"
        ),

        index=False

    )


if not feature_importance_df.empty:

    feature_importance_df.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "six_crop_feature_importance.csv"
        ),

        index=False

    )


if not family_importance_df.empty:

    family_importance_df.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "six_crop_feature_family_importance.csv"
        ),

        index=False

    )


if not average_family.empty:

    average_family.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "six_crop_average_family_importance.csv"
        ),

        index=False

    )


# ================================================================
# 22. OVERALL SUMMARY FILE
# ================================================================

summary_df = pd.DataFrame({

    "metric": [

        "number_of_crops",

        "macro_MAE_t_ha",

        "macro_RMSE_t_ha",

        "macro_R2",

        "median_crop_R2",

        "pooled_MAE_t_ha",

        "pooled_RMSE_t_ha",

        "pooled_R2"

    ],

    "value": [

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


summary_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "six_crop_summary.csv"
    ),

    index=False

)


# ================================================================
# 23. SAVE SETTINGS
# ================================================================

settings = {

    "dataset":
        DATASET_PATH,

    "crops":
        SIX_CROPS,

    "train_years":
        TRAIN_YEARS,

    "test_years":
        TEST_YEARS,

    "use_log_target":
        USE_LOG_TARGET,

    "model":
        "ExtraTreesRegressor",

    "model_parameters":
        EXTRA_TREES_PARAMS,

    "categorical_features":
        categorical_features,

    "numerical_features":
        numerical_features

}


with open(

    os.path.join(
        OUTPUT_DIR,
        "six_crop_settings.pkl"
    ),

    "wb"

) as f:

    pickle.dump(
        settings,
        f
    )


# ================================================================
# 24. FINAL
# ================================================================

print()
print("=" * 80)
print("SIX-CROP EXPERIMENT COMPLETE")
print("=" * 80)


print()
print(
    "Crops:"
)


for crop in SIX_CROPS:

    print(
        f"  - {crop}"
    )


print()
print(
    "Training: 2016–2023"
)


print(
    "Testing : 2024"
)


print(
    f"Models successfully trained: "
    f"{len(trained_models)}"
)


print()
print(
    f"Output folder:"
)


print(
    os.path.abspath(
        OUTPUT_DIR
    )
)


print()
print("=" * 80)