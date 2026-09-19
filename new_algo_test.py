# ================================================================
# MAJOR CROP-SPECIFIC EXTRA TREES + OPTUNA
#
# APPROACH:
#   One model per major crop
#
# FEATURES:
#   district
#   year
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
# OPTUNA VALIDATION:
#   Fold 1: 2016-2019 -> 2020
#   Fold 2: 2016-2020 -> 2021
#   Fold 3: 2016-2021 -> 2022
#
# FINAL TEST:
#   2023-2024
#
# IMPORTANT:
#   2023-2024 is NEVER used by Optuna.
#
# ================================================================


import os
import re
import pickle
import warnings

import numpy as np
import pandas as pd
import optuna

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

# Your current dataset path
DATASET_PATH = (
    "punjab_model1_master_with_s1_weather_soil.csv"
)


# Output folder
OUTPUT_DIR = "major_crop_extratrees_optuna"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ------------------------------------------------
# Target transformation
# ------------------------------------------------

USE_LOG_TARGET = True


# ------------------------------------------------
# Final train/test
# ------------------------------------------------

TRAIN_YEARS = list(
    range(2016, 2023)
)

TEST_YEARS = [
    2023,
    2024
]


# ------------------------------------------------
# Optuna settings
# ------------------------------------------------

N_TRIALS_PER_CROP = 40

OPTUNA_SEED = 42


# ------------------------------------------------
# Minimum data requirements
# ------------------------------------------------

MIN_TRAIN_ROWS = 50
MIN_TEST_ROWS = 10

MIN_FOLD_TRAIN_ROWS = 15
MIN_FOLD_VALIDATION_ROWS = 5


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
# 2. TIME-BASED OPTUNA FOLDS
# ================================================================

CV_FOLDS = [

    (
        [2016, 2017, 2018, 2019],
        [2020]
    ),

    (
        [2016, 2017, 2018, 2019, 2020],
        [2021]
    ),

    (
        [2016, 2017, 2018, 2019, 2020, 2021],
        [2022]
    )

]


# ================================================================
# 3. FEATURES
# ================================================================

# Crop-specific model:
# crop itself is removed.
#
# Season is also removed because each crop-specific model already
# represents a single crop and season is generally constant.

categorical_features = [

    "district"

]


numerical_features = [

    # ------------------------------------------------
    # Time
    # ------------------------------------------------

    "year_model",

    # ------------------------------------------------
    # Sentinel-2
    # ------------------------------------------------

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

    # ------------------------------------------------
    # Sentinel-1
    # ------------------------------------------------

    "VV_mean",
    "VV_max",

    "VH_mean",
    "VH_max",

    "VV_VH_mean",
    "VV_VH_max",

    # ------------------------------------------------
    # Weather
    # ------------------------------------------------

    "rainfall_total_mm",

    "mean_temperature_C",

    "minimum_temperature_C",

    "maximum_temperature_C",

    "relative_humidity_mean",

    "solar_radiation_MJ_m2",

    # ------------------------------------------------
    # Soil
    # ------------------------------------------------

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

print("=" * 80)
print("LOADING DATASET")
print("=" * 80)


if not os.path.exists(DATASET_PATH):

    raise FileNotFoundError(
        f"Dataset not found:\n"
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
print("=" * 80)
print("BASIC CLEANING")
print("=" * 80)


df = df.dropna(
    how="all"
).copy()


# ------------------------------------------------
# Year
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
# Remove negative targets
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
# Replace infinity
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
# 6. REQUIRED COLUMN CHECK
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
# 7. GLOBAL TEMPORAL SPLIT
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
# 8. PREPROCESSOR CREATOR
# ================================================================

def create_preprocessor():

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
# 9. FEATURE FAMILY CLASSIFIER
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
# 10. SAFE FILE NAME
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
# 11. OPTUNA OBJECTIVE FACTORY
# ================================================================

def create_objective(
    crop_train,
    crop_name
):

    """
    Create an Optuna objective specifically for one crop.

    Important:
    2023-2024 are NOT included here.

    Optuna sees only 2016-2022.
    """


    def objective(
        trial
    ):

        # --------------------------------------------------------
        # Hyperparameter search space
        # --------------------------------------------------------

        n_estimators = trial.suggest_int(

            "n_estimators",

            200,

            1000,

            step=100

        )


        max_depth = trial.suggest_int(

            "max_depth",

            4,

            30

        )


        min_samples_split = (
            trial.suggest_int(

                "min_samples_split",

                2,

                15

            )
        )


        min_samples_leaf = (
            trial.suggest_int(

                "min_samples_leaf",

                1,

                8

            )
        )


        max_features = (
            trial.suggest_float(

                "max_features",

                0.3,

                1.0

            )
        )


        bootstrap = (
            trial.suggest_categorical(

                "bootstrap",

                [
                    False,
                    True
                ]

            )
        )


        # max_samples only makes sense when bootstrap=True.
        if bootstrap:

            max_samples = (
                trial.suggest_float(

                    "max_samples",

                    0.6,

                    1.0

                )
            )

        else:

            max_samples = None


        # --------------------------------------------------------
        # Hyperparameters
        # --------------------------------------------------------

        params = {

            "n_estimators":
                n_estimators,

            "max_depth":
                max_depth,

            "min_samples_split":
                min_samples_split,

            "min_samples_leaf":
                min_samples_leaf,

            "max_features":
                max_features,

            "bootstrap":
                bootstrap,

            "random_state":
                42,

            "n_jobs":
                -1

        }


        if max_samples is not None:

            params[
                "max_samples"
            ] = max_samples


        fold_scores = []


        # ========================================================
        # TIME-BASED VALIDATION
        # ========================================================

        for fold_number, (
            fold_train_years,
            fold_validation_years
        ) in enumerate(

            CV_FOLDS,

            start=1

        ):


            # ----------------------------------------------------
            # Fold train
            # ----------------------------------------------------

            fold_train = crop_train[

                crop_train[
                    "year_model"
                ]
                .isin(
                    fold_train_years
                )

            ].copy()


            # ----------------------------------------------------
            # Fold validation
            # ----------------------------------------------------

            fold_validation = (
                crop_train[

                    crop_train[
                        "year_model"
                    ]
                    .isin(
                        fold_validation_years
                    )

                ]
                .copy()
            )


            # ----------------------------------------------------
            # Check fold size
            # ----------------------------------------------------

            if (

                len(fold_train)
                <
                MIN_FOLD_TRAIN_ROWS

                or

                len(fold_validation)
                <
                MIN_FOLD_VALIDATION_ROWS

            ):

                # Return a poor score rather than crashing.
                return -999.0


            # ----------------------------------------------------
            # X
            # ----------------------------------------------------

            X_fold_train = (
                fold_train[
                    ALL_FEATURES
                ].copy()
            )


            X_fold_validation = (
                fold_validation[
                    ALL_FEATURES
                ].copy()
            )


            # ----------------------------------------------------
            # y
            # ----------------------------------------------------

            y_fold_train_raw = (
                fold_train[
                    "yield_t_ha"
                ]
                .astype(float)
                .values
            )


            y_fold_validation_raw = (
                fold_validation[
                    "yield_t_ha"
                ]
                .astype(float)
                .values
            )


            # ----------------------------------------------------
            # Log target
            # ----------------------------------------------------

            if USE_LOG_TARGET:

                y_fold_train = np.log1p(
                    y_fold_train_raw
                )

            else:

                y_fold_train = (
                    y_fold_train_raw
                )


            # ----------------------------------------------------
            # New preprocessor EVERY fold
            #
            # This prevents preprocessing leakage.
            # ----------------------------------------------------

            preprocessor = (
                create_preprocessor()
            )


            # ----------------------------------------------------
            # Extra Trees
            # ----------------------------------------------------

            model = ExtraTreesRegressor(
                **params
            )


            # ----------------------------------------------------
            # Pipeline
            # ----------------------------------------------------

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


            # ----------------------------------------------------
            # Fit
            # ----------------------------------------------------

            pipeline.fit(

                X_fold_train,

                y_fold_train

            )


            # ----------------------------------------------------
            # Predict
            # ----------------------------------------------------

            fold_prediction_model = (
                pipeline.predict(
                    X_fold_validation
                )
            )


            # ----------------------------------------------------
            # Return to original t/ha
            # ----------------------------------------------------

            if USE_LOG_TARGET:

                fold_prediction = np.expm1(
                    fold_prediction_model
                )

            else:

                fold_prediction = (
                    fold_prediction_model
                )


            fold_prediction = np.maximum(
                fold_prediction,
                0
            )


            # ----------------------------------------------------
            # Fold R²
            # ----------------------------------------------------

            fold_r2 = r2_score(

                y_fold_validation_raw,

                fold_prediction

            )


            fold_scores.append(
                fold_r2
            )


            # ----------------------------------------------------
            # Report intermediate result
            # ----------------------------------------------------

            trial.report(

                fold_r2,

                step=fold_number

            )


            # ----------------------------------------------------
            # Pruning
            # ----------------------------------------------------

            if trial.should_prune():

                raise optuna.TrialPruned()


        # ========================================================
        # Mean validation R²
        # ========================================================

        mean_r2 = float(
            np.mean(
                fold_scores
            )
        )


        # Save fold scores as trial attributes
        for i, score in enumerate(
            fold_scores,
            start=1
        ):

            trial.set_user_attr(
                f"fold_{i}_r2",
                float(score)
            )


        trial.set_user_attr(
            "crop",
            crop_name
        )


        return mean_r2


    return objective


# ================================================================
# 12. STORAGE
# ================================================================

all_optuna_results = []
all_final_metrics = []
all_feature_importance = []
all_family_importance = []
all_predictions = []

trained_models = {}


# ================================================================
# 13. MAIN CROP LOOP
# ================================================================

for crop_name in MAJOR_CROPS:


    print()
    print()
    print("#" * 80)
    print(
        f"CROP: {crop_name}"
    )
    print("#" * 80)


    # ------------------------------------------------------------
    # Crop-specific train/test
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


    # ------------------------------------------------------------
    # Minimum sample checks
    # ------------------------------------------------------------

    if train_count < MIN_TRAIN_ROWS:

        print(
            "SKIPPED — training set too small."
        )

        all_final_metrics.append({

            "crop":
                crop_name,

            "status":
                "SKIPPED_TRAIN_TOO_SMALL",

            "train_rows":
                train_count,

            "test_rows":
                test_count,

            "best_cv_R2":
                np.nan,

            "test_MAE_t_ha":
                np.nan,

            "test_RMSE_t_ha":
                np.nan,

            "test_R2":
                np.nan

        })

        continue


    if test_count < MIN_TEST_ROWS:

        print(
            "SKIPPED — test set too small."
        )

        all_final_metrics.append({

            "crop":
                crop_name,

            "status":
                "SKIPPED_TEST_TOO_SMALL",

            "train_rows":
                train_count,

            "test_rows":
                test_count,

            "best_cv_R2":
                np.nan,

            "test_MAE_t_ha":
                np.nan,

            "test_RMSE_t_ha":
                np.nan,

            "test_R2":
                np.nan

        })

        continue


    # ------------------------------------------------------------
    # Check CV folds for this crop
    # ------------------------------------------------------------

    invalid_fold = False


    for (
        fold_train_years,
        fold_validation_years
    ) in CV_FOLDS:


        fold_train_count = len(

            crop_train[
                crop_train[
                    "year_model"
                ]
                .isin(
                    fold_train_years
                )
            ]

        )


        fold_validation_count = len(

            crop_train[
                crop_train[
                    "year_model"
                ]
                .isin(
                    fold_validation_years
                )
            ]

        )


        if (

            fold_train_count
            <
            MIN_FOLD_TRAIN_ROWS

            or

            fold_validation_count
            <
            MIN_FOLD_VALIDATION_ROWS

        ):

            invalid_fold = True

            break


    if invalid_fold:

        print(
            "SKIPPED — insufficient data "
            "for time-based CV folds."
        )

        all_final_metrics.append({

            "crop":
                crop_name,

            "status":
                "SKIPPED_CV_TOO_SMALL",

            "train_rows":
                train_count,

            "test_rows":
                test_count,

            "best_cv_R2":
                np.nan,

            "test_MAE_t_ha":
                np.nan,

            "test_RMSE_t_ha":
                np.nan,

            "test_R2":
                np.nan

        })

        continue


    # ============================================================
    # 14. CREATE OPTUNA STUDY
    # ============================================================

    print()
    print(
        f"Starting Optuna for {crop_name}"
    )


    study = optuna.create_study(

        direction=
        "maximize",

        sampler=
        optuna.samplers.TPESampler(

            seed=
            OPTUNA_SEED

        ),

        pruner=
        optuna.pruners.MedianPruner(

            n_startup_trials=
            10,

            n_warmup_steps=
            1

        )

    )


    # ============================================================
    # 15. OPTIMIZE
    # ============================================================

    objective = create_objective(

        crop_train,

        crop_name

    )


    study.optimize(

        objective,

        n_trials=
        N_TRIALS_PER_CROP,

        show_progress_bar=True

    )


    # ============================================================
    # 16. BEST RESULT
    # ============================================================

    print()
    print(
        f"BEST OPTUNA RESULT — "
        f"{crop_name}"
    )


    print(
        f"Best mean CV R²: "
        f"{study.best_value:.6f}"
    )


    print()
    print(
        "Best parameters:"
    )


    for key, value in (
        study.best_params.items()
    ):

        print(
            f"  {key}: {value}"
        )


    # ------------------------------------------------------------
    # Save Optuna trials
    # ------------------------------------------------------------

    crop_trials = (
        study
        .trials_dataframe()
        .copy()
    )


    crop_trials[
        "crop"
    ] = crop_name


    crop_trials.to_csv(

        os.path.join(

            OUTPUT_DIR,

            (
                safe_filename(
                    crop_name
                )
                +
                "_optuna_trials.csv"
            )

        ),

        index=False

    )


    # ------------------------------------------------------------
    # Store best params
    # ------------------------------------------------------------

    best_params_record = {

        "crop":
            crop_name,

        "best_cv_R2":
            study.best_value

    }


    best_params_record.update(
        study.best_params
    )


    all_optuna_results.append(
        best_params_record
    )


    # ============================================================
    # 17. FINAL MODEL
    # ============================================================
    #
    # IMPORTANT:
    #
    # Now use the best parameters and train on ALL 2016–2022
    # observations for this crop.
    #
    # 2023–2024 is still untouched.
    # ============================================================

    print()
    print(
        f"Training final "
        f"{crop_name} model..."
    )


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


    if USE_LOG_TARGET:

        y_crop_train = np.log1p(
            y_crop_train_raw
        )

    else:

        y_crop_train = (
            y_crop_train_raw
        )


    # ------------------------------------------------------------
    # Final preprocessor
    # ------------------------------------------------------------

    final_preprocessor = (
        create_preprocessor()
    )


    # ------------------------------------------------------------
    # Final model
    # ------------------------------------------------------------

    final_model = ExtraTreesRegressor(

        **study.best_params,

        random_state=42,

        n_jobs=-1

    )


    # ------------------------------------------------------------
    # Final pipeline
    # ------------------------------------------------------------

    final_pipeline = Pipeline(

        steps=[

            (
                "preprocessor",
                final_preprocessor
            ),

            (
                "model",
                final_model
            )

        ]

    )


    # ------------------------------------------------------------
    # Train final model
    # ------------------------------------------------------------

    final_pipeline.fit(

        X_crop_train,

        y_crop_train

    )


    # ============================================================
    # 18. FINAL TEST
    # ============================================================

    test_prediction_model = (
        final_pipeline.predict(
            X_crop_test
        )
    )


    if USE_LOG_TARGET:

        test_prediction = np.expm1(
            test_prediction_model
        )

    else:

        test_prediction = (
            test_prediction_model
        )


    test_prediction = np.maximum(
        test_prediction,
        0
    )


    # ------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------

    test_mae = (
        mean_absolute_error(

            y_crop_test_raw,

            test_prediction

        )
    )


    test_rmse = np.sqrt(

        mean_squared_error(

            y_crop_test_raw,

            test_prediction

        )

    )


    test_r2 = (
        r2_score(

            y_crop_test_raw,

            test_prediction

        )
    )


    print()
    print(
        "FINAL TEST RESULTS"
    )


    print(
        f"Best CV R² : "
        f"{study.best_value:.4f}"
    )


    print(
        f"Test MAE   : "
        f"{test_mae:.4f} t/ha"
    )


    print(
        f"Test RMSE  : "
        f"{test_rmse:.4f} t/ha"
    )


    print(
        f"Test R²    : "
        f"{test_r2:.4f}"
    )


    # ============================================================
    # 19. SAVE FINAL METRICS
    # ============================================================

    all_final_metrics.append({

        "crop":
            crop_name,

        "status":
            "TRAINED",

        "train_rows":
            train_count,

        "test_rows":
            test_count,

        "best_cv_R2":
            study.best_value,

        "test_MAE_t_ha":
            test_mae,

        "test_RMSE_t_ha":
            test_rmse,

        "test_R2":
            test_r2

    })


    # ============================================================
    # 20. PREDICTIONS
    # ============================================================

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
    ] = test_prediction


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
        crop_predictions
        .rename(

            columns={

                "yield_t_ha":
                    "Actual_Yield_t_ha"

            }

        )
    )


    crop_predictions[
        "model"
    ] = "ExtraTrees_Optuna"


    all_predictions.append(
        crop_predictions
    )


    # ============================================================
    # 21. FEATURE IMPORTANCE
    # ============================================================

    feature_names = (

        final_pipeline

        .named_steps[
            "preprocessor"
        ]

        .get_feature_names_out()

    )


    importances = (

        final_pipeline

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
    # 22. FEATURE-FAMILY IMPORTANCE
    # ============================================================

    family_importance = (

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
        family_importance
    )


    print()
    print(
        "FEATURE FAMILY IMPORTANCE"
    )


    print(
        family_importance.to_string(
            index=False
        )
    )


    # ============================================================
    # 23. SAVE MODEL
    # ============================================================

    model_filename = (

        safe_filename(
            crop_name
        )

        +
        "_ExtraTrees_Optuna.pkl"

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
            final_pipeline,
            f
        )


    print()
    print(
        f"Final model saved: "
        f"{model_path}"
    )


# ================================================================
# 24. COMBINE RESULTS
# ================================================================

print()
print()
print(
    "=" * 80
)

print(
    "COMBINING OPTUNA RESULTS"
)

print(
    "=" * 80
)


optuna_results_df = (
    pd.DataFrame(
        all_optuna_results
    )
)


final_metrics_df = (
    pd.DataFrame(
        all_final_metrics
    )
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
# 25. TRAINED CROPS ONLY
# ================================================================

trained_metrics = (
    final_metrics_df[
        final_metrics_df[
            "status"
        ]
        ==
        "TRAINED"
    ]
    .copy()
)


print()
print(
    "TRAINED CROP RESULTS"
)


print(
    trained_metrics
    .sort_values(
        "test_R2",
        ascending=False
    )
    .to_string(
        index=False
    )
)


# ================================================================
# 26. POOLED TEST PERFORMANCE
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


# ================================================================
# 27. MACRO / MEDIAN CROP PERFORMANCE
# ================================================================

if not trained_metrics.empty:

    macro_mae = (
        trained_metrics[
            "test_MAE_t_ha"
        ]
        .mean()
    )


    macro_rmse = (
        trained_metrics[
            "test_RMSE_t_ha"
        ]
        .mean()
    )


    macro_r2 = (
        trained_metrics[
            "test_R2"
        ]
        .mean()
    )


    median_r2 = (
        trained_metrics[
            "test_R2"
        ]
        .median()
    )

else:

    macro_mae = np.nan
    macro_rmse = np.nan
    macro_r2 = np.nan
    median_r2 = np.nan


# ================================================================
# 28. PRINT FINAL SUMMARY
# ================================================================

print()
print(
    "=" * 80
)

print(
    "FINAL OPTUNA EXTRA TREES SUMMARY"
)

print(
    "=" * 80
)


print(
    f"Pooled MAE          : "
    f"{pooled_mae:.4f} t/ha"
)


print(
    f"Pooled RMSE         : "
    f"{pooled_rmse:.4f} t/ha"
)


print(
    f"Pooled R²           : "
    f"{pooled_r2:.4f}"
)


print()
print(
    f"Macro-average MAE   : "
    f"{macro_mae:.4f} t/ha"
)


print(
    f"Macro-average RMSE  : "
    f"{macro_rmse:.4f} t/ha"
)


print(
    f"Macro-average R²    : "
    f"{macro_r2:.4f}"
)


print(
    f"Median crop R²      : "
    f"{median_r2:.4f}"
)


# ================================================================
# 29. AVERAGE FEATURE-FAMILY IMPORTANCE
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
# 30. SAVE OUTPUTS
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


optuna_results_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "best_optuna_parameters.csv"
    ),

    index=False

)


final_metrics_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "final_crop_metrics.csv"
    ),

    index=False

)


if not predictions_df.empty:

    predictions_df.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "final_predictions.csv"
        ),

        index=False

    )


if not importance_df.empty:

    importance_df.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "final_feature_importance.csv"
        ),

        index=False

    )


if not family_df.empty:

    family_df.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "final_feature_family_importance.csv"
        ),

        index=False

    )


if not average_family.empty:

    average_family.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "average_feature_family_importance.csv"
        ),

        index=False

    )


summary_df = pd.DataFrame({

    "metric": [

        "pooled_MAE_t_ha",
        "pooled_RMSE_t_ha",
        "pooled_R2",
        "macro_average_MAE_t_ha",
        "macro_average_RMSE_t_ha",
        "macro_average_R2",
        "median_crop_R2"

    ],

    "value": [

        pooled_mae,
        pooled_rmse,
        pooled_r2,
        macro_mae,
        macro_rmse,
        macro_r2,
        median_r2

    ]

})


summary_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "overall_summary.csv"
    ),

    index=False

)


# ================================================================
# 31. SAVE EXPERIMENT SETTINGS
# ================================================================

settings = {

    "dataset":
        DATASET_PATH,

    "train_years":
        TRAIN_YEARS,

    "test_years":
        TEST_YEARS,

    "cv_folds":
        CV_FOLDS,

    "use_log_target":
        USE_LOG_TARGET,

    "n_trials_per_crop":
        N_TRIALS_PER_CROP,

    "min_train_rows":
        MIN_TRAIN_ROWS,

    "min_test_rows":
        MIN_TEST_ROWS,

    "major_crops":
        MAJOR_CROPS,

    "categorical_features":
        categorical_features,

    "numerical_features":
        numerical_features

}


with open(

    os.path.join(
        OUTPUT_DIR,
        "experiment_settings.pkl"
    ),

    "wb"

) as f:

    pickle.dump(
        settings,
        f
    )


# ================================================================
# 32. END
# ================================================================

print()
print(
    "=" * 80
)

print(
    "OPTUNA EXTRA TREES EXPERIMENT COMPLETE"
)

print(
    "=" * 80
)


print()
print(
    f"Trained crop models: "
    f"{len(trained_metrics)}"
)


print()
print(
    "Results directory:"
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
    "Optuna used only 2016-2022."
)


print(
    "2023-2024 was used only for final testing."
)


print(
    "Crop and season were not model features."
)


print(
    "District was retained."
)


print()
print(
    "=" * 80
)