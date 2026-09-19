"""
===================================================================
TRAIN EX-ANTE CROP-SPECIFIC YIELD PREDICTION MODELS
===================================================================

Trains independent machine learning models per crop using ex-ante features:
- Multi-scale lagged remote sensing (lag1, lag2, 3-year rolling mean, delta)
- Invariant soil physics & chemistry (SOC, pH, Clay, Sand, Moisture)
- Seasonal climatology weather profile
- Evaluation on 2024 out-of-sample holdout
===================================================================
"""

import os
import re
import pickle
import warnings
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

DATASET_PATH = "punjab_master_ex_ante_lagged.csv"
OUTPUT_DIR = "ex_ante_crop_models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

USE_LOG_TARGET = True
TRAIN_YEARS = list(range(2017, 2024))
TEST_YEARS = [2024]
MIN_TRAIN_ROWS = 15
MIN_TEST_ROWS = 5

EXTRA_TREES_PARAMS = {
    "n_estimators": 500,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 0.8,
    "bootstrap": False,
    "random_state": 42,
    "n_jobs": -1
}

RS_FEATURES = [
    "NDVI_mean", "NDVI_max",
    "EVI_mean", "EVI_max",
    "NDRE_mean", "NDRE_max",
    "GNDVI_mean", "GNDVI_max",
    "NDWI_mean", "NDWI_max",
    "VV_mean", "VV_max",
    "VH_mean", "VH_max",
    "VV_VH_mean", "VV_VH_max"
]

WEATHER_FEATURES = [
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

def sanitize_filename(name: str) -> str:
    clean = name.replace("&", "and")
    clean = re.sub(r"[^\w\s]", "", clean)
    clean = re.sub(r"\s+", "_", clean.strip())
    if name == "Rapeseed & Mustard":
        return "Rapeseed_Mustard"
    if name == "Maize (Autumn)":
        return "Maize_Autumn"
    if name == "Maize (Spring)":
        return "Maize_Spring"
    return clean

def build_feature_list():
    categorical = ["district"]
    numerical = ["year_model"]
    
    # Lagged RS features
    for feat in RS_FEATURES:
        numerical.append(f"{feat}_lag1")
        numerical.append(f"{feat}_lag2")
        numerical.append(f"{feat}_3yr_mean")
        numerical.append(f"{feat}_delta_1yr")
        
    # Soil features
    for feat in SOIL_FEATURES:
        numerical.append(feat)
        
    # Weather features
    for feat in WEATHER_FEATURES:
        numerical.append(f"{feat}_hist_mean")
        numerical.append(f"{feat}_lag1")
        
    return categorical, numerical

def main():
    print(f"[*] Loading ex-ante dataset from: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)
    
    cat_feats, num_feats = build_feature_list()
    all_features = cat_feats + num_feats
    
    # Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_feats),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_feats)
        ],
        remainder="drop"
    )
    
    crops = df["crop"].value_counts().index.tolist()
    print(f"[*] Found {len(crops)} crops. Training ex-ante models...")
    
    metrics_list = []
    trained_crops = []
    
    for crop in crops:
        crop_df = df[df["crop"] == crop].copy()
        
        train_df = crop_df[crop_df["year_model"].isin(TRAIN_YEARS)]
        test_df = crop_df[crop_df["year_model"].isin(TEST_YEARS)]
        
        if len(train_df) < MIN_TRAIN_ROWS:
            continue
            
        X_train = train_df[all_features]
        y_train = np.log1p(train_df["yield_t_ha"]) if USE_LOG_TARGET else train_df["yield_t_ha"]
        
        # Pipeline
        model = ExtraTreesRegressor(**EXTRA_TREES_PARAMS)
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])
        
        pipeline.fit(X_train, y_train)
        
        # Save model
        sanitized_name = sanitize_filename(crop)
        model_filename = f"{sanitized_name}_ExtraTrees.pkl"
        model_filepath = os.path.join(OUTPUT_DIR, model_filename)
        
        with open(model_filepath, "wb") as f:
            pickle.dump(pipeline, f)
            
        trained_crops.append(crop)
        
        # Evaluate if test data exists
        if len(test_df) >= MIN_TEST_ROWS:
            X_test = test_df[all_features]
            y_test_raw = test_df["yield_t_ha"].values
            
            y_pred_log = pipeline.predict(X_test)
            y_pred_raw = np.expm1(y_pred_log) if USE_LOG_TARGET else y_pred_log
            y_pred_raw = np.maximum(y_pred_raw, 0.0)
            
            mae = mean_absolute_error(y_test_raw, y_pred_raw)
            rmse = np.sqrt(mean_squared_error(y_test_raw, y_pred_raw))
            r2 = r2_score(y_test_raw, y_pred_raw)
            mean_actual = np.mean(y_test_raw)
            mape = np.mean(np.abs(y_test_raw - y_pred_raw) / (y_test_raw + 1e-6)) * 100
            
            metrics_list.append({
                "crop": crop,
                "train_samples": len(train_df),
                "test_samples": len(test_df),
                "mean_actual_yield_t_ha": round(mean_actual, 3),
                "MAE_t_ha": round(mae, 4),
                "RMSE_t_ha": round(rmse, 4),
                "MAPE_pct": round(mape, 2),
                "R2_score": round(r2, 4),
                "model_file": model_filename
            })
            print(f"  [+] {crop:22s} | Train: {len(train_df):3d} | Test: {len(test_df):2d} | MAE: {mae:.4f} | R2: {r2:.4f}")
        else:
            print(f"  [+] {crop:22s} | Train: {len(train_df):3d} | (No 2024 test split)")
            
    # Save settings & metrics
    settings = {
        "categorical_features": cat_feats,
        "numerical_features": num_feats,
        "use_log_target": USE_LOG_TARGET,
        "train_years": TRAIN_YEARS,
        "test_years": TEST_YEARS,
        "trained_crops": trained_crops
    }
    with open(os.path.join(OUTPUT_DIR, "ex_ante_model_settings.pkl"), "wb") as f:
        pickle.dump(settings, f)
        
    metrics_df = pd.DataFrame(metrics_list)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "model_metrics_2024_test.csv"), index=False)
    
    print("\n" + "=" * 80)
    print(f"[OK] Successfully trained {len(trained_crops)} crop models in '{OUTPUT_DIR}'")
    print("=" * 80)
    print("\n--- 2024 OUT-OF-SAMPLE TEST BENCHMARK ---")
    print(metrics_df.sort_values(by="train_samples", ascending=False).to_string(index=False))

if __name__ == "__main__":
    main()
