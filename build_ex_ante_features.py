"""
===================================================================
BUILD EX-ANTE LAGGED VEGETATIVE & SOIL MEMORY FEATURE DATASET
===================================================================

Transforms raw historical observations into causal, decision-time features:
- Multi-scale lagged remote sensing (lag1, lag2, 3-year rolling average, delta)
- Static soil physics and chemistry
- Historical seasonal climatology weather profiles
- Generates:
  1. punjab_master_ex_ante_lagged.csv (2017-2024 historical training/test set)
  2. punjab_ex_ante_2025_input.csv (2025 pre-season feature input for inference)
===================================================================
"""

import os
import re
import numpy as np
import pandas as pd

RAW_DATASET_PATH = "punjab_model1_master_with_s1_weather_soil.csv"
OUTPUT_TRAIN_TEST_PATH = "punjab_master_ex_ante_lagged.csv"
OUTPUT_2025_INPUT_PATH = "punjab_ex_ante_2025_input.csv"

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

def extract_year(value):
    try:
        return int(str(value).split("-")[0])
    except (ValueError, IndexError):
        return np.nan

def build_features():
    print(f"[*] Loading raw dataset from: {RAW_DATASET_PATH}")
    df = pd.read_csv(RAW_DATASET_PATH)
    
    # 1. Parse year
    df["year_model"] = df["year"].apply(extract_year)
    df = df.dropna(subset=["year_model", "district", "crop"]).copy()
    df["year_model"] = df["year_model"].astype(int)
    
    # Sort chronologically
    df = df.sort_values(by=["district", "crop", "year_model"]).reset_index(drop=True)
    
    # 2. Compute historical district-crop climatology baselines
    climatology = (
        df.groupby(["district", "crop"])[WEATHER_FEATURES]
        .transform("mean")
        .rename(columns={col: f"{col}_hist_mean" for col in WEATHER_FEATURES})
    )
    df = pd.concat([df, climatology], axis=1)
    
    # 3. Generate lagged features for each (district, crop) group
    lagged_rows = []
    
    grouped = df.groupby(["district", "crop"])
    print(f"[*] Processing {len(grouped)} district-crop combinations...")
    
    for (district, crop), group in grouped:
        group = group.sort_values("year_model").copy()
        
        # Lag 1 and Lag 2 for RS features
        for feat in RS_FEATURES:
            group[f"{feat}_lag1"] = group[feat].shift(1)
            group[f"{feat}_lag2"] = group[feat].shift(2)
            
            # Rolling 3-year historical average (computed strictly from past lag1, lag2, lag3)
            group[f"{feat}_3yr_mean"] = (
                group[feat]
                .shift(1)
                .rolling(window=3, min_periods=1)
                .mean()
            )
            
            # 1-year momentum / delta trend
            group[f"{feat}_delta_1yr"] = group[f"{feat}_lag1"] - group[f"{feat}_lag2"]
            
        # Lag 1 for weather features (previous year's weather context)
        for feat in WEATHER_FEATURES:
            group[f"{feat}_lag1"] = group[feat].shift(1)
            
        lagged_rows.append(group)
        
    df_lagged = pd.concat(lagged_rows, axis=0).reset_index(drop=True)
    
    # Drop year 2016 from training set as it has no prior lag1
    df_train_test = df_lagged[df_lagged["year_model"] >= 2017].copy()
    
    # Fill any remaining NaN in lag2/delta with lag1/0 for earliest available years
    for feat in RS_FEATURES:
        df_train_test[f"{feat}_lag2"] = df_train_test[f"{feat}_lag2"].fillna(df_train_test[f"{feat}_lag1"])
        df_train_test[f"{feat}_delta_1yr"] = df_train_test[f"{feat}_delta_1yr"].fillna(0.0)
        
    df_train_test.to_csv(OUTPUT_TRAIN_TEST_PATH, index=False)
    print(f"[OK] Ex-ante training/testing dataset saved to: {OUTPUT_TRAIN_TEST_PATH} ({len(df_train_test)} rows)")
    
    # ===================================================================
    # 4. Construct 2025 Pre-Season Inference Feature Table
    # ===================================================================
    print("\n[*] Constructing 2025 pre-season decision-time feature table...")
    
    # For 2025:
    # - lag1 comes from year 2024
    # - lag2 comes from year 2023
    # - 3yr_mean comes from rolling average of (2024, 2023, 2022)
    # - Soil comes from latest static soil profile
    # - Weather comes from historical climatology baseline
    
    rows_2025 = []
    
    for (district, crop), group in df.groupby(["district", "crop"]):
        group = group.sort_values("year_model")
        
        row_2024 = group[group["year_model"] == 2024]
        row_2023 = group[group["year_model"] == 2023]
        
        if len(row_2024) == 0:
            # Fallback to latest available year if 2024 is missing
            row_2024 = group.iloc[[-1]]
            
        row_2024_data = row_2024.iloc[0]
        row_2023_data = row_2023.iloc[0] if len(row_2023) > 0 else row_2024_data
        
        past_3_years = group[group["year_model"].isin([2022, 2023, 2024])]
        
        new_row = {
            "district": district,
            "crop": crop,
            "season_group": row_2024_data.get("season_group", "Unknown"),
            "year": "2025-26",
            "year_model": 2025,
        }
        
        # Soil physics and chemistry
        for feat in SOIL_FEATURES:
            new_row[feat] = row_2024_data[feat]
            
        # Climatology weather
        for feat in WEATHER_FEATURES:
            new_row[f"{feat}_hist_mean"] = group[feat].mean()
            new_row[f"{feat}_lag1"] = row_2024_data[feat]
            
        # RS Lagged Features
        for feat in RS_FEATURES:
            val_lag1 = row_2024_data[feat]
            val_lag2 = row_2023_data[feat]
            val_3yr = past_3_years[feat].mean() if len(past_3_years) > 0 else val_lag1
            
            new_row[f"{feat}_lag1"] = val_lag1
            new_row[f"{feat}_lag2"] = val_lag2
            new_row[f"{feat}_3yr_mean"] = val_3yr
            new_row[f"{feat}_delta_1yr"] = val_lag1 - val_lag2
            
        rows_2025.append(new_row)
        
    df_2025 = pd.DataFrame(rows_2025)
    df_2025.to_csv(OUTPUT_2025_INPUT_PATH, index=False)
    print(f"[OK] 2025 input feature table saved to: {OUTPUT_2025_INPUT_PATH} ({len(df_2025)} district-crop combinations)")

if __name__ == "__main__":
    build_features()
