"""
Punjab Crop Model Evaluation Suite
==================================
Unified evaluation tool to evaluate saved crop models on customizable test years
and display ranked metrics (R2, MAE, RMSE, MAPE) for Top N crops or specific crops.

Usage Examples:
  # 1. Evaluate top 10 crops on 2024 test holdout:
  python evaluate.py --years 2024 --top 10

  # 2. Evaluate all crops on combined 2023 & 2024 holdout:
  python evaluate.py --years 2023 2024

  # 3. Evaluate a specific crop:
  python evaluate.py --crop Wheat --years 2024

  # 4. Evaluate specific saved model folder (e.g., six_crop_extratrees_models):
  python evaluate.py --years 2023 2024 --model_dir six_crop_extratrees_models --top 6
"""

import os
import re
import pickle
import warnings
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# File paths
DEFAULT_DATASET = "punjab_model1_master_with_s1_weather_soil.csv"
EX_ANTE_DATASET = "punjab_master_ex_ante_lagged.csv"


def sanitize_name(crop_name: str) -> str:
    """Normalize crop name to match model filename convention."""
    clean = crop_name.replace("&", "and")
    clean = re.sub(r"[^\w\s]", "", clean)
    clean = re.sub(r"\s+", "_", clean.strip())
    if crop_name == "Rapeseed & Mustard":
        return "Rapeseed_Mustard"
    if crop_name == "Maize (Autumn)":
        return "Maize_Autumn"
    if crop_name == "Maize (Spring)":
        return "Maize_Spring"
    return clean


def find_model_file(crop_name: str, model_dir: Path):
    """Finds the pickled model pipeline for a given crop."""
    sanitized = sanitize_name(crop_name)
    candidates = [
        model_dir / f"{sanitized}_ExtraTrees.pkl",
        model_dir / f"{sanitized}_xgboost.pkl",
        model_dir / f"{sanitized}.pkl"
    ]
    for cand in candidates:
        if cand.exists():
            return cand
            
    # Case-insensitive fallback search
    for file in model_dir.glob("*.pkl"):
        if sanitized.lower() in file.name.lower() and "settings" not in file.name.lower():
            return file
    return None


def run_evaluation(test_years, top_n=None, specific_crop=None, model_dir_name="ex_ante_crop_models"):
    """
    Evaluates crop models on specified test years and prints a ranked performance table.
    """
    model_dir = Path(model_dir_name)
    if not model_dir.exists():
        # Fallback to six_crop_extratrees_models if default not found
        model_dir = Path("six_crop_extratrees_models")
        
    # Pick appropriate dataset matching the model type
    if "ex_ante" in model_dir.name and os.path.exists(EX_ANTE_DATASET):
        dataset_file = EX_ANTE_DATASET
    else:
        dataset_file = DEFAULT_DATASET

    df = pd.read_csv(dataset_file)
    if "year_model" not in df.columns:
        df["year_model"] = df["year"].apply(lambda x: int(str(x).split("-")[0]) if pd.notna(x) else np.nan)
        
    df = df.dropna(subset=["year_model", "district", "crop"]).copy()
    df["year_model"] = df["year_model"].astype(int)

    crops_to_evaluate = df["crop"].unique()
    if specific_crop:
        crops_to_evaluate = [c for c in crops_to_evaluate if c.lower() == specific_crop.lower()]
        if not crops_to_evaluate:
            print(f"[!] Crop '{specific_crop}' not found in dataset.")
            return

    results = []

    for crop in crops_to_evaluate:
        crop_df = df[df["crop"] == crop]
        test_df = crop_df[crop_df["year_model"].isin(test_years)]
        train_df = crop_df[~crop_df["year_model"].isin(test_years)]

        if len(test_df) == 0:
            continue

        model_path = find_model_file(crop, model_dir)
        if model_path is None:
            continue

        with open(model_path, "rb") as f:
            pipeline = pickle.load(f)

        try:
            y_pred_log = pipeline.predict(test_df)
            y_pred = np.expm1(y_pred_log)
            y_pred = np.maximum(y_pred, 0.0)
            y_test = test_df["yield_t_ha"].values

            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            mape = np.mean(np.abs(y_test - y_pred) / (y_test + 1e-6)) * 100

            results.append({
                "crop": crop,
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "MAE_t_ha": round(mae, 4),
                "RMSE_t_ha": round(rmse, 4),
                "MAPE_pct": round(mape, 2),
                "R2_score": round(r2, 4)
            })
        except Exception:
            continue

    if not results:
        print(f"[!] No models could be evaluated for test years: {test_years}")
        return

    res_df = pd.DataFrame(results).sort_values(by="R2_score", ascending=False).reset_index(drop=True)
    
    if top_n is not None and top_n > 0:
        res_df = res_df.head(top_n)

    print("\n" + "=" * 90)
    top_label = f"TOP {top_n} " if (top_n and top_n < len(results)) else "ALL "
    print(f"  {top_label}CROP MODEL EVALUATION - TEST YEARS: {test_years} (Model: {model_dir.name})")
    print("=" * 90)
    print(f"{'Crop':<24} | {'Train':>6} | {'Test':>6} | {'MAE (t/ha)':>11} | {'MAPE (%)':>9} | {'R2 Score':>10}")
    print("-" * 90)
    
    for _, row in res_df.iterrows():
        print(f"{row['crop']:<24} | {int(row['train_rows']):>6} | {int(row['test_rows']):>6} | {row['MAE_t_ha']:>11.4f} | {row['MAPE_pct']:>8.2f}% | {row['R2_score']:>10.4f}")
        
    print("=" * 90)
    print(f"Total evaluated crops shown: {len(res_df)} (out of {len(results)} trained)")
    print("=" * 90 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Unified Crop Model Evaluation Suite")
    parser.add_argument("--years", nargs="+", type=int, default=[2024],
                        help="Test years to evaluate (e.g. --years 2024 or --years 2023 2024)")
    parser.add_argument("--top", "-n", type=int, default=None,
                        help="Display only top N crops ranked by R2 score")
    parser.add_argument("--crop", type=str, default=None,
                        help="Evaluate a specific crop (e.g. --crop Wheat)")
    parser.add_argument("--model_dir", type=str, default="ex_ante_crop_models",
                        help="Directory containing trained models (default: ex_ante_crop_models)")

    args = parser.parse_args()
    run_evaluation(
        test_years=args.years,
        top_n=args.top,
        specific_crop=args.crop,
        model_dir_name=args.model_dir
    )


if __name__ == "__main__":
    main()
