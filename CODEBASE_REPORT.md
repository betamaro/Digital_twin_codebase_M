# Comprehensive Codebase Review & Model Architecture Report

**Project Title:** Punjab Crop Yield Prediction & Fertilizer Advisory System  
**Dataset Coverage:** 36 Districts of Punjab, 46 Crops, 9 Agricultural Years (2016–17 through 2024–25)  
**Hardware & Environment:** Fully configured on `D:` Drive with zero `C:` Drive cache footprint  

---

## 1. Executive Summary

This codebase provides an end-to-end Machine Learning and Remote Sensing framework for predicting agricultural crop yields in Punjab, Pakistan. It integrates **Sentinel-2 multispectral vegetation indices**, **Sentinel-1 SAR radar backscatter**, **gridded meteorological reanalysis (ERA5/CHIRPS)**, and **high-resolution soil chemistry/physics (ISRIC SoilGrids)**.

To solve the real-world deployment challenge where current-season peak satellite imagery is unavailable at the time of pre-season fertilizer advisory, the architecture includes:
1. **Auto-Detecting Dual-Mode Satellite Engine:** Direct Mode (actual Sentinel-1/2 observations) vs. Fallback Mode (dynamic multi-year vegetative trajectory estimation).
2. **Scientific Agronomic Fertilizer Response Engine:** Decouples environmental yield baseline ($Y_0$) from active nutrient response ($\Delta Y$) using exact chemical nutrient decomposition ($N, P_2O_5, K_2O, S, Zn$ in kg/ha) and quadratic diminishing marginal returns.

---

## 2. Directory & Architecture Overview

```
├── .env                                  # Redirects all pip, temp, model caches to D: drive
├── setup_env.ps1                         # PowerShell environment setup & venv creator
├── requirements.txt                      # Project dependencies
│
├── punjab_model1_master_with_s1_...csv    # Master historical dataset (2016-17 to 2024-25)
├── forecast_feature_cache_2025_2030.csv  # 2025-2030 satellite/climatology feature cache
│
├── Data & Feature Engineering (4 files)
│   ├── yield_prediction_backend.py      # Google Earth Engine (GEE) master dataset fetcher
│   ├── gee_live_fetcher.py              # Dynamic on-demand satellite fetcher & cacher
│   ├── build_ex_ante_features.py         # Lagged feature engineer (T-1, T-2, 3-yr rolling mean)
│   └── ndvi_fallback_engine.py           # Dynamic non-hardcoded satellite index estimator
│
├── Model Training Pipelines (6 files)
│   ├── main.py                           # Single baseline XGBoost model across all crops
│   ├── 6_cropy.py                        # 6-Crop independent ExtraTrees training pipeline
│   ├── major_crops.py                    # Major crops XGBoost training pipeline
│   ├── minor_crops.py                    # Minor crops ExtraTrees training pipeline
│   ├── new_algo_test.py                  # Optuna hyperparameter optimization experiment
│   └── train_ex_ante_models.py           # 45-Crop ex-ante decision-time ExtraTrees pipeline
│
├── Model Artifacts (Pickles)
│   ├── six_crop_extratrees_models/       # 6 core crop models (Wheat, Rice, Sugarcane, etc.)
│   ├── major_crop_models/                # Major crop XGBoost models
│   ├── remaining_crop_extratrees/        # 21 minor crop & vegetable models
│   └── ex_ante_crop_models/              # 45 production ex-ante models
│
└── Inference & Advisory Engines (4 files)
    ├── fertilizer_engine.py              # Exact NPK+S+Zn nutrient decomposition & response curves
    ├── predict.py                        # Generic two-stage prediction engine (CLI & API function)
    ├── api_server.py                     # Lightweight CORS-enabled REST API server
    └── evaluate.py                       # Unified R² and metric evaluation suite
```

---

## 3. Comprehensive File-by-File Review (All 14 Python Files)

Below is the complete functional documentation for every `.py` file in the repository:

### 🌟 Category A: Inference, Advisory & API Serving (4 Files)

#### 1. `predict.py` (Generic Two-Stage Prediction Engine)
* **Purpose:** The main entry point for yield prediction, designed to be called as a Python function (`predict_yield(...)`) by web applications or run via the command line.
* **Key Functionality:**
  - Coordinates the entire inference workflow: loads historical district baselines, checks satellite availability, runs the ML model, and invokes the fertilizer engine.
  - **Stage 1 (Baseline Yield $Y_0$):** Predicts environmental yield from district soil physics (pH, clay, sand, organic carbon, moisture), historical meteorology, and remote sensing (Sentinel-1/2).
  - **Stage 2 (Fertilizer Uplift $\Delta Y$):** Computes active nutrient response from `fertilizer_engine.py`.
  - **Outputs:** Returns comprehensive dictionaries containing baseline yield, fertilizer uplift, estimated final yield (in $t/ha$ and **Maunds/Acre**), active nutrient breakdown, and NDVI status.

#### 2. `fertilizer_engine.py` (Nutrient Decomposition & Agronomic Response Engine)
* **Purpose:** Translates commercial fertilizer products into active elemental nutrient doses and calculates non-linear yield increases.
* **Key Functionality:**
  - **Nutrient Decomposition:** Accurately converts field application rates ($kg/ha$) into elemental nutrients:
    - *High Nitrogen (150 kg Urea + 100 kg DAP)* $ightarrow 87	ext{ kg N}, 46	ext{ kg } P_2O_5$
    - *Balanced NPK (200 kg 15-15-15)* $ightarrow 30	ext{ kg N}, 30	ext{ kg } P_2O_5, 30	ext{ kg } K_2O$
    - *Potash Heavy (100 kg SOP + 100 kg Urea)* $ightarrow 46	ext{ kg N}, 50	ext{ kg } K_2O, 18	ext{ kg S}$
    - *Zinc Fortified (200 kg NPK + 15 kg ZnSO₄)* $ightarrow 30	ext{ kg N}, 30	ext{ kg } P_2O_5, 30	ext{ kg } K_2O, 2.55	ext{ kg S}, 4.95	ext{ kg Zn}$
  - **Quadratic Response Curve:** Evaluates $\Delta Y = \sum (eta_i \cdot 	ext{Dose}_i - \gamma_i \cdot 	ext{Dose}_i^2) + 	ext{Synergy}(N 	imes P)$ to account for diminishing marginal returns and nutrient saturation.

#### 3. `api_server.py` (Lightweight REST API Server)
* **Purpose:** Runs a high-performance, zero-dependency HTTP server that connects web applications, mobile apps, and frontends to the ML models.
* **Key Functionality:**
  - Uses standard Python `http.server` with pre-warmed dataset caching.
  - Implements full Cross-Origin Resource Sharing (CORS) headers to allow requests from any frontend port (`localhost:3000`, `localhost:5173`, etc.).
  - Serves `POST /predict` and `POST /api/predict`, accepting JSON payloads and returning structured JSON responses.

#### 4. `evaluate.py` (Unified Benchmark & Diagnostics Suite)
* **Purpose:** Evaluates trained models against historical test holdout sets (e.g., 2024 season) across all 36 districts.
* **Key Functionality:**
  - Computes Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), Mean Absolute Percentage Error (MAPE %), and Coefficient of Determination ($R^2$).
  - Outputs a color-coded terminal leaderboard ranking the highest-performing crop models.

---

### 🛰️ Category B: Data & Remote Sensing Feature Engineering (4 Files)

#### 5. `yield_prediction_backend.py` (Master Google Earth Engine Fetcher)
* **Purpose:** Interfaces directly with Google Earth Engine (`ee`) to pull raw satellite, meteorological, and soil datasets.
* **Key Functionality:**
  - Fetches Sentinel-2 multispectral imagery (NDVI, EVI, NDRE, GNDVI, NDWI), Sentinel-1 SAR radar backscatter (VV, VH, VV/VH), ERA5-Land climate reanalysis, and ISRIC SoilGrids for all 36 Punjab districts.
  - Creates the master dataset `punjab_model1_master_with_s1_weather_soil.csv` and future climatology cache `forecast_feature_cache_2025_2030.csv`.

#### 6. `gee_live_fetcher.py` (Dynamic Real-Time Satellite Pull & Cache)
* **Purpose:** Automatically pulls Sentinel observations on-demand if a requested past season is missing from the static CSV database.
* **Key Functionality:**
  - Connects to Earth Engine at runtime, extracts district-level median vegetation indices, and caches them dynamically to prevent repeated API calls.

#### 7. `build_ex_ante_features.py` (Lagged Decision-Time Feature Engineer)
* **Purpose:** Transforms raw historical crop records into strictly lagged, decision-time features without look-ahead bias.
* **Key Functionality:**
  - Computes prior-year lags ($T-1$, $T-2$), 1-year momentum deltas ($\Delta_{1	ext{yr}}$), and 3-year rolling means for all weather and remote sensing variables.
  - Outputs `punjab_master_ex_ante_lagged.csv` (6,083 training rows) and `punjab_ex_ante_2025_input.csv` (1,313 inference entries).

#### 8. `ndvi_fallback_engine.py` (Dynamic Satellite Trajectory Estimator)
* **Purpose:** Provides a robust mathematical fallback for estimating peak vegetation indices when satellite images are unavailable (pre-season advisory / future dates).
* **Key Functionality:**
  - Uses a dynamic multi-year trajectory formula:
    $$\widehat{NDVI}_t = 0.60 \cdot NDVI_{t-1} + 0.40 \cdot \mu_{3	ext{yr}} + 0.50 \cdot (NDVI_{t-1} - NDVI_{t-2})$$
  - Prevents static hardcoding by adapting to district-level vegetative momentum.

---

### 🧠 Category C: Model Training Pipelines (6 Files)

#### 9. `train_ex_ante_models.py` (45-Crop Production Trainer)
* **Purpose:** Trains individual decision-time regression pipelines for all 45 crops cultivated in Punjab.
* **Key Functionality:**
  - Training window: 2017–2023; Test holdout: 2024.
  - Combines `OneHotEncoder(district)` + `SimpleImputer` + `ExtraTreesRegressor(n_estimators=500, max_features=0.8)`.
  - Applies target log-transformation ($\log(1 + y)$) and saves models to `ex_ante_crop_models/`.

#### 10. `6_cropy.py` (6 Core Major Crops ExtraTrees Pipeline)
* **Purpose:** Training pipeline for the 6 primary cash and grain crops using in-season satellite features.
* **Key Functionality:**
  - Trains independent ExtraTrees models (500 estimators) for Wheat, Rice, Sugarcane, Jowar, Gram, and Rapeseed & Mustard.
  - Evaluates models on 2023/2024 splits and saves artifacts into `six_crop_extratrees_models/`.

#### 11. `major_crops.py` (Major Crops XGBoost Pipeline)
* **Purpose:** Dedicated gradient-boosted tree trainer for major field crops.
* **Key Functionality:**
  - Trains XGBoost regressors with feature importance extraction for Wheat, Rice, Sugarcane, Cotton, Maize, etc., saving to `major_crop_models/`.

#### 12. `minor_crops.py` (Minor & Horticultural Crops Pipeline)
* **Purpose:** ExtraTrees trainer for 21 horticultural crops, fruits, and vegetables.
* **Key Functionality:**
  - Trains models for Bitter Gourd, Bottle Gourd, Brinjal, Canola, Dates, Guava, Mango, Onion, Potato, Tomato, etc., saving to `remaining_crop_extratrees/`.

#### 13. `main.py` (Global Unified Baseline Model)
* **Purpose:** Baseline benchmark script training a single monolithic model across all crops simultaneously.
* **Key Functionality:**
  - Uses one-hot encoded crop and district indicators to train a global XGBoost regressor across the entire multi-crop dataset.

#### 14. `new_algo_test.py` (Hyperparameter Tuning Experiment)
* **Purpose:** Research and hyperparameter optimization sandbox.
* **Key Functionality:**
  - Leverages Optuna Bayesian optimization to explore tree architectures, subsample ratios, learning rates, and depth constraints across LightGBM, CatBoost, and ExtraTrees.

---

## 4. How Models Were Trained (End-to-End Methodology)

```
[ Raw Punjab Agricultural Master Dataset ]
   (36 Districts × 46 Crops × 9 Years)
                   │
                   ▼
┌────────────────────────────────────────────────────────────┐
│ 1. Feature Preprocessing & Transformation                  │
│    - One-Hot Encoding: district                            │
│    - Numerical Imputation: SimpleImputer (median)          │
│    - Target Transform: y_train = log1p(yield_t_ha)         │
│    - Remote Sensing: Sentinel-2 (NDVI, EVI, NDRE, GNDVI)   │
│    - SAR Radar: Sentinel-1 (VV, VH, VV/VH ratio)           │
│    - Soil Chemistry: Organic Carbon, pH, Clay, Sand, Water │
│    - Meteorology: Total Rainfall, Min/Max Temp, Solar Rad  │
└────────────────────────────────────────────────────────────┘
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
[ Training Set: 2016/17–2023 ] [ Test Holdout: 2024 ]
             │                           │
             ▼                           ▼
┌────────────────────────────────────────────────────────────┐
│ 2. Model Training & Evaluation                             │
│    - Algorithm: ExtraTreesRegressor (n_estimators=500)     │
│    - Inverse Transform: y_pred = expm1(y_pred_log)         │
│    - Zero-Floor Constraint: y_pred = max(y_pred, 0.0)      │
│    - Metrics: MAE, RMSE, MAPE (%), R² Score                │
└────────────────────────────────────────────────────────────┘
```

---

## 5. Model Performance Benchmarks

### Ex-Ante Decision-Time Models (`ex_ante_crop_models/`)
*Evaluated on the 2024 Test Holdout using decision-time features:*

| Crop | Train Samples | 2024 Test Samples | MAE (t/ha) | MAPE (%) | $R^2$ Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Wheat** | 216 | 36 | 0.1963 | **6.94%** | **0.8922** |
| **Jowar** | 183 | 11 | 0.1266 | **21.27%** | **0.8406** |
| **Gram** | 122 | 13 | 0.1624 | **66.55%** | **0.7946** |
| **Kharif Fodder** | 250 | 36 | 2.2985 | **7.19%** | **0.7863** |
| **Cucumber** | 50 | 15 | 14.1883 | **57.96%** | **0.7237** |
| **Rapeseed & Mustard** | 199 | 34 | 0.1407 | **10.80%** | **0.7147** |
| **Sugarcane** | 191 | 31 | 5.1538 | **7.85%** | **0.6496** |
| **Guava** | 174 | 34 | 3.3255 | **22.60%** | **0.6435** |
| **Maize (Autumn)** | 138 | 22 | 0.4986 | **8.14%** | **0.6249** |
| **Bottle Gourd** | 102 | 34 | 3.1282 | **23.29%** | **0.6086** |
| **Mango** | 144 | 33 | 1.9912 | **22.07%** | **0.5602** |
| **Moong** | 168 | 20 | 0.1151 | **16.22%** | **0.5327** |
| **Rice** | 233 | 34 | 0.1782 | **8.62%** | **0.5199** |

---

## 6. Console Commands & Testing Suite

All commands are run from the project root (`d:\Coding\Hackathon\Model\Hackathon\Hackathon`):

### A. Testing Base vs. Fertilizer Response (Same Crop & District)

#### 1. Rice (Gujranwala) — Control vs. High Nitrogen vs. Zinc Fortified
```powershell
# Test 1: Base Control (No Fertilizer) -> Baseline Only (~22.48 Maunds/Acre)
.\.venv\Scripts\python.exe predict.py --crop Rice --district Gujranwala --sowing_date "06/15/2026" --fertilizer "No Fertilizer (Control)"

# Test 2: High Nitrogen (Urea + DAP) -> (+4.77 Maunds/Acre Uplift -> 27.25 Maunds/Acre)
.\.venv\Scripts\python.exe predict.py --crop Rice --district Gujranwala --sowing_date "06/15/2026" --fertilizer "High Nitrogen (Urea + DAP)"

# Test 3: Zinc Fortified Blend -> (+4.03 Maunds/Acre Uplift -> 26.51 Maunds/Acre)
.\.venv\Scripts\python.exe predict.py --crop Rice --district Gujranwala --sowing_date "06/15/2026" --fertilizer "Zinc Fortified Blend"
```

#### 2. Wheat (Faisalabad) — Control vs. Balanced NPK
```powershell
# Test 4: Wheat Control -> Baseline (37.23 Maunds/Acre)
.\.venv\Scripts\python.exe predict.py --crop Wheat --district Faisalabad --sowing_date "11/15/2025" --fertilizer "No Fertilizer (Control)"

# Test 5: Wheat with Balanced NPK 15-15-15 -> (+3.34 Maunds/Acre Uplift -> 40.57 Maunds/Acre)
.\.venv\Scripts\python.exe predict.py --crop Wheat --district Faisalabad --sowing_date "11/15/2025" --fertilizer "Balanced NPK (15-15-15)"
```

#### 3. Cotton (Multan) — Potash Heavy (SOP + Urea)
```powershell
# Test 6: Cotton Potash Heavy (Potash enhances boll weight and fiber strength)
.\.venv\Scripts\python.exe predict.py --crop Cotton --district Multan --sowing_date "05/01/2026" --fertilizer "Potash Heavy (SOP + Urea)"
```

#### 4. Sugarcane (Rahim Yar Khan) — High Yield Biomass Response
```powershell
# Test 7: Sugarcane with High Nitrogen Regime
.\.venv\Scripts\python.exe predict.py --crop Sugarcane --district "Rahim Yar Khan" --sowing_date "03/01/2026" --fertilizer "High Nitrogen (Urea + DAP)"
```

---

### B. JSON Output Mode (For REST API / Web App Integration)
```powershell
# Test 8: Output raw JSON object for web frontends
.\.venv\Scripts\python.exe predict.py --crop Rice --district Gujranwala --fertilizer "Balanced NPK (15-15-15)" --json
```

---

### C. Running the REST API Server & Querying via Curl

#### 1. Start the API Server
```powershell
.\.venv\Scripts\python.exe api_server.py --port 8000
```

#### 2. Test with PowerShell HTTP POST Request
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method POST -ContentType "application/json" -Body '{"crop": "Rice", "district": "Gujranwala", "sowing_date": "06/15/2026", "fertilizer": "High Nitrogen (Urea + DAP)"}'
```

---

### D. Model Evaluation & Benchmark Leaderboard
```powershell
# Test 9: Evaluate top 10 models on 2024 holdout
.\.venv\Scripts\python.exe evaluate.py --years 2024 --top 10
```
