🌾 Punjab Crop Yield Prediction & Fertilizer Advisory System

An AI-powered agricultural digital twin for crop yield forecasting, satellite-based monitoring, and intelligent fertilizer recommendations across Punjab, Pakistan.

!Python !Machine Learning !Remote Sensing !API !Status

📌 Overview

The Punjab Crop Yield Prediction & Fertilizer Advisory System is an integrated machine learning and remote sensing platform designed to predict agricultural productivity and support data-driven fertilizer decisions.

The system combines historical agricultural records, satellite-derived vegetation indices, weather conditions, soil characteristics, and machine learning models to estimate crop yields across Punjab, Pakistan.

Unlike conventional crop prediction systems that only estimate yield, this platform introduces a two-stage prediction architecture:

Environmental Yield Prediction: Estimates the expected crop yield based on environmental and historical agricultural conditions.
Fertilizer Response Estimation: Calculates the potential yield improvement associated with different fertilizer combinations and nutrient application rates.

The system also incorporates a satellite-data fallback mechanism, allowing predictions to operate when current-season satellite observations are unavailable.

Key Project Coverage
Component	Coverage
Geographic Region	Punjab, Pakistan
Districts	36
Agricultural Crops	46
Historical Agricultural Years	2016–17 to 2024–25
Satellite Sources	Sentinel-1 and Sentinel-2
Weather Data	ERA5-Land and CHIRPS
Soil Data	ISRIC SoilGrids
ML Algorithms	ExtraTrees and XGBoost
Backend	Python REST API
✨ Key Features
1. AI-Based Crop Yield Prediction
Crop-specific machine learning models.
District-level agricultural yield estimation.
Historical yield and environmental feature integration.
Support for major crops, minor crops, and vegetables.
Predictions expressed in tonnes per hectare and Maunds per acre.
2. Satellite-Based Agricultural Monitoring

Integrates remote sensing data to capture vegetation and crop development characteristics.

Sentinel-2 multispectral imagery:

NDVI – Normalized Difference Vegetation Index.
EVI – Enhanced Vegetation Index.
NDRE – Normalized Difference Red Edge.
GNDVI – Green Normalized Difference Vegetation Index.
NDWI – Normalized Difference Water Index.

Sentinel-1 SAR imagery:

VV polarization.
VH polarization.
VV/VH ratio.
3. Weather and Soil Intelligence

The platform incorporates environmental variables from multiple data sources.

Weather variables:

Total rainfall.
Minimum temperature.
Maximum temperature.
Solar radiation.
Historical climatic patterns.

Soil variables:

Soil pH.
Organic carbon.
Clay content.
Sand content.
Soil moisture.
Soil physical and chemical characteristics.
4. Dual-Mode Satellite Intelligence

The system supports two satellite processing modes:

Direct Mode: Uses actual available Sentinel-1 and Sentinel-2 observations.
Fallback Mode: Estimates vegetation characteristics using historical vegetation trajectories when current-season observations are unavailable.

This enables pre-season and decision-time yield forecasting without depending entirely on current-season satellite imagery.

5. Intelligent Fertilizer Recommendation Engine

The fertilizer engine estimates nutrient availability and potential yield response from different fertilizer combinations.

It supports nutrient decomposition involving:

Nitrogen (N).
Phosphorus (P₂O₅).
Potassium (K₂O).
Sulfur (S).
Zinc (Zn).

The response model incorporates quadratic diminishing returns and nutrient interaction effects to estimate fertilizer-associated yield improvements.

6. REST API Integration

A lightweight Python HTTP server exposes prediction functionality through JSON endpoints.

This allows integration with:

Web applications.
Mobile applications.
Agricultural dashboards.
External decision-support platforms.
🏗️ System Architecture

The project follows an integrated data-processing, model-training, prediction, and advisory architecture.

text
                 AGRICULTURAL DATA SOURCES
                           |
          +----------------+----------------+
          |                |                |
      Sentinel-1/2     ERA5 / CHIRPS    SoilGrids
          |                |                |
          +----------------+----------------+
                           |
                           v
                 DATA COLLECTION LAYER
                           |
                           v
                 FEATURE ENGINEERING
                           |
              +------------+------------+
              |                         |
         Historical Features       Ex-Ante Features
              |                         |
              +------------+------------+
                           |
                           v
                  MACHINE LEARNING
                           |
          +----------------+----------------+
          |                |                |
       ExtraTrees        XGBoost       Crop-Specific
          |                |             Models
          +----------------+----------------+
                           |
                           v
                  YIELD PREDICTION
                           |
                           v
                 BASELINE YIELD (Y₀)
                           |
                           v
                FERTILIZER RESPONSE
                           |
                           v
                  YIELD UPLIFT (ΔY)
                           |
                           v
                  FINAL YIELD
                           |
                           v
                  REST API / CLI
                           |
                           v
               AGRICULTURAL ADVISORY

Two-Stage Prediction Methodology

Stage 1: Environmental Baseline Yield

The machine learning model estimates the expected yield under the available environmental conditions.

𝑌
0
=
𝑓
(
𝑋
soil
,
𝑋
weather
,
𝑋
satellite
,
𝑋
history
)

Stage 2: Fertilizer Yield Response

The fertilizer engine estimates the potential yield response from active nutrient applications.

Δ
𝑌
=
𝑓
(
𝑁
,
𝑃
2
𝑂
5
,
𝐾
2
𝑂
,
𝑆
,
𝑍
𝑛
)

The final estimated yield is:

𝑌
final
=
𝑌
0
+
Δ
𝑌

This separation makes it possible to distinguish environmental productivity from the modelled contribution of fertilizer applications.

📂 Repository Structure
text
Digital_twin_codebase_M/
│
├── ex_ante_crop_models/
│   └── Crop-specific ex-ante model artifacts
│
├── gee_feature_cache/
│   └── Cached Google Earth Engine features
│
├── gee_year_cache/
│   └── Cached historical satellite data
│
├── major_crop_models/
│   └── Major crop XGBoost models
│
├── remaining_crop_extratrees/
│   └── Minor crop and vegetable models
│
├── six_crop_extratrees_models/
│   └── Six major crop ExtraTrees models
│
├── .env
├── requirements.txt
├── setup_env.ps1
│
├── main.py
├── 6_cropy.py
├── major_crops.py
├── minor_crops.py
├── new_algo_test.py
├── train_ex_ante_models.py
│
├── yield_prediction_backend.py
├── gee_live_fetcher.py
├── build_ex_ante_features.py
├── ndvi_fallback_engine.py
│
├── fertilizer_engine.py
├── predict.py
├── api_server.py
├── evaluate.py
│
├── forecast_feature_cache_2025_2030.csv
├── punjab_master_ex_ante_lagged.csv
├── punjab_model1_master_with_s1_weather_soil.csv
│
├── model1_test_predictions.csv
├── CODEBASE_REPORT.md
│
└── README.md

🧠 Machine Learning Models

The repository contains multiple model-training pipelines designed for different crop categories and prediction scenarios.

Model Pipeline	Algorithm	Purpose
main.py	XGBoost	Unified multi-crop baseline
6_cropy.py	ExtraTrees	Six major crop models
major_crops.py	XGBoost	Major crop prediction
minor_crops.py	ExtraTrees	Minor crops and vegetables
train_ex_ante_models.py	ExtraTrees	Decision-time crop prediction
new_algo_test.py	Multiple algorithms	Hyperparameter optimization
Ex-Ante Model Training

The ex-ante modelling pipeline is particularly important because it focuses on predictions using information available before or at the agricultural decision-making stage.

Its methodology includes:

Historical lag features (T-1 and T-2).
One-year momentum changes.
Three-year rolling averages.
District categorical encoding.
Missing-value imputation.
Logarithmic target transformation.
Crop-specific ExtraTrees regression.

The documented training configuration uses:

ExtraTreesRegressor.
500 estimators.
Maximum feature fraction of 0.8.
Training data from 2017–2023.
2024 as the test holdout year.
Model Evaluation

The project evaluates prediction performance using:

Metric	Description
MAE	Mean Absolute Error
RMSE	Root Mean Squared Error
MAPE	Mean Absolute Percentage Error
R²	Coefficient of Determination

The codebase report documents individual crop performance benchmarks using the 2024 holdout dataset.

⚙️ Technologies Used
Technology	Application
Python	Core development
Pandas	Data processing
NumPy	Numerical computation
Scikit-learn	Machine learning
XGBoost	Gradient boosting
Optuna	Hyperparameter optimization
Google Earth Engine	Satellite data acquisition
Sentinel-1	SAR remote sensing
Sentinel-2	Multispectral remote sensing
ERA5-Land	Weather and climate data
CHIRPS	Precipitation data
ISRIC SoilGrids	Soil information
HTTP Server	REST API backend
🚀 Installation and Setup
1. Clone the Repository
bash
git clone https://github.com/betamaro/Digital_twin_codebase_M.git

cd Digital_twin_codebase_M

2. Create a Virtual Environment
bash
python -m venv .venv


Activate the environment.

Windows PowerShell:

powershell
.\.venv\Scripts\Activate.ps1


Linux / macOS:

bash
source .venv/bin/activate

3. Install Dependencies
bash
python -m pip install --upgrade pip

pip install -r requirements.txt

4. Google Earth Engine Configuration

Google Earth Engine authentication is required when fetching new satellite or environmental datasets directly.

Install the Earth Engine API (already included in the project requirements):

bash
pip install earthengine-api


Authenticate:

bash
earthengine authenticate


Follow the authentication instructions to configure access to Google Earth Engine.

Note: Earth Engine authentication is not required for prediction workflows that use existing datasets and cached features, provided the required data is available.

🔮 Running Crop Yield Predictions

The primary inference interface is predict.py.

It coordinates dataset loading, satellite feature availability, crop-specific model inference, and fertilizer response calculations.

Example 1: Rice Yield Prediction
bash
python predict.py \
  --crop Rice \
  --district Gujranwala \
  --sowing_date "06/15/2026" \
  --fertilizer "Balanced NPK (15-15-15)"

Example 2: Wheat Yield Prediction
bash
python predict.py \
  --crop Wheat \
  --district Faisalabad \
  --sowing_date "11/15/2025" \
  --fertilizer "Balanced NPK (15-15-15)"

Example 3: Cotton Yield Prediction
bash
python predict.py \
  --crop Cotton \
  --district Multan \
  --sowing_date "05/01/2026" \
  --fertilizer "Potash Heavy (SOP + Urea)"

Example 4: Prediction in JSON Format
bash
python predict.py \
  --crop Rice \
  --district Gujranwala \
  --fertilizer "Balanced NPK (15-15-15)" \
  --json

🌱 Fertilizer Advisory Engine

The fertilizer_engine.py module handles fertilizer nutrient decomposition and yield-response calculations.

Its purpose is to translate fertilizer application rates into active nutrient quantities and estimate the corresponding yield response.

Supported Fertilizer Scenarios
Fertilizer Strategy	Main Nutrient Focus
No Fertilizer (Control)	Baseline
High Nitrogen (Urea + DAP)	Nitrogen and phosphorus
Balanced NPK (15-15-15)	N, P₂O₅ and K₂O
Potash Heavy (SOP + Urea)	Nitrogen, potassium and sulfur
Zinc Fortified Blend	NPK, sulfur and zinc

The engine uses a non-linear nutrient response formulation to represent diminishing marginal returns and nutrient interactions.

Important: The estimated fertilizer uplift is a modelled response, not a guaranteed field outcome. Actual fertilizer requirements should be validated using soil tests and local agronomic recommendations.

🌐 REST API

The repository includes a lightweight HTTP API server implemented in api_server.py.

1. Start the Server
bash
python api_server.py --port 8000


The API becomes available at:

text
http://localhost:8000

2. Available Endpoints
Method	Endpoint	Description
GET	/	Health check
POST	/predict	Crop yield prediction
POST	/api/predict	Alternative prediction endpoint
3. Example API Request

Using cURL:

bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "crop": "Rice",
    "district": "Gujranwala",
    "sowing_date": "06/15/2026",
    "fertilizer": "Balanced NPK (15-15-15)"
  }'

4. Python API Request
python
import requests

url = "http://localhost:8000/predict"

payload = {
    "crop": "Rice",
    "district": "Gujranwala",
    "sowing_date": "06/15/2026",
    "fertilizer": "Balanced NPK (15-15-15)"
}

response = requests.post(url, json=payload)

print(response.status_code)
print(response.json())


The API returns a structured JSON prediction response.

📊 Model Training and Evaluation

The project supports independent model training and evaluation.

Train the Ex-Ante Models
bash
python train_ex_ante_models.py

Train the Major Crop Models
bash
python major_crops.py

Train the Minor Crop Models
bash
python minor_crops.py

Train the Six Major Crop Models
bash
python 6_cropy.py

Train the Unified Baseline Model
bash
python main.py

Run Model Evaluation
bash
python evaluate.py


Note: Training scripts may require the corresponding historical datasets and can overwrite or regenerate model artifacts. Existing trained models are organized in the model directories.

🛰️ Remote Sensing and Feature Engineering

The project uses satellite and environmental data to construct agricultural features.

Google Earth Engine Integration

yield_prediction_backend.py

Responsible for collecting historical agricultural features and integrating satellite, meteorological, and soil information.

Live Satellite Fetching

gee_live_fetcher.py

Fetches satellite observations dynamically when the requested data is not available in the existing feature cache.

Ex-Ante Feature Engineering

build_ex_ante_features.py

Creates lagged agricultural features and historical rolling statistics to support decision-time forecasting while reducing look-ahead bias.

NDVI Fallback Engine

ndvi_fallback_engine.py

Estimates vegetation trajectories using historical observations when actual current-season satellite observations are unavailable.

📁 Important Data Files
File	Purpose
punjab_model1_master_with_s1_weather_soil.csv	Historical agricultural master dataset
punjab_master_ex_ante_lagged.csv	Lagged ex-ante training dataset
forecast_feature_cache_2025_2030.csv	Forecast feature cache
model1_test_predictions.csv	Model prediction results
gee_feature_cache/	Cached satellite features
gee_year_cache/	Cached yearly data

These files support model training, historical feature extraction, and inference.

🔬 Research and Development

This project explores the integration of machine learning and remote sensing into a unified agricultural digital twin.

Its major research contributions include:

Multi-source agricultural data integration.
Satellite-driven crop monitoring and yield estimation.
Crop-specific machine learning architectures.
Decision-time forecasting using lagged features.
Dynamic vegetation estimation when current satellite observations are unavailable.
Nutrient-level fertilizer decomposition.
Non-linear fertilizer response modelling.
Integration of predictive analytics through a REST API.

The overall objective is to provide an intelligent decision-support framework for improving agricultural planning and resource management.

⚠️ Limitations and Considerations
Model accuracy varies between crop types and districts.
Historical agricultural data availability affects model reliability.
Satellite observations may be unavailable or incomplete for certain dates.
Fallback vegetation estimates are approximations rather than actual satellite measurements.
Fertilizer response estimates depend on the assumptions and coefficients used in the agronomic model.
Predictions should be validated against actual field observations before operational agricultural decisions.
Google Earth Engine access is required for workflows that retrieve new satellite datasets.
🔒 Security
Never commit API credentials, access tokens, or private configuration values.
Keep sensitive environment variables outside version control.
Review the existing .env file before sharing or deploying the repository.
Restrict API access appropriately when deploying beyond a local development environment.
🛠️ Future Improvements

Potential future development directions include:

Interactive agricultural digital twin dashboard.
GIS-based district visualization.
Real-time weather integration.
Automated satellite monitoring.
Field-level yield forecasting.
Farmer-specific fertilizer recommendations.
Integration of soil testing information.
Model explainability using SHAP.
Continuous model evaluation and retraining.
Cloud-based API deployment.
Mobile application integration.
📚 Project Documentation

For a more detailed technical explanation of the architecture, model pipelines, evaluation benchmarks, and implementation, see:

CODEBASE_REPORT.md

🤝 Contributing

Contributions, suggestions, and improvements are welcome.

Fork the repository.
Create a feature branch.
Implement your changes.
Test your implementation.
Submit a pull request.
📜 License

No license is currently specified in this repository. Please contact the repository owner regarding permissions for reuse, modification, and distribution.

👨‍💻 Author

Project: Punjab Crop Yield Prediction & Fertilizer Advisory System

Repository: Digital_twin_codebase_M

🌾 Vision

Building an intelligent agricultural digital twin that combines satellite intelligence, environmental data, machine learning, and agronomic modelling to support smarter farming decisions.

From satellite observations to yield predictions — and from yield predictions to intelligent agricultural recommendations.
