
# Customer Churn Analysis & Prediction

**Author:** Gunjan Gohatre  
**GitHub:** [github.com/gohatre-gunjan](https://github.com/gohatre-gunjan)

---

## Overview

An end-to-end data science project that analyses customer churn for a telecom company, builds a machine learning prediction model, and serves predictions through a REST API integrated into an interactive web dashboard.

The project covers the complete data science workflow — from raw data exploration and SQL business queries to a tuned XGBoost model deployed via FastAPI, with an interactive dashboard built using HTML, CSS, and JavaScript.

**Business Problem:** A telecom company loses approximately 26.5% of customers every quarter, representing $139,131 in monthly revenue at risk. This project identifies the drivers of churn, predicts which customers are likely to leave, and provides actionable retention recommendations.

---

## Live Links

| Resource | URL |
|----------|-----|
| GitHub Repository | [View Repository](https://github.com/gohatre-gunjan/customer-churn-analysis) |
| API Documentation (local) | `http://localhost:8000/docs` |

---

## Key Results

| Metric | Value |
|--------|-------|
| Overall Churn Rate | 26.5% |
| Monthly Revenue at Risk | $139,131 |
| Best Model | XGBoost (Tuned) |
| Model ROC-AUC | 84.47% |
| Model Recall | 84.76% |
| Models Compared | 5 |
| SQL Business Queries | 10 |

---

## Project Architecture

```text
RAW DATA (Kaggle CSV — 7,043 customers)
        |
        v
+---------------------------+
|   src/data_cleaning.py    |   Cleaning pipeline
|   src/setup_database.py   |   Feature engineering and SQLite
+---------------------------+
        |
        v
+---------------------------+        +----------------------------+
|   notebooks/01_EDA.ipynb  |        | queries/ (10 SQL files)    |
|   10-section EDA          |        | Business questions on      |
|   Seaborn + Plotly charts |        | churn, revenue, segments   |
+---------------------------+        +----------------------------+
        |                                      |
        +------------------+-------------------+
                           |
                           v
            +-----------------------------+
            | notebooks/                  |
            | 03_ML_Model_Comparison.ipynb|
            | 04_Hyperparameter_Tuning    |
            +-----------------------------+
                           |
              +------------+------------+
              |                         |
              v                         v
    +------------------------+   +----------------------+
    | models/                |   | reports/             |
    | final_xgboost_tuned    |   | model_comparison     |
    | imputer.pkl            |   | shap_importance      |
    | feature_names.pkl      |   | best_hyperparams     |
    +------------------------+   +----------------------+
              |
              v
    +---------------------------+
    | api/main.py (FastAPI)     |
    | Input via Pydantic        |
    | XGBoost model served      |
    +---------------------------+
              |
              v
    +---------------------------+
    | docs/dashboard.html       |
    | HTML / CSS / Chart.js     |
    | Interactive dashboard    |
    +---------------------------+
```

### Data Flow

```text
CSV --> Clean --> SQLite DB --> EDA + SQL Analysis
                    |
                    v
            Feature Matrix (X, y)
                    |
                    v
          Train 5 ML Models
          LR | RF | XGB | LGBM | SVM
                    |
                    v
        Hyperparameter Tuning
        RandomizedSearchCV (30 iter, 5-fold CV)
                    |
                    v
       Best Model: XGBoost (ROC-AUC 84.47%)
                    |
             +------+------+
             |             |
             v             v
         Save .pkl     FastAPI /predict
             |             |
             +------+------+
                    |
                    v
              Web Dashboard
```

---

## Project Structure

```text
customer-churn-analysis/
|
|-- api/
|   |-- main.py                        FastAPI REST API
|   |-- test_api.py                    API test script
|   |-- requirements.txt               API dependencies
|   |-- __init__.py
|
|-- notebooks/
|   |-- 01_EDA.ipynb                   Exploratory data analysis
|   |-- 02_SQL_Analysis.ipynb          SQL business queries
|   |-- 03_ML_Model_Comparison.ipynb   Model comparison + SHAP
|   |-- 04_Hyperparameter_Tuning.ipynb Tuning + cross validation
|
|-- src/
|   |-- data_cleaning.py               Data cleaning pipeline
|   |-- setup_database.py              Load CSV into SQLite
|
|-- queries/
|   |-- 01_overall_churn_rate.sql
|   |-- 02_churn_by_contract.sql
|   |-- 03_churn_by_tenure.sql
|   |-- 04_revenue_at_risk.sql
|   |-- 05_churn_by_payment.sql
|   |-- 06_churn_by_internet_techsupport.sql
|   |-- 07_high_risk_segments.sql
|   |-- 08_churn_by_num_services.sql
|   |-- 09_churn_by_demographics.sql
|   |-- 10_executive_summary.sql
|
|-- models/
|   |-- final_xgboost_tuned.pkl
|   |-- imputer.pkl
|   |-- scaler.pkl
|   |-- label_encoders.pkl
|   |-- feature_names.pkl
|
|-- reports/
|   |-- model_comparison_results.csv
|   |-- tuned_model_results.csv
|   |-- shap_feature_importance.csv
|   |-- best_hyperparameters.csv
|
|-- docs/
|   |-- index.html
|   |-- dashboard.html
|   |-- model_comparison.png
|   |-- roc_curves.png
|   |-- confusion_matrix.png
|   |-- shap_importance.png
|   |-- shap_beeswarm.png
|   |-- shap_waterfall.png
|   |-- learning_curves.png
|   |-- cross_validation.png
|   |-- tuned_vs_baseline.png
|
|-- data/
|   |-- raw/
|   |-- cleaned/
|
|-- render.yaml
|-- requirements.txt
|-- .gitignore
|-- README.md
```

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.11 |
| Data Wrangling | Pandas, NumPy |
| Database | SQLite, SQLAlchemy |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Explainability | SHAP |
| API | FastAPI, Uvicorn, Pydantic |
| Dashboard | HTML, CSS, JavaScript, Chart.js |
| Hosting | GitHub Pages |
| Version Control | Git, GitHub |

---

## Dataset

| Property | Details |
|----------|---------|
| Source | [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Records | 7,043 customers |
| Features | 21 |
| Target | Churn (Yes / No) |

---

## Setup and Installation

### Prerequisites

- Python 3.9 or higher
- Git

### Step 1 — Clone the repository

```bash
git clone https://github.com/gohatre-gunjan/customer-churn-analysis.git
cd customer-churn-analysis
```

### Step 2 — Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Add the dataset

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it at:

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### Step 5 — Run the data pipeline

```bash
python src/data_cleaning.py
python src/setup_database.py
```

---

## Dashboard

The interactive dashboard is built using HTML, CSS, JavaScript, and Chart.js.

**Features:**

- Sidebar with 5 real-time filters — Contract Type, Internet Service, Payment Method, Churn Status, Senior Citizen
- 4 KPI cards updating dynamically on filter change
- 7 interactive charts
- Retention Priority List table
- Business insight banners below each chart

To view locally, open `docs/dashboard.html` in a browser.

---

## Running the API

```bash
python -m uvicorn api.main:app --reload --port 8000
```

Interactive API documentation:

`http://localhost:8000/docs`

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check and model status |
| GET | `/model-info` | Model name, features, and performance |
| POST | `/predict` | Single customer churn prediction |
| POST | `/predict-batch` | Batch prediction for up to 100 customers |

### Sample Request

```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 2,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 79.85,
  "TotalCharges": 159.70
}
```

### Sample Response

```json
{
  "churn_prediction": true,
  "churn_probability": 0.8968,
  "churn_probability_pct": "89.7%",
  "risk_level": "High",
  "recommendation": "Immediate retention action required — high churn risk.",
  "model_used": "XGBoost (Tuned)"
}
```

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| `01_EDA.ipynb` | Data quality checks, distributions, and exploratory analysis |
| `02_SQL_Analysis.ipynb` | SQL queries on churn, revenue, and demographics |
| `03_ML_Model_Comparison.ipynb` | Model training, comparison, and SHAP feature importance |
| `04_Hyperparameter_Tuning.ipynb` | RandomizedSearchCV tuning and cross validation |

---

## Machine Learning

### Models Compared

| Model | Accuracy | F1 Score | ROC-AUC |
|-------|----------|----------|---------|
| XGBoost (Tuned) | 75.87% | 60.44% | **84.47%** |
| Random Forest (Tuned) | 77.00% | 61.70% | 84.12% |
| Logistic Regression | 73.81% | 61.76% | 83.99% |
| LightGBM (Tuned) | 75.94% | 61.78% | 83.54% |
| SVM | 74.24% | 61.09% | 81.66% |

### Model Selection Rationale

**Primary metric: ROC-AUC**

ROC-AUC measures how accurately the model ranks customers by churn risk, helping prioritize retention campaigns.

**Winner: XGBoost (Tuned)**

- ROC-AUC: 84.47%
- Recall: 84.76%
- Tuning method: RandomizedSearchCV, 30 iterations, 5-fold StratifiedKFold

### Top Churn Drivers (SHAP)

1. Tenure — shorter tenure correlates with higher churn risk.
2. Contract type — month-to-month customers are at higher risk.
3. Monthly charges — higher charges increase churn likelihood.
4. Internet service — Fiber optic without Tech Support is a high-risk combination.
5. Payment method — electronic check users have higher churn rates.

---

## Key Business Findings

| Segment | Churn Rate | Recommendation |
|---------|------------|----------------|
| Month-to-month contracts | 42.7% | Offer incentives to upgrade to annual plans |
| Customers in first 12 months | 47.4% | Implement structured onboarding |
| Fiber optic without Tech Support | 41.0% | Proactive Tech Support campaign |
| Electronic check payment | 45.3% | Encourage automatic payments |
| Customers with 1-2 services | 44.9% | Cross-sell additional services |

---

## Running the Tests

Ensure the API is running first, then open a second terminal:

```bash
python api/test_api.py
```

---

## Project Roadmap

- [x] Week 1 — Data cleaning and exploratory data analysis
- [x] Week 2 — SQL analysis
- [x] Week 3 — Interactive web dashboard
- [x] Week 4 — GitHub Pages deployment
- [x] Week 5 — ML model comparison and SHAP
- [x] Week 6 — Hyperparameter tuning
- [x] Week 7 — FastAPI REST API
- [x] Week 8 — Project integration

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

## Contact

**Gunjan Gohatre**

[GitHub](https://github.com/gohatre-gunjan)
