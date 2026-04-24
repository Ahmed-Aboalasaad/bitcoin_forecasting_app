# Bitcoin Forecasting App

An interactive Streamlit application for uploading Bitcoin price data, validating it, training multiple forecasting models, and visualizing forecasts with confidence intervals.

## Features

- Two-screen workflow:
  - **Screen 1:** CSV upload and data validation
  - **Screen 2:** Model training, forecasting, and interactive visualization
- CSV validation and smart data checks:
  - Rejects non-CSV uploads
  - Detects timestamp column automatically
  - Detects dataset frequency (seconds, minutes, hours, days)
  - Detects numeric price columns for model training
  - Provides meaningful errors and warnings for invalid data
- Interactive forecasting chart
- Modular model system:
  - Add multiple model instances
  - Per-instance controls: Train, Show/Hide, Delete
  - Training status indicators: idle, training, done, error
  - Back-test metrics

## Supported Models

- Prophet
- ARIMA
- SARIMA
- ML Regressor (Gradient Boosting with lag/rolling features)

## Tech Stack

- Python
- Streamlit
- Plotly
- Pandas / NumPy
- Prophet
- Statsmodels
- Scikit-learn


## Installation

### 1) Clone or download the project

If you already have the folder locally, skip this step.

### 2) Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3) Install dependencies

```bash
pip install -r requirements.txt
```

## Running the App

From the project root:

```bash
streamlit run app.py
```

Then open the local URL shown in your terminal (usually `http://localhost:8501`).

## How to Use

### Screen 1: Upload and Validate

1. Upload a Bitcoin CSV file.
2. Review automatic validation feedback
3. Select your target price column (for example `Close`).
4. If sub-daily data is detected, optionally resample to daily frequency.
5. Click **Proceed to Forecasting**.

### Screen 2: Train and Forecast

1. Set global controls:
   - Training ratio
   - Forecast horizon (days)
   - Confidence interval
2. Add one or more model instances.
3. Edit model parameters for each instance.
4. Click **Train** on each model instance.
5. Monitor status (training -> done/error).
6. Toggle each model forecast on/off in the chart.
7. Inspect back-test metrics for each trained model instance.

## Data Requirements

Your CSV should include:

- At least one timestamp/date column
- At least one numeric price column (for example Open/High/Low/Close/Price)
- Sufficient history for training (recommended 100+ rows)
  
    
      
Made with 💙 by Ahmed Aboalesaad.
