# Beverage Sales Forecasting System

Production-ready time series forecasting system that trains four models on weekly US state-level beverage sales data, automatically selects the best-performing model per state, and exposes 8-week ahead predictions via a REST API with an interactive dashboard.

---

## What it does

- Loads 5 years of weekly beverage sales data across 43 US states
- Cleans and resamples irregular dates to strict weekly intervals
- Engineers lag features, rolling statistics, calendar features and holiday flags
- Trains ARIMA, Prophet, XGBoost and LSTM on every state independently
- Holds out the last 8 weeks as a hidden validation set
- Picks the model with the lowest MAE per state automatically
- Generates 8-week forecasts using the winning model per state
- Serves all predictions through a REST API
- Visualises results in an interactive Streamlit dashboard

---

## Results

| Model | States Won | Percentage |
|-------|-----------|------------|
| LSTM | 28 | 65% |
| ARIMA | 9 | 21% |
| XGBoost | 6 | 14% |
| Prophet | 0 | 0% |

- Training time: ~33 minutes across all 43 states
- Best MAE: Vermont — $103,088/week (LSTM)
- Largest MAE: Texas — $16,170,240/week (LSTM, highest sales volume state)

---

## Project Structure

```
forecasting_system/
├── data/
│   └── Forecasting_Case-_Study.xlsx
├── models/
│   ├── model_selection_results.json
│   └── forecasts.json
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_selector.py
│   ├── forecaster.py
│   └── models/
│       ├── arima_model.py
│       ├── prophet_model.py
│       ├── xgboost_model.py
│       └── lstm_model.py
├── api/
│   └── main.py
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

On Apple Silicon (M1/M2/M3/M4/M5) replace tensorflow with:
```bash
pip install tensorflow-macos tensorflow-metal
```

---

## Usage

### Step 1 — Train all models

```bash
python train.py
```

Trains all 4 models on all 43 states, selects the best per state, and saves forecasts to the `models/` folder. Expected runtime is 30 to 90 minutes depending on hardware. The bottleneck is ARIMA's seasonal parameter search.

### Step 2 — Start the API

```bash
uvicorn api.main:app --reload
```

API runs at http://localhost:8000  
Swagger UI at http://localhost:8000/docs

### Step 3 — Start the dashboard

```bash
streamlit run app.py
```

Dashboard runs at http://localhost:8501

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Health check |
| GET | /states | All 43 states alphabetically |
| GET | /models | Model distribution and per-state results |
| GET | /forecast/{state} | 8-week forecast using best model |
| GET | /forecast/{state}/model/{model} | Force a specific model |
| GET | /forecast/{state}/plot | Forecast chart as PNG |

State names are case-insensitive. Unknown states return 404.

---

## Feature Engineering

| Feature | Description |
|---------|-------------|
| lag_1 | Sales 1 week prior |
| lag_4 | Sales 4 weeks prior |
| lag_8 | Sales 8 weeks prior |
| rolling_mean_4 | 4-week rolling mean |
| rolling_mean_8 | 8-week rolling mean |
| rolling_std_4 | 4-week rolling standard deviation |
| day_of_week | Day of week (0-6) |
| month | Calendar month (1-12) |
| week_of_year | ISO week number (1-52) |
| holiday_flag | 1 if US federal holiday falls in that week |

All rolling and lag features are computed with a one-period shift to prevent data leakage.

---

## Model Selection Logic

1. Hold out the last 8 weeks of each state's series as validation
2. Train all 4 models on the preceding data
3. Each model predicts the 8 held-out weeks
4. Compute MAE and RMSE against actual values
5. Select the model with lowest MAE as the winner
6. Retrain winner on full data and generate the final 8-week forecast

---

## Requirements

- Python 3.9+
- 8 GB RAM recommended
- Dataset file must be placed at data/Forecasting_Case-_Study.xlsx
