# Energy Consumption Forecaster Web App

A small Flask app with a screenshot-inspired form and three real regression models trained on the supplied household energy CSV.


## Included models
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

Models are tuned with a simple chronological validation day and then retrained on all eligible complete-date rows. The validation metrics shown in the UI come from the validation split.

## Dataset
Place `household_energy_consumption.csv` in the project folder. It is included in this project zip.

## Run on Windows
1. Install Python 3.10+.
2. Open a terminal in this folder.
3. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
5. Train / recreate the model bundle:
   ```powershell
   python train_models.py
   ```
6. Start the website:
   ```powershell
   python app.py
   ```
7. Open the local address printed by Flask, normally http://127.0.0.1:5000

## How the JSON API works
`POST /api/predict` accepts JSON like:
```json
{
  "household_size": 4,
  "has_ac": "No",
  "model": "All Models",
  "history": [
    {"total_kwh": 5.8, "peak_kwh": 1.9, "temperature": 26},
    {"total_kwh": 5.2, "peak_kwh": 1.6, "temperature": 26.5},
    {"total_kwh": 7.8, "peak_kwh": 2.1, "temperature": 25}
  ]
}
```
The history list is newest first (Day 1 is yesterday). Select `All Models` to receive all three predictions and validation metrics.

## Important limitation
The supplied dataset covers a short historical period. This is a demonstration forecasting tool, not a billing-grade or long-term forecasting service. The interface provides three days of history, so the expanding consumption mean is approximated with the three-day mean for deployment consistency.
