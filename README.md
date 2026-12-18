README.md# AI-Based Smart Crop Recommendation System

## Run (Python 3.10+, internet needed for CDN libraries and weather)
    python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
    pip install -r backend/requirements.txt
    python backend/ml.py                              # train and compare models
    uvicorn main:app --app-dir backend --reload
Open http://localhost:8000 (API docs at /docs). Tests: `pip install httpx`, then `python tests/test_app.py`.

## Structure
- backend/ml.py: crop data, training, prediction, soil and fertilizer rules
- backend/main.py: FastAPI, SQLite history, weather, PDF
- frontend/index.html: React, Tailwind, Chart.js (no build step)
- tests/, Dockerfile

## Dataset
Without a CSV, training uses synthetic data generated around approximate crop values, so its scores are not real-world accuracy.
To use real data, put the Kaggle "Crop Recommendation Dataset" at backend/Crop_recommendation.csv, delete backend/model.joblib and retrain.

## Limits
- Crop values are approximate; verify with ICAR or your Krishi Vigyan Kendra.
- Soil type adjusts ranking by rule. Location is not a model input.
- Explanations compare inputs with typical values and show global feature importance; they are not per-prediction attributions.

## Deploy
Build with the Dockerfile on any container host. SQLite history needs a persistent volume, and there is no login, so history counts are shared.
For heavier production use, move the frontend to a Vite build.
