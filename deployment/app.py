"""
deployment/app.py
FastAPI serving layer for the Mental Health Risk Prediction system.
Endpoints:
  GET  /          -> welcome message
  GET  /health    -> health check
  POST /predict   -> prediction + recommendations
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field
from tensorflow import keras
from src.recommend import get_recommendations

# ── Load model and preprocessing artifacts ──────────────────
MODEL_PATH       = "models/improved_v2.keras"
PREPROCESSOR     = "src/artifacts/preprocessor.joblib"
LABEL_ENCODER    = "src/artifacts/label_encoder.joblib"

model        = keras.models.load_model(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR)
label_enc    = joblib.load(LABEL_ENCODER)

# ── FastAPI app ──────────────────────────────────────────────
app = FastAPI(
    title="Mental Health Risk Prediction API",
    description="Predicts mental health risk level from social media and lifestyle data, and provides personalized recommendations.",
    version="1.0.0"
)

# ── Request schema ───────────────────────────────────────────
class PredictRequest(BaseModel):
    Age: int = Field(..., example=21, ge=16, le=30)
    Gender: str = Field(..., example="Male")
    Academic_Level: str = Field(..., example="Undergraduate")
    Country: str = Field(..., example="Pakistan")
    Avg_Daily_Usage_Hours: float = Field(..., example=5.0, ge=0, le=24)
    Most_Used_Platform: str = Field(..., example="Instagram")
    Affects_Academic_Performance: str = Field(..., example="Yes")
    Sleep_Hours_Per_Night: float = Field(..., example=6.0, ge=0, le=14)

# ── Endpoints ────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "Welcome to the Mental Health Risk Prediction API",
        "project": "AI-Powered Mental Health Monitoring and Personalized Recommendation System",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs"
        }
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "improved_ann_v2",
        "model_loaded": model is not None,
        "classes": list(label_enc.classes_)
    }

@app.post("/predict")
def predict(request: PredictRequest):
    import pandas as pd

    input_df = pd.DataFrame([{
        "Age":                          request.Age,
        "Avg_Daily_Usage_Hours":        request.Avg_Daily_Usage_Hours,
        "Sleep_Hours_Per_Night":        request.Sleep_Hours_Per_Night,
        "Gender":                       request.Gender,
        "Academic_Level":               request.Academic_Level,
        "Country_Grouped":              request.Country,
        "Most_Used_Platform":           request.Most_Used_Platform,
        "Affects_Academic_Performance": request.Affects_Academic_Performance,
    }])

    X = preprocessor.transform(input_df)
    probs = model.predict(X, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = label_enc.classes_[pred_idx]

    confidence = {
        label_enc.classes_[i]: round(float(probs[i]) * 100, 2)
        for i in range(len(label_enc.classes_))
    }

    recommendations = get_recommendations(
        risk_level=pred_label,
        usage_hours=request.Avg_Daily_Usage_Hours,
        sleep_hours=request.Sleep_Hours_Per_Night,
        affects_academic=request.Affects_Academic_Performance
    )

    return {
        "prediction": pred_label,
        "confidence_percent": confidence,
        "input_received": request.dict(),
        "recommendations": recommendations
    }
