"""HTTP adapter for the persisted scikit-learn pipeline."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ml_system.data import FEATURE_COLUMNS

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
app = FastAPI(title="Adult Income Predictor", version="0.1.0")


class PredictionRequest(BaseModel):
    age: int = Field(ge=17, le=100)
    workclass: str
    education: str
    education_num: int = Field(ge=1, le=16)
    marital_status: str
    occupation: str
    relationship: str
    capital_gain: int = Field(ge=0)
    capital_loss: int = Field(ge=0)
    hours_per_week: int = Field(ge=1, le=100)
    native_country: str


class PredictionResponse(BaseModel):
    income_over_50k: bool
    probability_over_50k: float


@lru_cache(maxsize=1)
def get_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found at {MODEL_PATH}. Run training first.")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ready" if MODEL_PATH.exists() else "model_not_found"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        model = get_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    row = pd.DataFrame([request.model_dump()])[FEATURE_COLUMNS]
    probability = float(model.predict_proba(row)[0, 1])
    return PredictionResponse(income_over_50k=probability >= 0.5, probability_over_50k=round(probability, 4))
