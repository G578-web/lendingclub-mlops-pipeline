import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

import joblib
import mlflow
import pandas as pd
from fastapi import FastAPI, Depends, HTTPException, Query
from mlflow import MlflowClient
from mlflow.sklearn import load_model
from pydantic import BaseModel
from sqlalchemy.orm import Session

from database import Base, engine, get_db, Prediction

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "loan_default_model")
MODEL_ALIAS = "champion"
LOCAL_MODEL_PATH = "model.pkl"


def load_champion():
    """Load the champion model from the MLflow registry; returns (model, version)."""
    client = MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
    model = load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    return model, version


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create tables and load the model: the MLflow champion if one exists,
    otherwise the bundled model.pkl (first run, before any training)."""
    Base.metadata.create_all(bind=engine)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    try:
        app.state.model, app.state.model_version = load_champion()
        logging.info("Loaded champion model version %s from MLflow", app.state.model_version)
    except Exception as exc:
        app.state.model = joblib.load(LOCAL_MODEL_PATH)
        app.state.model_version = "local"
        logging.warning("No champion model in registry (%s); using %s", exc, LOCAL_MODEL_PATH)
    yield


app = FastAPI(title="Loan Default Prediction API", lifespan=lifespan)


class LoanFeatures(BaseModel):
    loan_amnt: float
    term: float
    int_rate: float
    annual_inc: float
    dti: float


class PredictRequest(BaseModel):
    features: list[LoanFeatures]
    source: str = "webapp"


class PredictionResult(BaseModel):
    id: int
    loan_amnt: float
    term: float
    int_rate: float
    annual_inc: float
    dti: float
    prediction: int
    model_version: str
    source: str
    created_at: datetime

    class Config:
        from_attributes = True


class PredictResponse(BaseModel):
    predictions: list[PredictionResult]


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/reload-model")
def reload_model():
    """Reload the champion model from the MLflow registry without a restart."""
    try:
        model, version = load_champion()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"No champion model available: {exc}")
    app.state.model = model
    app.state.model_version = version
    logging.info("Reloaded champion model version %s", version)
    return {"status": "reloaded", "model_name": MODEL_NAME, "model_version": version}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, db: Session = Depends(get_db)):
    if not request.features:
        raise HTTPException(status_code=400, detail="No features provided")

    rows = [f.model_dump() for f in request.features]
    df = pd.DataFrame(rows)

    try:
        preds = app.state.model.predict(df).tolist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    results = []
    for features, pred in zip(request.features, preds):
        db_pred = Prediction(
            loan_amnt=features.loan_amnt,
            term=features.term,
            int_rate=features.int_rate,
            annual_inc=features.annual_inc,
            dti=features.dti,
            prediction=int(pred),
            model_version=app.state.model_version,
            source=request.source,
        )
        db.add(db_pred)
        db.flush()
        results.append(db_pred)

    db.commit()
    for r in results:
        db.refresh(r)

    return PredictResponse(predictions=results)


@app.get("/past-predictions", response_model=PredictResponse)
def past_predictions(
    start_date: Optional[datetime] = Query(None),
    end_date: Optional[datetime] = Query(None),
    source: str = Query("all"),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    query = db.query(Prediction)

    if start_date:
        query = query.filter(Prediction.created_at >= start_date)
    if end_date:
        query = query.filter(Prediction.created_at <= end_date)
    if source != "all":
        query = query.filter(Prediction.source == source)

    results = query.order_by(Prediction.created_at.desc()).limit(limit).all()
    return PredictResponse(predictions=results)
