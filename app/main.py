import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request

from app.schemas import CreditApplication, Prediction

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.pkl"
META_PATH = ROOT / "models" / "model_meta.json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    app.state.meta = json.loads(META_PATH.read_text())
    yield


app = FastAPI(title="Credit Risk API", version="2.0.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": request.app.state.meta["model_version"]}


@app.post("/predict", response_model=Prediction)
def predict(application: CreditApplication, request: Request):
    model = request.app.state.model
    meta = request.app.state.meta
    row = pd.DataFrame([application.model_dump()])
    proba = float(model.predict_proba(row)[0, 1])
    high_risk = proba >= meta["threshold"]
    return Prediction(
        prediction=int(high_risk),
        risk="bad" if high_risk else "good",
        probability_bad=round(proba, 4),
        threshold=meta["threshold"],
        model_version=meta["model_version"],
    )
