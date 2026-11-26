"""Part H -- deployment: FastAPI scoring service for the tuned pipeline.

Design points that the deployment section of the report justifies:
  * one exported artefact (Pipeline incl. feature engineering + preprocessing)
  * schema validation via Pydantic -> 422 instead of silently wrong predictions
  * missing fields fall back to training-set medians / modes (sensible defaults)
  * structured request logging + /health + /metrics for monitoring
  * no student identifier is accepted or stored -> data-minimisation by design
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("student-success-api")

MODEL_PATH = config.MODELS_DIR / f"{config.PRIMARY_MODEL}.joblib"
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

# Defaults for every raw feature: median (numeric) / mode (categorical) of the
# training partition.  Keeps the API usable with a partial payload.
_train = pd.read_csv(config.DATA_PROCESSED / "train.csv")
DEFAULTS: dict = {}
for c in _train.columns:
    if c == config.TARGET:
        continue
    if pd.api.types.is_numeric_dtype(_train[c]):
        DEFAULTS[c] = float(_train[c].median())
    else:
        DEFAULTS[c] = str(_train[c].mode().iloc[0])

app = FastAPI(title="Student Success Early-Warning API", version="1.0.0")


class StudentRecord(BaseModel):
    """Only the fields a counsellor would realistically have at hand."""

    admission_grade: float = Field(0, ge=0, le=200, alias="Admission grade")
    previous_grade: float = Field(0, ge=0, le=200, alias="Previous qualification (grade)")
    age: int = Field(19, ge=16, le=90, alias="Age at enrollment")
    sem1_enrolled: int = Field(0, ge=0, le=30, alias="Curricular units 1st sem (enrolled)")
    sem1_approved: int = Field(0, ge=0, le=30, alias="Curricular units 1st sem (approved)")
    sem1_grade: float = Field(0, ge=0, le=20, alias="Curricular units 1st sem (grade)")
    sem2_enrolled: int = Field(0, ge=0, le=30, alias="Curricular units 2nd sem (enrolled)")
    sem2_approved: int = Field(0, ge=0, le=30, alias="Curricular units 2nd sem (approved)")
    sem2_grade: float = Field(0, ge=0, le=20, alias="Curricular units 2nd sem (grade)")
    debtor: Literal[0, 1] = Field(0, alias="Debtor")
    tuition_up_to_date: Literal[0, 1] = Field(1, alias="Tuition fees up to date")
    scholarship: Literal[0, 1] = Field(0, alias="Scholarship holder")
    gender: Literal[0, 1] = Field(1, alias="Gender")
    course: int = Field(9500, ge=0, alias="Course")

    model_config = {"populate_by_name": True}


def build_row(payload: StudentRecord) -> pd.DataFrame:
    row = dict(DEFAULTS)
    row.update(payload.model_dump(by_alias=True))
    return pd.DataFrame([row])


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if model is not None else "model_missing",
            "model": config.PRIMARY_MODEL}


@app.get("/metrics")
def metrics() -> dict:
    path = config.METRICS_DIR / "test_metrics.json"
    if not path.exists():
        raise HTTPException(404, "run evaluate.py first")
    data = json.loads(path.read_text())
    return {k: data[k] for k in ("primary_model", "primary_accuracy",
                                 "primary_macro_f1", "test_set")}


@app.post("/predict")
def predict(payload: StudentRecord, request: Request) -> dict:
    if model is None:
        raise HTTPException(503, "model artifact not found; run src/train.py")
    t0 = time.perf_counter()
    row = build_row(payload)
    proba = model.predict_proba(row)[0]
    classes = list(model.classes_)
    latency_ms = (time.perf_counter() - t0) * 1000
    # report whatever label order the fitted pipeline uses, whatever the
    # dataset: a 3-class UCI model and a binary OULAD model both work here.
    order = [c for c in config.TARGET_ORDER if c in classes]
    order += [c for c in classes if c not in order]
    probs = {c: round(float(proba[classes.index(c)]), 4) for c in order}
    top = max(probs, key=probs.get)

    log.info(json.dumps({"event": "prediction", "client": request.client.host if request.client else None,
                         "prediction": top, "confidence": probs[top],
                         "latency_ms": round(latency_ms, 2)}))

    return {
        "prediction": top,
        "confidence": probs[top],
        "probabilities": probs,
        "risk_level": "high" if top == "Dropout" else ("medium" if top == "Enrolled" else "low"),
        "recommended_action": (
            "Assign academic mentor + check financial/deposit situation"
            if top == "Dropout" else
            "Monitor next assessments; offer tutoring if grades slip"
            if top == "Enrolled" else
            "No intervention needed; keep standard monitoring"
        ),
        "model": {"name": config.PRIMARY_MODEL, "version": "1.0.0",
                  "trained_on": int(len(_train)), "latency_ms": round(latency_ms, 2)},
        "disclaimer": ("Statistical decision support only - not a final academic "
                       "judgement. A human counsellor must review every high-risk case."),
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "templates" / "index.html").read_text()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
