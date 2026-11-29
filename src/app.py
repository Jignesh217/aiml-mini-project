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
from pydantic import BaseModel, Field, model_validator

from . import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("student-success-api")

MODEL_PATH = config.MODELS_DIR / f"{config.PRIMARY_MODEL}.joblib"
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def _load_training_defaults() -> tuple[dict, int]:
    """Compute training-set medians (numeric) and string modes (nominal/binary)."""
    train_path = config.DATA_PROCESSED / "train.csv"
    if not train_path.exists():
        return {}, 0
    df = pd.read_csv(train_path)
    for c in config.NOMINAL_FEATURES:
        if c in df.columns:
            df[c] = df[c].astype(str)
    defaults: dict = {}
    for c in df.columns:
        if c == config.TARGET:
            continue
        if c in config.NOMINAL_FEATURES:
            defaults[c] = str(df[c].mode().iloc[0])
        elif c in config.BINARY_FEATURES:
            defaults[c] = int(df[c].mode().iloc[0])
        elif pd.api.types.is_numeric_dtype(df[c]):
            defaults[c] = float(df[c].median())
        else:
            defaults[c] = str(df[c].mode().iloc[0])
    return defaults, int(len(df))


# Defaults for every raw feature from the training partition only (no test leakage).
DEFAULTS, TRAIN_COUNT = _load_training_defaults()

app = FastAPI(title="Student Success Early-Warning API", version="1.0.0")


class StudentRecord(BaseModel):
    """Only the fields a counsellor would realistically have at hand."""

    admission_grade: float = Field(126.1, ge=0, le=200, alias="Admission grade")
    previous_grade: float = Field(133.1, ge=0, le=200, alias="Previous qualification (grade)")
    age: int = Field(19, ge=16, le=90, alias="Age at enrollment")
    sem1_enrolled: int = Field(6, ge=0, le=30, alias="Curricular units 1st sem (enrolled)")
    sem1_approved: int = Field(4, ge=0, le=30, alias="Curricular units 1st sem (approved)")
    sem1_grade: float = Field(11.2, ge=0, le=20, alias="Curricular units 1st sem (grade)")
    sem2_enrolled: int = Field(6, ge=0, le=30, alias="Curricular units 2nd sem (enrolled)")
    sem2_approved: int = Field(3, ge=0, le=30, alias="Curricular units 2nd sem (approved)")
    sem2_grade: float = Field(10.1, ge=0, le=20, alias="Curricular units 2nd sem (grade)")
    debtor: Literal[0, 1] = Field(0, alias="Debtor")
    tuition_up_to_date: Literal[0, 1] = Field(1, alias="Tuition fees up to date")
    scholarship: Literal[0, 1] = Field(0, alias="Scholarship holder")
    gender: Literal[0, 1] = Field(1, alias="Gender")
    course: int | str = Field("9500", alias="Course")

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def _check_domain_invariants(self) -> "StudentRecord":
        if self.sem1_approved > self.sem1_enrolled:
            raise ValueError("1st sem approved units cannot exceed 1st sem enrolled units")
        if self.sem2_approved > self.sem2_enrolled:
            raise ValueError("2nd sem approved units cannot exceed 2nd sem enrolled units")
        # Normalize course code to a non-negative integer string matching training categories.
        try:
            course_int = int(str(self.course).strip())
        except ValueError as exc:
            raise ValueError("Course must be a valid integer course code") from exc
        if course_int < 0:
            raise ValueError("Course code cannot be negative")
        self.course = str(course_int)
        return self


def build_row(payload: StudentRecord) -> pd.DataFrame:
    row = dict(DEFAULTS)
    row.update(payload.model_dump(by_alias=True))
    # Enforce exact dtypes expected by the trained Pipeline (nominals as str, binaries as int).
    for c in config.NOMINAL_FEATURES:
        if c in row:
            row[c] = str(row[c])
    for c in config.BINARY_FEATURES:
        if c in row:
            row[c] = int(row[c])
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
    order = ["Dropout", "Enrolled", "Graduate"]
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
                  "trained_on": TRAIN_COUNT, "latency_ms": round(latency_ms, 2)},
        "disclaimer": ("Statistical decision support only - not a final academic "
                       "judgement. A human counsellor must review every high-risk case."),
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "templates" / "index.html").read_text()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
