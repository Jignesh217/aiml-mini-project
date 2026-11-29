"""Automated verification tests for preprocessing, pipeline integrity, and FastAPI deployment."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import config
from src.app import app
from src.data_loader import load_raw
from src.preprocess import clean, engineer


def test_clean_preserves_entry_grade_scale():
    """Verify Previous qualification (grade) on 0-200 scale is NOT clipped to 20."""
    df = clean(load_raw())
    prev = df["Previous qualification (grade)"]
    adm = df["Admission grade"]
    assert prev.min() == pytest.approx(95.0)
    assert prev.max() == pytest.approx(190.0)
    assert prev.nunique() > 50
    assert adm.min() >= 0.0 and adm.max() <= 200.0
    assert df["Curricular units 1st sem (grade)"].max() <= 20.0
    assert df["Curricular units 2nd sem (grade)"].max() <= 20.0


def test_engineer_handles_zero_enrolled_without_nan():
    df = clean(load_raw()).head(20).copy()
    df.loc[0, "Curricular units 1st sem (enrolled)"] = 0
    df.loc[0, "Curricular units 2nd sem (enrolled)"] = 0
    df.loc[0, "Curricular units 1st sem (approved)"] = 0
    df.loc[0, "Curricular units 2nd sem (approved)"] = 0
    out = engineer(df)
    assert not out[config.ENGINEERED_FEATURES].isna().any().any()
    assert out.loc[0, "overall_approval_ratio"] == 0.0


def test_api_health_metrics_and_predict():
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert r_metrics.json()["primary_model"] == config.PRIMARY_MODEL

    # High-performing graduate-like profile
    payload_grad = {
        "Admission grade": 145.0,
        "Previous qualification (grade)": 150.0,
        "Age at enrollment": 19,
        "Course": 9500,
        "Curricular units 1st sem (enrolled)": 6,
        "Curricular units 1st sem (approved)": 6,
        "Curricular units 1st sem (grade)": 14.5,
        "Curricular units 2nd sem (enrolled)": 6,
        "Curricular units 2nd sem (approved)": 6,
        "Curricular units 2nd sem (grade)": 14.2,
        "Debtor": 0,
        "Tuition fees up to date": 1,
        "Scholarship holder": 1,
        "Gender": 0,
    }
    r_pred = client.post("/predict", json=payload_grad)
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["prediction"] in config.TARGET_ORDER
    assert abs(sum(body["probabilities"].values()) - 1.0) < 0.01

    # High-risk dropout-like profile
    payload_drop = {
        "Admission grade": 115.0,
        "Age at enrollment": 32,
        "Course": 9991,
        "Curricular units 1st sem (enrolled)": 6,
        "Curricular units 1st sem (approved)": 0,
        "Curricular units 1st sem (grade)": 0.0,
        "Curricular units 2nd sem (enrolled)": 6,
        "Curricular units 2nd sem (approved)": 0,
        "Curricular units 2nd sem (grade)": 0.0,
        "Debtor": 1,
        "Tuition fees up to date": 0,
        "Scholarship holder": 0,
        "Gender": 1,
    }
    r_drop = client.post("/predict", json=payload_drop)
    assert r_drop.status_code == 200
    assert r_drop.json()["prediction"] == "Dropout"


def test_api_rejects_invalid_inputs():
    client = TestClient(app)

    # Out-of-range age
    r1 = client.post("/predict", json={"Age at enrollment": 5})
    assert r1.status_code == 422

    # Approved units exceeding enrolled units
    r2 = client.post("/predict", json={
        "Curricular units 1st sem (enrolled)": 3,
        "Curricular units 1st sem (approved)": 6,
    })
    assert r2.status_code == 422
