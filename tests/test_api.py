import json
from typing import get_args

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import CreditApplication
from src.schema import CATEGORICAL_COLS, EXCLUDED_COLS, TARGET
from src.train import DATA_PATH


@pytest.fixture(scope="module")
def client():
    with TestClient(
        app
    ) as c:  # entering the context runs the lifespan, which loads the model
        yield c


@pytest.fixture
def payload():
    df = pd.read_csv(DATA_PATH).drop(columns=[TARGET] + EXCLUDED_COLS)
    return json.loads(df.head(1).to_json(orient="records"))[0]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_valid_request(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability_bad"] <= 1.0
    assert body["prediction"] in (0, 1)
    assert body["risk"] == ("bad" if body["prediction"] else "good")


def test_prediction_matches_the_model_and_threshold(client, payload):
    model, meta = client.app.state.model, client.app.state.meta
    p = float(model.predict_proba(pd.DataFrame([payload]))[0, 1])
    body = client.post("/predict", json=payload).json()
    assert body["probability_bad"] == pytest.approx(p, abs=1e-4)
    assert body["prediction"] == int(p >= meta["threshold"])


def test_missing_field_is_rejected(client, payload):
    payload.pop("age")
    assert client.post("/predict", json=payload).status_code == 422


def test_unknown_category_is_rejected(client, payload):
    payload["purpose"] = "not-a-real-purpose"
    assert client.post("/predict", json=payload).status_code == 422


def test_out_of_range_number_is_rejected(client, payload):
    payload["duration"] = -5
    assert client.post("/predict", json=payload).status_code == 422


def test_wrong_type_is_rejected(client, payload):
    payload["age"] = "abc"
    assert client.post("/predict", json=payload).status_code == 422


def test_excluded_column_is_rejected(client, payload):
    payload["personal_status"] = "male single"
    assert client.post("/predict", json=payload).status_code == 422


def test_schema_categories_match_the_trained_model(client):
    encoder = client.app.state.model.named_steps["pre"].named_transformers_["cat"]
    learned = dict(zip(CATEGORICAL_COLS, encoder.categories_))
    for col in CATEGORICAL_COLS:
        allowed = set(get_args(CreditApplication.model_fields[col].annotation))
        assert allowed == set(learned[col]), f"{col}: schema and trained model disagree"
