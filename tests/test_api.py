"""Tests for the FastAPI service."""

import pytest
from fastapi.testclient import TestClient

from src.bank_marketing.api import app
from tests.test_train_and_predict import SAMPLE


@pytest.fixture()
def client(trained_env):
    # the with-block runs the startup code that loads the model
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_ok(client):
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability"] <= 1
    assert body["decision"] in ("contact", "do_not_contact")


def test_predict_rejects_bad_age(client):
    bad = {**SAMPLE, "age": 5}
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_rejects_missing_field(client):
    bad = {k: v for k, v in SAMPLE.items() if k != "job"}
    assert client.post("/predict", json=bad).status_code == 422


def test_model_info_and_metrics(client):
    assert "test_metrics" in client.get("/model-info").json()
    client.post("/predict", json=SAMPLE)
    assert client.get("/metrics").json()["requests"] >= 1


def test_home_redirects_to_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/docs"
