"""Automated tests for Task 3: Sentiment Analysis training and FastAPI endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from api import app
from preprocessing import clean_text
from train import run_training_pipeline


def _create_sample_reviews_csv(path: Path) -> Path:
    """Create a small labelled dataset for isolated unit/API tests."""
    pos_samples = [
        "Absolutely wonderful movie, brilliant acting and heartwarming story.",
        "Loved every minute of this film! Superb direction and great soundtrack.",
        "Fantastic experience, highly recommended to everyone.",
        "A masterpiece of modern cinema with outstanding performances.",
        "Great pacing, funny dialogue, and an unforgettable ending.",
        "Truly inspiring and deeply moving movie.",
        "Amazing cinematography and remarkable lead performance.",
        "Best movie I have watched all year, five stars!",
        "Charming, uplifting, and brilliantly written script.",
        "An enjoyable and thrilling adventure from start to finish.",
    ]
    neg_samples = [
        "Terrible movie, boring plot and awful acting throughout.",
        "Complete waste of time. Predictable story and weak dialogue.",
        "Disappointing from beginning to end, poorly directed.",
        "Horrible pacing, wooden characters, and a nonsensical ending.",
        "I hated this film, it was painful to sit through.",
        "Dull, uninspired, and utterly forgettable garbage.",
        "Bad screenplay and terrible editing ruined the whole movie.",
        "Not worth watching. Very frustrating and poorly made.",
        "One of the worst movies ever made, completely lifeless.",
        "Awful soundtrack and laughable performances.",
    ]
    rows = [{"review": t, "label": 1, "sentiment": "pos"} for t in pos_samples] + [
        {"review": t, "label": 0, "sentiment": "neg"} for t in neg_samples
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_clean_text_removes_html_and_preserves_negations() -> None:
    raw = "<br />This isn't good! Visit https://example.com   now."
    cleaned = clean_text(raw)
    assert "<br" not in cleaned
    assert "https" not in cleaned
    assert "isn't" in cleaned


def test_training_and_api_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "results").mkdir()
    csv_path = _create_sample_reviews_csv(tmp_path / "data" / "reviews.csv")

    metrics = run_training_pipeline(
        project_root=tmp_path,
        data_path=csv_path,
        max_features=1000,
        min_df=1,
    )
    assert (tmp_path / "models" / "sentiment_model.joblib").exists()
    assert (tmp_path / "models" / "tfidf_vectorizer.joblib").exists()
    assert 0.0 <= metrics["accuracy"] <= 1.0

    monkeypatch.setenv("SENTIMENT_MODELS_DIR", str(tmp_path / "models"))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["vectorizer_loaded"] is True
        assert "models" not in str(body).lower() or "model_loaded" in body

        pos_resp = client.post(
            "/predict",
            json={"text": "Brilliant acting and a wonderful, heartwarming movie!"},
        )
        assert pos_resp.status_code == 200
        pos_data = pos_resp.json()
        assert pos_data["sentiment"] == "positive"
        assert 0.5 <= pos_data["confidence"] <= 1.0
        assert pos_data["confidence_metric"] == "predicted_class_probability"

        neg_resp = client.post(
            "/predict",
            json={"text": "Terrible, boring waste of time with awful acting."},
        )
        assert neg_resp.status_code == 200
        neg_data = neg_resp.json()
        assert neg_data["sentiment"] == "negative"
        assert 0.5 <= neg_data["confidence"] <= 1.0

        # Invalid & empty inputs
        assert client.post("/predict", json={"text": ""}).status_code == 422
        assert client.post("/predict", json={"text": "   \n\t  "}).status_code == 422
        assert client.post("/predict", json={"text": "<br /> !!! ???"}).status_code == 422
        assert client.post("/predict", json={}).status_code == 422
