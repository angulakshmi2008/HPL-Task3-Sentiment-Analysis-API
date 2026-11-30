"""FastAPI REST service exposing the trained Sentiment Analysis model."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict

import joblib
from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator

try:
    from .preprocessing import clean_text
except ImportError:
    from preprocessing import clean_text

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class PredictRequest(BaseModel):
    """Input payload schema for sentiment prediction."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Review text to classify as positive or negative.",
        json_schema_extra={"example": "An extraordinary film with brilliant acting and a moving story."},
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Review text must not be empty or whitespace only.")
        return value


class SentimentScores(BaseModel):
    """Class probability breakdown."""

    negative: float
    positive: float


class PredictResponse(BaseModel):
    """Output payload schema for sentiment prediction."""

    sentiment: str
    confidence: float
    confidence_metric: str = "predicted_class_probability"
    scores: SentimentScores


class HealthResponse(BaseModel):
    """Health check response without exposing internal file paths."""

    status: str
    model_loaded: bool
    vectorizer_loaded: bool
    model_type: str


def load_artifacts(models_dir: Path | None = None) -> tuple[object, object]:
    """Load pre-trained sentiment classifier and TF-IDF vectorizer from disk."""
    base = models_dir or Path(os.environ.get("SENTIMENT_MODELS_DIR", DEFAULT_MODELS_DIR))
    model_path = base / "sentiment_model.joblib"
    vec_path = base / "tfidf_vectorizer.joblib"

    if not model_path.exists() or not vec_path.exists():
        raise FileNotFoundError(
            "Pre-trained model artifacts are missing. Train the model before starting the API."
        )

    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    return model, vectorizer


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load serialized model and vectorizer once at API startup."""
    model, vectorizer = load_artifacts()
    app.state.model = model
    app.state.vectorizer = vectorizer
    yield


app = FastAPI(
    title="HPL Sentiment Analysis API",
    description=(
        "REST API for binary sentiment classification (positive/negative) "
        "powered by TF-IDF and Logistic Regression."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, summary="Service health check")
def health_check(request: Request) -> HealthResponse:
    """Verify service availability and confirm model artifacts are loaded."""
    model = getattr(request.app.state, "model", None)
    vectorizer = getattr(request.app.state, "vectorizer", None)
    ready = model is not None and vectorizer is not None
    if not ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Sentiment model artifacts are not loaded.",
        )
    return HealthResponse(
        status="ok",
        model_loaded=True,
        vectorizer_loaded=True,
        model_type="LogisticRegression + TfidfVectorizer",
    )


@app.post("/predict", response_model=PredictResponse, summary="Predict review sentiment")
def predict_sentiment(payload: PredictRequest, request: Request) -> PredictResponse:
    """Predict whether the submitted review text is positive or negative."""
    model = getattr(request.app.state, "model", None)
    vectorizer = getattr(request.app.state, "vectorizer", None)
    if model is None or vectorizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Sentiment model artifacts are not loaded.",
        )

    cleaned = clean_text(payload.text)
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Review text contains no valid alphanumeric tokens after preprocessing.",
        )

    features = vectorizer.transform([cleaned])
    probs = model.predict_proba(features)[0]
    neg_prob = float(probs[0])
    pos_prob = float(probs[1])
    is_positive = pos_prob >= neg_prob
    sentiment = "positive" if is_positive else "negative"
    confidence = pos_prob if is_positive else neg_prob

    return PredictResponse(
        sentiment=sentiment,
        confidence=round(confidence, 6),
        scores=SentimentScores(
            negative=round(neg_prob, 6),
            positive=round(pos_prob, 6),
        ),
    )
