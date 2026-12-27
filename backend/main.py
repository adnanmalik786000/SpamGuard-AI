"""FastAPI backend for SpamGuard AI (advanced version of sultanali543/AI-project)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.text_utils import clean_text, extract_risk_signals
from backend.train import ARTIFACTS_DIR, MODEL_DISPLAY_NAMES, train_and_save

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

ModelChoice = Literal["best", "svc", "complement_nb", "multinomial_nb", "random_forest"]

app = FastAPI(
    title="SpamGuard AI API",
    description="Multi-model SMS & text spam detection API built on top of sultanali543/AI-project.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ModelStore:
    def __init__(self) -> None:
        self.models: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        metrics_path = ARTIFACTS_DIR / "model_metrics.json"
        if not metrics_path.exists():
            self.metadata = train_and_save()
        else:
            self.metadata = json.loads(metrics_path.read_text(encoding="utf-8"))

        self.models = {}
        for key in MODEL_DISPLAY_NAMES:
            model_file = ARTIFACTS_DIR / f"{key}.joblib"
            if model_file.exists():
                self.models[key] = joblib.load(model_file)

        if not self.models:
            self.metadata = train_and_save()
            for key in MODEL_DISPLAY_NAMES:
                self.models[key] = joblib.load(ARTIFACTS_DIR / f"{key}.joblib")


store = ModelStore()


class PredictRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000, description="Text message to classify.")
    model: ModelChoice = Field(default="best", description="Classifier to use for primary verdict.")


class BatchPredictRequest(BaseModel):
    messages: list[str] = Field(..., min_length=1, max_length=100)
    model: ModelChoice = Field(default="best")


class ModelVote(BaseModel):
    id: str
    name: str
    label: Literal["spam", "ham"]
    spam_probability: float


class KeywordImpact(BaseModel):
    token: str
    impact: float
    direction: Literal["spam", "ham"]


class PredictResponse(BaseModel):
    message: str
    cleaned_message: str
    selected_model: str
    selected_model_name: str
    label: Literal["spam", "ham"]
    is_spam: bool
    confidence: float
    spam_probability: float
    risk_level: Literal["Low", "Medium", "High"]
    risk_signals: list[str]
    top_keywords: list[KeywordImpact]
    model_votes: list[ModelVote]
    consensus_spam_count: int
    consensus_total_models: int


def get_keyword_impacts(cleaned: str, limit: int = 8) -> list[KeywordImpact]:
    """Use Multinomial NB log-odds to explain which words in the message drove the decision."""
    pipe = store.models.get("multinomial_nb")
    if not pipe or not cleaned:
        return []
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    feature_names = vec.get_feature_names_out()
    transformed = vec.transform([cleaned])
    nonzero = transformed.nonzero()[1]
    if len(nonzero) == 0:
        return []

    log_odds = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    scored = []
    for idx in nonzero:
        weight = float(log_odds[idx] * transformed[0, idx])
        scored.append(
            KeywordImpact(
                token=str(feature_names[idx]),
                impact=round(abs(weight), 3),
                direction="spam" if weight >= 0 else "ham",
            )
        )
    scored.sort(key=lambda x: x.impact, reverse=True)
    return scored[:limit]


def classify_message(raw_message: str, model_choice: ModelChoice = "best") -> PredictResponse:
    cleaned = clean_text(raw_message)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Message contains no analyzable text.")

    chosen_key = store.metadata["best_model"] if model_choice == "best" else model_choice
    if chosen_key not in store.models:
        raise HTTPException(status_code=404, detail=f"Model '{chosen_key}' not loaded.")

    votes: list[ModelVote] = []
    primary_prob = 0.0
    primary_label = "ham"

    for key, pipe in store.models.items():
        proba = float(pipe.predict_proba([cleaned])[0][1])
        pred = "spam" if proba >= 0.5 else "ham"
        votes.append(
            ModelVote(
                id=key,
                name=MODEL_DISPLAY_NAMES[key],
                label=pred,
                spam_probability=round(proba, 4),
            )
        )
        if key == chosen_key:
            primary_prob = proba
            primary_label = pred

    confidence = primary_prob if primary_label == "spam" else (1.0 - primary_prob)
    if primary_prob >= 0.72:
        risk_level = "High"
    elif primary_prob >= 0.40:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    consensus_spam = sum(1 for v in votes if v.label == "spam")

    return PredictResponse(
        message=raw_message,
        cleaned_message=cleaned,
        selected_model=chosen_key,
        selected_model_name=MODEL_DISPLAY_NAMES[chosen_key],
        label=primary_label,
        is_spam=primary_label == "spam",
        confidence=round(confidence, 4),
        spam_probability=round(primary_prob, 4),
        risk_level=risk_level,
        risk_signals=extract_risk_signals(raw_message),
        top_keywords=get_keyword_impacts(cleaned),
        model_votes=votes,
        consensus_spam_count=consensus_spam,
        consensus_total_models=len(votes),
    )


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "loaded_models": list(store.models.keys()),
        "best_model": store.metadata.get("best_model"),
        "dataset_source": store.metadata.get("dataset_source"),
        "total_samples": store.metadata.get("total_samples"),
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    return store.metadata


@app.post("/api/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    return classify_message(payload.message, payload.model)


@app.post("/api/predict/batch")
def predict_batch(payload: BatchPredictRequest) -> dict[str, Any]:
    items = [classify_message(msg, payload.model) for msg in payload.messages if msg.strip()]
    spam_count = sum(1 for item in items if item.is_spam)
    return {
        "total": len(items),
        "spam_count": spam_count,
        "ham_count": len(items) - spam_count,
        "results": items,
    }


@app.post("/api/retrain")
async def retrain_models(file: UploadFile | None = File(default=None)) -> dict[str, Any]:
    """Retrain all models using an uploaded Kaggle CSV or the built-in dataset."""
    if file is not None:
        if not file.filename or not file.filename.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only .csv files are supported.")
        suffix = ".csv"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        try:
            meta = train_and_save(csv_path=tmp_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Retraining failed: {exc}") from exc
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    else:
        meta = train_and_save()

    store.load()
    return {"status": "retrained", "metadata": meta}


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_frontend() -> FileResponse:
        return FileResponse(str(FRONTEND_DIR / "index.html"))
