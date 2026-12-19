"""FastAPI service for Fake Reviews Detection.

Run locally:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000 (web demo) or http://127.0.0.1:8000/docs (Swagger).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import clean, ensure_nltk, preprocess  # noqa: E402

MODELS = ROOT / "models"
STATIC = Path(__file__).parent / "static"
TOKEN = re.compile(r"(?u)\b\w\w+\b")

app = FastAPI(
    title="Fake Reviews Detection API",
    description="Detects computer-generated (fake) vs. original (real) product reviews. "
                "Trained on 40k labelled Amazon reviews (Salminen et al., Kaggle).",
    version="2.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ---------------------------------------------------------------- model registry
REGISTRY: dict[str, dict] = {}
METRICS = json.loads((ROOT / "reports" / "metrics.json").read_text()) if (ROOT / "reports" / "metrics.json").exists() else {}


def _load_classical():
    for key, fname in [("linear_svm", "tfidf_svm.joblib"), ("logistic_regression", "tfidf_logreg.joblib")]:
        path = MODELS / fname
        if path.exists():
            bundle = joblib.load(path)
            REGISTRY[key] = {"kind": "sklearn", **bundle}


def _load_deep():
    """Deep models are optional: they need TensorFlow (set LOAD_DEEP_MODELS=1)."""
    if os.getenv("LOAD_DEEP_MODELS", "0") != "1":
        return
    try:
        from tensorflow import keras
    except ImportError:
        return
    ensure_nltk()
    meta = json.loads((MODELS / "vocab.json").read_text())
    for key in ["bilstm", "cnn", "rnn"]:
        path = MODELS / f"{key}.keras"
        if path.exists():
            REGISTRY[key] = {"kind": "keras", "model": keras.models.load_model(path, compile=False),
                             "vocab": meta["vocab"], "max_len": meta["max_len"]}


_load_classical()
_load_deep()
DEFAULT_MODEL = "linear_svm"


def _explain(text: str, top: int = 8) -> list[dict]:
    """Per-word contributions from the logistic regression (positive = looks fake)."""
    bundle = REGISTRY.get("logistic_regression")
    if not bundle:
        return []
    pipe = bundle["pipeline"]
    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = tfidf.transform([clean(text)])
    contrib = x.multiply(clf.coef_[0]).tocsr()
    names = tfidf.get_feature_names_out()
    items = sorted(zip(contrib.indices, contrib.data), key=lambda t: -abs(t[1]))[:top]
    return [{"term": names[i], "weight": round(float(v), 4)} for i, v in items]


def _highlights(text: str) -> list[dict]:
    """Split the original text into words and give each a score (positive = pushes towards fake).
    Bigram contributions are shared between their two words."""
    bundle = REGISTRY.get("logistic_regression")
    if not bundle:
        return []
    pipe = bundle["pipeline"]
    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = tfidf.transform([clean(text)]).tocsr()
    names = tfidf.get_feature_names_out()
    gram = {names[i]: float(v * clf.coef_[0][i]) for i, v in zip(x.indices, x.data)}
    parts = re.split(r"(\s+)", text)
    toks_per_part = [TOKEN.findall(clean(p)) if p.strip() else [] for p in parts]
    flat = [(pi, t) for pi, ts in enumerate(toks_per_part) for t in ts]
    score = [0.0] * len(parts)
    for k, (pi, t) in enumerate(flat):
        score[pi] += gram.get(t, 0.0)
        if k + 1 < len(flat):
            g = gram.get(f"{t} {flat[k + 1][1]}", 0.0) / 2
            score[pi] += g
            score[flat[k + 1][0]] += g
    return [{"w": p, "s": round(s, 4)} for p, s in zip(parts, score)]


def _predict_proba(text: str, model: str) -> float:
    bundle = REGISTRY[model]
    if bundle["kind"] == "sklearn":
        return float(bundle["pipeline"].predict_proba([clean(text)])[0, 1])
    vocab, max_len = bundle["vocab"], bundle["max_len"]
    ids = [vocab.get(w, 1) for w in preprocess(text).split()][:max_len]
    arr = np.zeros((1, max_len), dtype="int32")
    arr[0, : len(ids)] = ids
    return float(bundle["model"].predict(arr, verbose=0)[0, 0])


# ---------------------------------------------------------------- schemas
class ReviewIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=5000, examples=["Love this! Well made, sturdy, and very comfortable. I love it!"])
    model: str | None = Field(None, description="Model key from /api/models. Defaults to linear_svm.")


class BatchIn(BaseModel):
    reviews: list[str] = Field(..., min_length=1, max_length=100)
    model: str | None = None


class Prediction(BaseModel):
    label: Literal["fake", "real"]
    fake_probability: float
    confidence: float
    model: str
    top_terms: list[dict] = []
    highlights: list[dict] = []


def _run(text: str, model: str | None, explain: bool = True) -> Prediction:
    model = model or DEFAULT_MODEL
    if model not in REGISTRY:
        raise HTTPException(404, f"Unknown model '{model}'. Available: {sorted(REGISTRY)}")
    if not TOKEN.search(clean(text)):
        raise HTTPException(422, "Review has no words to analyse.")
    p = _predict_proba(text, model)
    return Prediction(label="fake" if p >= 0.5 else "real", fake_probability=round(p, 4),
                      confidence=round(max(p, 1 - p), 4), model=model,
                      top_terms=_explain(text) if explain else [],
                      highlights=_highlights(text) if explain else [])


# ---------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    return {"status": "ok", "models_loaded": sorted(REGISTRY)}


@app.get("/api/models")
def models():
    return {"default": DEFAULT_MODEL, "loaded": sorted(REGISTRY), "test_metrics": METRICS}


@app.post("/api/predict", response_model=Prediction)
def predict(body: ReviewIn):
    return _run(body.text, body.model)


@app.post("/api/predict/batch", response_model=list[Prediction])
def predict_batch(body: BatchIn):
    return [_run(t, body.model, explain=False) for t in body.reviews]


if STATIC.exists():
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")
