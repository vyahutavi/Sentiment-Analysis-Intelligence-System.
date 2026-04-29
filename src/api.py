"""
FastAPI REST Endpoint for real-time sentiment prediction.

Usage:
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    GET  /health          → Health check
    POST /predict         → Single review prediction
    POST /predict/batch   → Batch prediction (list of reviews)
"""

import torch
import logging
from typing import List, Optional
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# --- Global model state (loaded once at startup) ---
_model = None
_tokenizer = None
_device = None

LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}
DEFAULT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment"


def _load_model(model_path: Optional[str] = None):
    """Load model and tokenizer into global state."""
    global _model, _tokenizer, _device
    from transformers import RobertaTokenizer, RobertaForSequenceClassification

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = model_path or DEFAULT_MODEL

    logger.info(f"Loading model: {model_name} on {_device}...")
    _tokenizer = RobertaTokenizer.from_pretrained(model_name)
    _model = RobertaForSequenceClassification.from_pretrained(model_name)
    _model.to(_device)
    _model.eval()
    logger.info("Model loaded successfully.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model at startup, cleanup on shutdown."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    _load_model()
    yield
    logger.info("Shutting down API...")


# --- FastAPI App ---
app = FastAPI(
    title="Sentiment Analysis API",
    description="Real-time sentiment classification using RoBERTa",
    version="2.0.0",
    lifespan=lifespan,
)


# --- Request/Response Models ---
class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Review text to analyze")
    model_path: Optional[str] = Field(None, description="Override model path")


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, description="List of review texts")
    model_path: Optional[str] = Field(None, description="Override model path")


class SentimentResult(BaseModel):
    text: str
    sentiment: str
    confidence: float
    prob_negative: float
    prob_neutral: float
    prob_positive: float
    is_mixed: bool


class BatchResponse(BaseModel):
    results: List[SentimentResult]
    total: int


# --- Inference Logic ---
def _predict_texts(texts: List[str], max_length: int = 128) -> List[dict]:
    """Run inference on a list of texts."""
    if _model is None or _tokenizer is None:
        raise RuntimeError("Model not loaded. Start the server first.")

    inputs = _tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(_device)

    with torch.no_grad():
        outputs = _model(**inputs)

    probs = torch.nn.functional.softmax(outputs.logits, dim=-1).cpu()

    results = []
    for i, text in enumerate(texts):
        prob_neg = round(probs[i][0].item(), 4)
        prob_neu = round(probs[i][1].item(), 4)
        prob_pos = round(probs[i][2].item(), 4)

        confidence, class_idx = torch.max(probs[i], dim=-1)
        sentiment = LABEL_MAP.get(class_idx.item(), "Unknown")

        # Mixed sentiment: top-2 within 10% gap
        sorted_probs = sorted([prob_neg, prob_neu, prob_pos], reverse=True)
        is_mixed = (sorted_probs[0] - sorted_probs[1]) < 0.10

        results.append({
            "text": text,
            "sentiment": sentiment,
            "confidence": round(confidence.item(), 4),
            "prob_negative": prob_neg,
            "prob_neutral": prob_neu,
            "prob_positive": prob_pos,
            "is_mixed": is_mixed,
        })

    return results


# --- Endpoints ---
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": _model is not None,
        "device": str(_device) if _device else None,
    }


@app.post("/predict", response_model=SentimentResult)
async def predict_single(request: PredictRequest):
    """Predict sentiment for a single review."""
    try:
        if request.model_path and request.model_path != DEFAULT_MODEL:
            _load_model(request.model_path)

        results = _predict_texts([request.text])
        return results[0]
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(request: BatchPredictRequest):
    """Predict sentiment for a batch of reviews."""
    try:
        if request.model_path and request.model_path != DEFAULT_MODEL:
            _load_model(request.model_path)

        results = _predict_texts(request.texts)
        return {"results": results, "total": len(results)}
    except Exception as e:
        logger.error(f"Batch prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
