import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import PredictRequest, PredictResponse, DiseaseScore
from . import predictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("genrare.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load or train model at startup
    logger.info("Loading GenRARE ML model…")
    try:
        predictor.load_or_train()
        logger.info("Model ready ✓")
    except Exception as e:
        logger.error(f"Model load/train failed: {e}")
        raise
    yield


app = FastAPI(
    title="GenRARE ML Service",
    description="Random Forest classifier for rare genetic disease prediction in African populations",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restricted by Railway API via Bearer auth
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": predictor.model is not None,
        "n_diseases": len(predictor.idx_to_disease),
        "n_hpo_features": len(predictor.hpo_to_idx),
        "model_version": predictor.MODEL_VERSION,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if not request.symptoms:
        raise HTTPException(status_code=400, detail="symptoms list is required")

    if predictor.model is None:
        raise HTTPException(status_code=503, detail="Model not ready")

    try:
        results = predictor.predict(request.symptoms, top_k=5)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")

    predictions = [
        DiseaseScore(
            disease=r["disease"],
            confidence=r["confidence"],
            african_relevance=r["african_relevance"],
            hpo_codes=r["hpo_codes"],
        )
        for r in results
    ]

    return PredictResponse(
        predictions=predictions,
        model_version=predictor.MODEL_VERSION,
    )
