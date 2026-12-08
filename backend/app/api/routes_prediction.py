"""Live single-image classification and inference history routes."""

from typing import Optional

from fastapi import APIRouter, File, Form, Query, UploadFile

from app.api.errors import translate_service_error
from app.schemas.prediction import PredictionHistoryResponse, PredictionResponse
from app.services.prediction_service import prediction_service

router = APIRouter(prefix="/api/predict", tags=["Prediction"])


@router.post("", response_model=PredictionResponse)
async def predict_image(
    file: UploadFile = File(...),
    experiment_id: Optional[str] = Form(default=None),
) -> PredictionResponse:
    """Run real TensorFlow inference on a single uploaded PNG/JPEG image."""
    try:
        raw_bytes = await file.read()
        return prediction_service.predict(
            raw_bytes=raw_bytes,
            filename=file.filename or "upload.png",
            experiment_id=experiment_id,
        )
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/history", response_model=PredictionHistoryResponse)
def get_prediction_history(limit: int = Query(default=30, ge=1, le=200)) -> PredictionHistoryResponse:
    """Return recent live classification results."""
    return PredictionHistoryResponse(items=prediction_service.list_history(limit=limit))
