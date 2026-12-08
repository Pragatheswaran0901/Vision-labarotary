"""Training control and experiment metadata routes."""

from typing import Optional

from fastapi import APIRouter, Query

from app.api.errors import translate_service_error
from app.schemas.training import (
    ExperimentListResponse,
    TrainingHistoryResponse,
    TrainingStartRequest,
    TrainingStatusResponse,
)
from app.services.training_service import training_service

router = APIRouter(prefix="/api", tags=["Training & Experiments"])


@router.post("/train/start", response_model=TrainingStatusResponse, status_code=202)
def start_training(payload: TrainingStartRequest) -> TrainingStatusResponse:
    """Launch non-blocking background TensorFlow/Keras CNN training."""
    try:
        return training_service.start_training(payload)
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.post("/train/stop", response_model=TrainingStatusResponse)
def stop_training() -> TrainingStatusResponse:
    """Safely signal the active training job to stop at the next boundary."""
    try:
        return training_service.stop_training()
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/train/status", response_model=TrainingStatusResponse)
def get_training_status(experiment_id: Optional[str] = Query(default=None)) -> TrainingStatusResponse:
    """Return live or persisted status for the active or specified experiment."""
    try:
        return training_service.get_status(experiment_id=experiment_id)
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/train/history", response_model=TrainingHistoryResponse)
def get_training_history(experiment_id: Optional[str] = Query(default=None)) -> TrainingHistoryResponse:
    """Return epoch-by-epoch training/validation loss and accuracy history."""
    try:
        return training_service.get_history(experiment_id=experiment_id)
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/experiments", response_model=ExperimentListResponse)
def list_experiments() -> ExperimentListResponse:
    """List all persisted training experiments with dataset manifest and metrics."""
    return ExperimentListResponse(experiments=training_service.list_experiments())
