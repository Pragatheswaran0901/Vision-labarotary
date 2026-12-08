"""Model evaluation routes operating strictly on the untouched test split."""

from typing import List, Optional

from fastapi import APIRouter, Query

from app.api.errors import translate_service_error
from app.schemas.evaluation import (
    ConfusionMatrixResponse,
    EvaluationResponse,
    MisclassifiedSample,
    RocCurveResponse,
)
from app.services.evaluation_service import evaluation_service

router = APIRouter(prefix="/api/evaluate", tags=["Evaluation"])


@router.get("", response_model=EvaluationResponse)
def evaluate_model(
    experiment_id: Optional[str] = Query(default=None),
    force: bool = Query(default=False),
) -> EvaluationResponse:
    """Evaluate a trained checkpoint on the untouched test split."""
    try:
        return evaluation_service.evaluate(experiment_id=experiment_id, force_recompute=force)
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/confusion-matrix", response_model=ConfusionMatrixResponse)
def get_confusion_matrix(experiment_id: Optional[str] = Query(default=None)) -> ConfusionMatrixResponse:
    """Return test-set confusion matrix counts."""
    try:
        return evaluation_service.get_confusion_matrix(experiment_id=experiment_id)
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/roc", response_model=RocCurveResponse)
def get_roc_and_pr_curves(experiment_id: Optional[str] = Query(default=None)) -> RocCurveResponse:
    """Return test-set ROC curve, ROC-AUC, and Precision-Recall curve points."""
    try:
        return evaluation_service.get_roc_curves(experiment_id=experiment_id)
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/misclassified", response_model=List[MisclassifiedSample])
def get_misclassified_images(experiment_id: Optional[str] = Query(default=None)) -> List[MisclassifiedSample]:
    """Return all misclassified test-set samples with probabilities and image URLs."""
    try:
        return evaluation_service.get_misclassified(experiment_id=experiment_id)
    except Exception as exc:
        raise translate_service_error(exc) from exc
