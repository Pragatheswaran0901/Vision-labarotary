"""Grad-CAM and intermediate feature map explainability routes."""

from typing import Optional

from fastapi import APIRouter, File, Form, UploadFile

from app.api.errors import translate_service_error
from app.schemas.explainability import FeatureMapsResponse, GradCamResponse
from app.services.explainability_service import explainability_service

router = APIRouter(prefix="/api/explain", tags=["Explainability"])


@router.post("/gradcam", response_model=GradCamResponse)
async def explain_gradcam(
    file: UploadFile = File(...),
    target_class: Optional[str] = Form(default=None),
    experiment_id: Optional[str] = Form(default=None),
) -> GradCamResponse:
    """Compute genuine Grad-CAM from conv2d_3 pre-sigmoid logits for Cat or Dog."""
    try:
        raw_bytes = await file.read()
        return explainability_service.generate_gradcam(
            raw_bytes=raw_bytes,
            filename=file.filename or "image.png",
            target_class=target_class,
            experiment_id=experiment_id,
        )
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.post("/feature-maps", response_model=FeatureMapsResponse)
async def explain_feature_maps(
    file: UploadFile = File(...),
    layer_name: str = Form(default="conv2d_1"),
    start_filter: int = Form(default=0),
    limit: int = Form(default=16),
    selected_filter_index: Optional[int] = Form(default=None),
    experiment_id: Optional[str] = Form(default=None),
) -> FeatureMapsResponse:
    """Extract real intermediate activation maps from conv2d_1, conv2d_2, or conv2d_3."""
    try:
        raw_bytes = await file.read()
        return explainability_service.extract_feature_maps(
            raw_bytes=raw_bytes,
            filename=file.filename or "image.png",
            layer_name=layer_name,
            start_filter=start_filter,
            limit=limit,
            selected_filter_index=selected_filter_index,
            experiment_id=experiment_id,
        )
    except Exception as exc:
        raise translate_service_error(exc) from exc
