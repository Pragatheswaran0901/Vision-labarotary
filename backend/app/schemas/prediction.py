"""Pydantic schemas for live image classification and history."""

from typing import List

from pydantic import BaseModel


class PredictionResponse(BaseModel):
    """Single-image CNN classification result."""

    prediction_id: str
    experiment_id: str
    filename: str
    predicted_class: str
    dog_probability: float
    cat_probability: float
    threshold: float
    inference_ms: float
    image_width: int
    image_height: int
    created_at: str


class PredictionHistoryItem(BaseModel):
    """Stored inference history record."""

    prediction_id: str
    experiment_id: str
    filename: str
    predicted_class: str
    dog_probability: float
    cat_probability: float
    threshold: float
    inference_ms: float
    created_at: str


class PredictionHistoryResponse(BaseModel):
    """Recent live image predictions."""

    items: List[PredictionHistoryItem]
