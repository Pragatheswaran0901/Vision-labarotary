"""Common API response schemas."""

from typing import Optional

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    """Structured error payload returned for all API errors."""

    error: str
    detail: str
    status_code: int
    timestamp: str


class HealthResponse(BaseModel):
    """System health and runtime environment status."""

    status: str
    service: str
    version: str
    python_version: str
    tensorflow_version: str
    keras_version: str
    numpy_version: str
    gpu_available: bool
    database_ok: bool
    active_dataset_id: Optional[str] = None
    latest_experiment_id: Optional[str] = None
    timestamp: str
