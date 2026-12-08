"""Health endpoint."""

import platform
from datetime import datetime, timezone

import keras
import numpy as np
import tensorflow as tf
from fastapi import APIRouter

from app.core.config import settings
from app.core.database import db
from app.schemas.common import HealthResponse

router = APIRouter(prefix="/api", tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Return backend runtime, TensorFlow/Keras, and database health status."""
    database_ok = db.check_health()
    active_dataset = (
        db.fetch_one("SELECT dataset_id FROM datasets WHERE is_active = 1 LIMIT 1")
        if database_ok
        else None
    )
    latest_experiment = (
        db.fetch_one("SELECT experiment_id FROM experiments ORDER BY created_at DESC LIMIT 1")
        if database_ok
        else None
    )
    gpus = tf.config.list_physical_devices("GPU")

    return HealthResponse(
        status="healthy" if database_ok else "degraded",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        python_version=platform.python_version(),
        tensorflow_version=tf.__version__,
        keras_version=keras.__version__,
        numpy_version=np.__version__,
        gpu_available=len(gpus) > 0,
        database_ok=database_ok,
        active_dataset_id=active_dataset["dataset_id"] if active_dataset else None,
        latest_experiment_id=latest_experiment["experiment_id"] if latest_experiment else None,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
