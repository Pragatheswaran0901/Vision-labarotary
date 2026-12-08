"""Live image classification inference service using the canonical preprocessing pipeline."""

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import keras
import numpy as np

from app.core.config import settings
from app.core.database import db
from app.core.logging import get_logger
from app.schemas.prediction import PredictionHistoryItem, PredictionResponse
from app.services.model_service import verify_model_architecture
from app.services.preprocessing import preprocess_image_bytes
from app.services.training_service import training_service

logger = get_logger(__name__)


class PredictionService:
    """Executes real TensorFlow inference on uploaded images and logs inference history."""

    def predict(
        self,
        raw_bytes: bytes,
        filename: str,
        experiment_id: Optional[str] = None,
    ) -> PredictionResponse:
        if len(raw_bytes) > settings.MAX_IMAGE_UPLOAD_BYTES:
            raise ValueError(
                f"Image exceeds maximum upload size of {settings.MAX_IMAGE_UPLOAD_BYTES // (1024 * 1024)} MB."
            )

        tensor, _, info = preprocess_image_bytes(
            raw_bytes=raw_bytes,
            label=None,
            allowed_extensions=settings.ALLOWED_INFERENCE_EXTENSIONS,
            filename=filename,
        )

        exp_row = training_service.resolve_experiment(experiment_id, require_checkpoint=True)
        exp_id = exp_row["experiment_id"]
        checkpoint_path = Path(exp_row["checkpoint_path"])

        batch = np.expand_dims(tensor, axis=0)
        model = keras.models.load_model(checkpoint_path)
        try:
            verify_model_architecture(model)
            start = time.perf_counter()
            prob = float(model.predict(batch, verbose=0)[0][0])
            inference_ms = round((time.perf_counter() - start) * 1000.0, 3)
        finally:
            keras.backend.clear_session()

        dog_prob = round(float(np.clip(prob, 0.0, 1.0)), 6)
        cat_prob = round(1.0 - dog_prob, 6)
        threshold = settings.CLASSIFICATION_THRESHOLD
        predicted_class = "Dog" if dog_prob >= threshold else "Cat"

        prediction_id = f"pred_{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(timezone.utc).isoformat()
        safe_name = Path(filename).name

        db.execute(
            """
            INSERT INTO predictions (
                prediction_id, experiment_id, filename, predicted_class,
                dog_probability, cat_probability, threshold, inference_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prediction_id,
                exp_id,
                safe_name,
                predicted_class,
                dog_prob,
                cat_prob,
                threshold,
                inference_ms,
                created_at,
            ),
        )

        logger.info(
            "Inference %s on '%s' -> %s (P(Dog)=%.4f, %.2f ms)",
            prediction_id,
            safe_name,
            predicted_class,
            dog_prob,
            inference_ms,
        )
        return PredictionResponse(
            prediction_id=prediction_id,
            experiment_id=exp_id,
            filename=safe_name,
            predicted_class=predicted_class,
            dog_probability=dog_prob,
            cat_probability=cat_prob,
            threshold=threshold,
            inference_ms=inference_ms,
            image_width=info.width,
            image_height=info.height,
            created_at=created_at,
        )

    def list_history(self, limit: int = 30) -> List[PredictionHistoryItem]:
        rows = db.fetch_all(
            """
            SELECT prediction_id, experiment_id, filename, predicted_class,
                   dog_probability, cat_probability, threshold, inference_ms, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [PredictionHistoryItem(**r) for r in rows]


prediction_service = PredictionService()
