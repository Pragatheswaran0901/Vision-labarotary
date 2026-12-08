"""Executive dashboard overview service aggregating real dataset, training, and test metrics."""

import json
from typing import Any, Dict

from app.core.config import settings
from app.core.database import db
from app.services.dataset_service import dataset_service
from app.services.training_service import training_service


def get_dashboard_overview() -> Dict[str, Any]:
    """Compute live dashboard metrics directly from SQLite and active services."""
    try:
        ds = dataset_service.get_overview()
        dataset_section: Dict[str, Any] = {
            "available": True,
            "dataset_id": ds.dataset_id,
            "version_number": ds.version_number,
            "manifest_hash": ds.manifest_hash,
            "total_images": ds.total_accepted,
            "cat_count": ds.cat_count,
            "dog_count": ds.dog_count,
            "train_count": ds.train_count,
            "val_count": ds.val_count,
            "test_count": ds.test_count,
            "rejected_count": ds.total_rejected,
            "duplicate_count": ds.total_duplicates,
        }
    except LookupError:
        dataset_section = {
            "available": False,
            "dataset_id": None,
            "version_number": None,
            "manifest_hash": None,
            "total_images": 0,
            "cat_count": 0,
            "dog_count": 0,
            "train_count": 0,
            "val_count": 0,
            "test_count": 0,
            "rejected_count": 0,
            "duplicate_count": 0,
        }

    train_status = training_service.get_status()
    experiments = training_service.list_experiments()

    latest_eval_row = db.fetch_one(
        """
        SELECT experiment_id, test_metrics_json, val_metrics_json, checkpoint_path, status
        FROM experiments
        WHERE test_metrics_json IS NOT NULL AND test_metrics_json != '{}'
        ORDER BY created_at DESC LIMIT 1
        """
    )
    latest_test_metrics = json.loads(latest_eval_row["test_metrics_json"]) if latest_eval_row else None

    trained_model_row = db.fetch_one(
        """
        SELECT experiment_id, status, checkpoint_path
        FROM experiments
        WHERE status IN ('completed', 'stopped')
        ORDER BY created_at DESC LIMIT 1
        """
    )

    return {
        "dataset": dataset_section,
        "model": {
            "available": trained_model_row is not None,
            "status": "trained" if trained_model_row else "untrained",
            "latest_experiment_id": trained_model_row["experiment_id"] if trained_model_row else None,
            "parameter_count": settings.EXPECTED_TRAINABLE_PARAMS,
            "conv_layers": settings.EXPECTED_CONV_LAYERS,
        },
        "training": train_status.model_dump(),
        "latest_test_metrics": latest_test_metrics,
        "recent_experiments": [e.model_dump() for e in experiments[:8]],
        "system_health": {
            "database_ok": db.check_health(),
            "backend_status": "healthy",
        },
    }
