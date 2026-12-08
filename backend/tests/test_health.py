"""Phase 2 foundation and health endpoint tests."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.database import db
from app.main import create_app


def test_config_invariants() -> None:
    assert (settings.IMAGE_WIDTH, settings.IMAGE_HEIGHT, settings.IMAGE_CHANNELS) == (128, 128, 3)
    assert settings.CLASS_NAMES == ("Cat", "Dog")
    assert settings.CLASSIFICATION_THRESHOLD == 0.5
    assert settings.EXPECTED_CONV_LAYERS == 3
    assert settings.EXPECTED_TRAINABLE_PARAMS == 4_287_809
    assert abs(settings.TRAIN_RATIO + settings.VAL_RATIO + settings.TEST_RATIO - 1.0) < 1e-9
    assert settings.SPLIT_RANDOM_STATE == 42


def test_health_endpoint_and_database_init(tmp_path: Path) -> None:
    db_file = tmp_path / "test_lab.db"
    db.set_db_path(db_file)
    db.init_db()

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["database_ok"] is True
    assert data["python_version"].startswith("3.11")
    assert data["tensorflow_version"]
    assert data["keras_version"].startswith("3.")
    assert data["active_dataset_id"] is None
    assert data["latest_experiment_id"] is None

    # Restore default db path
    db.set_db_path(settings.DB_PATH)
