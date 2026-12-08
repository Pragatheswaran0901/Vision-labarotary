"""Phase 6 tests: real-time WebSocket training telemetry and reconnection replay."""

import io
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import settings
from app.core.database import db
from app.main import create_app
from app.schemas.training import TrainingStartRequest
from app.services.dataset_service import DatasetService
from app.services.training_service import training_service


def _make_img(seed: int, is_dog: bool) -> bytes:
    rng = np.random.default_rng(seed)
    base = np.zeros((48, 48, 3), dtype=np.uint8)
    base[:, :, 0 if is_dog else 2] = 190
    noise = rng.integers(0, 35, size=(48, 48, 3), dtype=np.uint8)
    arr = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def ws_env(tmp_path: Path):
    orig_paths = (
        settings.STORAGE_DIR,
        settings.DATASETS_DIR,
        settings.QUARANTINE_DIR,
        settings.MANIFESTS_DIR,
        settings.CHECKPOINTS_DIR,
        settings.REPORTS_DIR,
        settings.DB_PATH,
    )
    settings.STORAGE_DIR = tmp_path / "storage"
    settings.DATASETS_DIR = settings.STORAGE_DIR / "datasets"
    settings.QUARANTINE_DIR = settings.STORAGE_DIR / "quarantine"
    settings.MANIFESTS_DIR = settings.STORAGE_DIR / "manifests"
    settings.CHECKPOINTS_DIR = settings.STORAGE_DIR / "checkpoints"
    settings.REPORTS_DIR = settings.STORAGE_DIR / "reports"
    settings.DB_PATH = settings.STORAGE_DIR / "test_ws.db"
    settings.ensure_directories()
    db.set_db_path(settings.DB_PATH)
    db.init_db()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(10):
            zf.writestr(f"dataset/Cat/cat_{i:02d}.png", _make_img(10 + i, is_dog=False))
            zf.writestr(f"dataset/Dog/dog_{i:02d}.png", _make_img(110 + i, is_dog=True))

    overview = DatasetService().ingest_zip_bytes(buf.getvalue(), source_name="ws_test.zip")
    try:
        yield overview
    finally:
        (
            settings.STORAGE_DIR,
            settings.DATASETS_DIR,
            settings.QUARANTINE_DIR,
            settings.MANIFESTS_DIR,
            settings.CHECKPOINTS_DIR,
            settings.REPORTS_DIR,
            settings.DB_PATH,
        ) = orig_paths
        db.set_db_path(settings.DB_PATH)


def test_websocket_streams_real_training_and_reconnection_replay(ws_env) -> None:
    overview = ws_env
    app = create_app()

    with TestClient(app) as client:
        status = training_service.start_training(
            TrainingStartRequest(
                dataset_id=overview.dataset_id,
                epochs=2,
                batch_size=8,
                learning_rate=1e-3,
                early_stopping_patience=3,
                random_seed=42,
                data_augmentation=False,
            )
        )
        exp_id = status.experiment_id
        assert exp_id is not None

        received: List[Dict[str, Any]] = []
        with client.websocket_connect(f"/ws/training/{exp_id}") as ws:
            # First message is snapshot
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"
            assert snap["experiment_id"] == exp_id

            # Ping/pong check
            ws.send_text("ping")
            while True:
                msg = ws.receive_json()
                if msg.get("type") == "pong":
                    continue
                received.append(msg)
                if msg.get("type") == "training_finished":
                    break

        training_service.wait_for_completion(timeout=60.0)

        epoch_msgs = [m for m in received if m.get("type") == "epoch_end"]
        # In case epoch 1 finished before WS connected, at least 1 or 2 streamed + finished
        assert any(m.get("type") == "training_finished" for m in received)
        for m in epoch_msgs:
            for key in (
                "experiment_id",
                "current_epoch",
                "total_epochs",
                "training_loss",
                "validation_loss",
                "training_accuracy",
                "validation_accuracy",
                "elapsed_time",
                "estimated_remaining_time",
                "status",
            ):
                assert key in m

        # Reconnection test: re-connecting replays complete history
        with client.websocket_connect(f"/ws/training/{exp_id}") as ws_reconnected:
            replay = ws_reconnected.receive_json()
            assert replay["type"] == "snapshot"
            assert replay["status"] == "completed"
            assert replay["current_epoch"] == 2
            assert len(replay["history"]) == 2
