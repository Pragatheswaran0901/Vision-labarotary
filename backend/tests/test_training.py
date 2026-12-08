"""Phase 5 tests: real TensorFlow training lifecycle, checkpoints, augmentation, stop, and persistence."""

import io
import threading
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import keras
import numpy as np
import pytest
from PIL import Image

from app.core.config import settings
from app.core.database import db
from app.schemas.training import TrainingStartRequest
from app.services.dataset_service import DatasetService
from app.services.model_service import verify_model_architecture
from app.services.training_service import TrainingService


def _make_class_image_bytes(seed: int, is_dog: bool) -> bytes:
    rng = np.random.default_rng(seed)
    base = np.zeros((64, 64, 3), dtype=np.uint8)
    if is_dog:
        base[:, :, 0] = 180
        base[:, :, 2] = 60
    else:
        base[:, :, 2] = 180
        base[:, :, 0] = 60
    noise = rng.integers(0, 40, size=(64, 64, 3), dtype=np.uint8)
    arr = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def training_env(tmp_path: Path):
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
    settings.DB_PATH = settings.STORAGE_DIR / "test_training.db"
    settings.ensure_directories()
    db.set_db_path(settings.DB_PATH)
    db.init_db()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(10):
            zf.writestr(f"dataset/Cat/cat_{i:02d}.png", _make_class_image_bytes(100 + i, is_dog=False))
            zf.writestr(f"dataset/Dog/dog_{i:02d}.png", _make_class_image_bytes(200 + i, is_dog=True))

    ds_overview = DatasetService().ingest_zip_bytes(buf.getvalue(), source_name="synth_train.zip")
    try:
        yield ds_overview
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


def test_training_lifecycle_checkpoint_and_history(training_env) -> None:
    ds_overview = training_env
    service = TrainingService()
    events: List[Dict[str, Any]] = []
    service.register_listener(events.append)

    req = TrainingStartRequest(
        dataset_id=ds_overview.dataset_id,
        epochs=2,
        batch_size=8,
        learning_rate=1e-3,
        early_stopping_patience=3,
        random_seed=42,
        data_augmentation=True,
    )
    initial_status = service.start_training(req)
    assert initial_status.status == "running"
    assert initial_status.dataset_id == ds_overview.dataset_id

    final_status = service.wait_for_completion(timeout=90.0)
    assert final_status is not None
    assert final_status.status == "completed"
    assert final_status.current_epoch == 2
    assert final_status.best_epoch in (1, 2)
    assert final_status.latest_metrics is not None
    assert np.isfinite(final_status.latest_metrics.loss)
    assert np.isfinite(final_status.latest_metrics.val_loss)

    ckpt_path = Path(final_status.checkpoint_path)
    assert ckpt_path.exists()
    assert ckpt_path.suffix == ".keras"

    loaded_model = keras.models.load_model(ckpt_path)
    try:
        verify_model_architecture(loaded_model)
    finally:
        keras.backend.clear_session()

    history = service.get_history(final_status.experiment_id)
    assert len(history.history) == 2

    event_types = [e["type"] for e in events]
    assert "training_status" in event_types
    assert event_types.count("epoch_end") == 2
    assert "training_finished" in event_types

    experiments = service.list_experiments()
    assert len(experiments) == 1
    assert experiments[0].dataset_manifest_hash == ds_overview.manifest_hash


def test_stop_training_and_independent_checkpoints(training_env) -> None:
    ds_overview = training_env
    service = TrainingService()

    # Run 1: quick 1-epoch baseline
    r1 = service.start_training(
        TrainingStartRequest(
            dataset_id=ds_overview.dataset_id,
            epochs=1,
            batch_size=8,
            random_seed=42,
            data_augmentation=False,
        )
    )
    s1 = service.wait_for_completion(timeout=90.0)
    assert s1 is not None and s1.status == "completed"
    ckpt1 = Path(s1.checkpoint_path)
    assert ckpt1.exists()

    # Run 2: start 12-epoch run and stop safely after epoch 1 completes
    first_epoch_done = threading.Event()

    def _on_event(payload: Dict[str, Any]) -> None:
        if payload.get("type") == "epoch_end" and payload.get("current_epoch", 0) >= 1:
            first_epoch_done.set()

    service.register_listener(_on_event)
    r2 = service.start_training(
        TrainingStartRequest(
            dataset_id=ds_overview.dataset_id,
            epochs=12,
            batch_size=4,
            random_seed=99,
            data_augmentation=True,
        )
    )
    assert r2.experiment_id != r1.experiment_id
    assert r2.checkpoint_path != r1.checkpoint_path

    # Concurrent start must be rejected
    with pytest.raises(RuntimeError, match="already active"):
        service.start_training(TrainingStartRequest(dataset_id=ds_overview.dataset_id, epochs=1))

    assert first_epoch_done.wait(timeout=60.0)
    stop_resp = service.stop_training()
    assert stop_resp.status in ("stopping", "stopped")

    s2 = service.wait_for_completion(timeout=60.0)
    assert s2 is not None
    assert s2.status == "stopped"
    assert 1 <= s2.current_epoch < 12

    # First checkpoint remains completely untouched
    assert ckpt1.exists()
    assert len(service.list_experiments()) == 2
