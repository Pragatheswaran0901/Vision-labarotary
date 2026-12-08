"""Milestone 2 API integration tests covering all REST and WebSocket endpoints."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import settings
from app.core.database import db
from app.main import create_app
from app.services.training_service import training_service


def _img_bytes(seed: int, is_dog: bool) -> bytes:
    rng = np.random.default_rng(seed)
    base = np.zeros((64, 64, 3), dtype=np.uint8)
    base[:, :, 0 if is_dog else 2] = 195
    noise = rng.integers(0, 35, size=(64, 64, 3), dtype=np.uint8)
    arr = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def api_client(tmp_path: Path):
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
    settings.DB_PATH = settings.STORAGE_DIR / "test_api.db"
    settings.ensure_directories()
    db.set_db_path(settings.DB_PATH)
    db.init_db()

    app = create_app()
    with TestClient(app) as client:
        yield client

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


def test_full_api_lifecycle(api_client: TestClient) -> None:
    # 1. Empty dashboard & architecture before dataset/training
    dash_empty = api_client.get("/api/dashboard/overview")
    assert dash_empty.status_code == 200
    assert dash_empty.json()["dataset"]["available"] is False
    assert dash_empty.json()["model"]["available"] is False

    # Missing model returns 404 cleanly
    assert api_client.get("/api/evaluate").status_code == 404

    # Architecture & convolution simulator
    arch_resp = api_client.get("/api/model/architecture")
    assert arch_resp.status_code == 200
    arch = arch_resp.json()
    assert arch["conv2d_layer_count"] == 3
    assert arch["trainable_params"] == 4_287_809
    assert arch["verified"] is True

    sim_resp = api_client.post(
        "/api/model/simulate-convolution",
        json={
            "input_matrix": [[1, 1, 1, 1], [1, 2, 2, 1], [1, 2, 2, 1], [1, 1, 1, 1]],
            "kernel": [[1, 0, -1], [1, 0, -1], [1, 0, -1]],
            "padding": "valid",
            "apply_relu": True,
            "apply_max_pool": True,
        },
    )
    assert sim_resp.status_code == 200
    assert len(sim_resp.json()["steps"]) == 4

    # 2. Upload ZIP dataset
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        for i in range(15):
            zf.writestr(f"dataset/Cat/c_{i:02d}.png", _img_bytes(10 + i, False))
            zf.writestr(f"dataset/Dog/d_{i:02d}.png", _img_bytes(200 + i, True))

    up_resp = api_client.post(
        "/api/dataset/upload",
        files={"file": ("cats_dogs.zip", zbuf.getvalue(), "application/zip")},
        data={"attribution": "Synthetic API Test"},
    )
    assert up_resp.status_code == 201
    ds_id = up_resp.json()["dataset_id"]

    assert api_client.get("/api/dataset/overview").status_code == 200
    imgs_resp = api_client.get(f"/api/dataset/images?dataset_id={ds_id}&page=1&page_size=5")
    assert imgs_resp.status_code == 200
    first_img_id = imgs_resp.json()["items"][0]["image_id"]
    assert api_client.get(f"/api/dataset/images/{ds_id}/{first_img_id}/file").status_code == 200
    assert api_client.get("/api/dataset/splits").json()["leakage_free"] is True
    assert api_client.post("/api/dataset/validate").json()["valid"] is True
    assert api_client.get("/api/dataset/manifest").status_code == 200

    # 3. Start training & stream WS
    train_resp = api_client.post(
        "/api/train/start",
        json={
            "dataset_id": ds_id,
            "epochs": 2,
            "batch_size": 8,
            "learning_rate": 0.001,
            "early_stopping_patience": 3,
            "random_seed": 42,
            "data_augmentation": False,
        },
    )
    assert train_resp.status_code == 202
    exp_id = train_resp.json()["experiment_id"]

    with api_client.websocket_connect(f"/ws/training/{exp_id}") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        if snap["status"] not in ("completed", "stopped", "failed"):
            while True:
                msg = ws.receive_json()
                if msg.get("type") in ("training_finished", "training_failed"):
                    break

    training_service.wait_for_completion(timeout=60.0)
    assert api_client.get(f"/api/train/status?experiment_id={exp_id}").json()["status"] == "completed"
    assert len(api_client.get(f"/api/train/history?experiment_id={exp_id}").json()["history"]) == 2
    assert len(api_client.get("/api/experiments").json()["experiments"]) == 1

    # 4. Evaluate on untouched test set
    eval_resp = api_client.get(f"/api/evaluate?experiment_id={exp_id}")
    assert eval_resp.status_code == 200
    assert eval_resp.json()["evaluated_split"] == "test"
    assert api_client.get(f"/api/evaluate/confusion-matrix?experiment_id={exp_id}").status_code == 200
    assert api_client.get(f"/api/evaluate/roc?experiment_id={exp_id}").status_code == 200
    assert api_client.get(f"/api/evaluate/misclassified?experiment_id={exp_id}").status_code == 200

    # 5. Live prediction (valid + invalid file check)
    probe = _img_bytes(777, True)
    pred_resp = api_client.post(
        "/api/predict",
        files={"file": ("dog.png", probe, "image/png")},
        data={"experiment_id": exp_id},
    )
    assert pred_resp.status_code == 200
    assert pred_resp.json()["predicted_class"] in ("Cat", "Dog")
    assert len(api_client.get("/api/predict/history").json()["items"]) == 1

    bad_pred = api_client.post(
        "/api/predict",
        files={"file": ("bad.txt", b"not-an-image", "text/plain")},
    )
    assert bad_pred.status_code == 400

    # 6. Explainability (Grad-CAM & Feature Maps)
    gcam_resp = api_client.post(
        "/api/explain/gradcam",
        files={"file": ("dog.png", probe, "image/png")},
        data={"target_class": "Cat", "experiment_id": exp_id},
    )
    assert gcam_resp.status_code == 200
    assert gcam_resp.json()["target_class"] == "Cat"
    assert gcam_resp.json()["target_layer"] == "conv2d_3"

    fmap_resp = api_client.post(
        "/api/explain/feature-maps",
        files={"file": ("dog.png", probe, "image/png")},
        data={"layer_name": "conv2d_2", "limit": "6", "experiment_id": exp_id},
    )
    assert fmap_resp.status_code == 200
    assert fmap_resp.json()["total_filters"] == 64
    assert len(fmap_resp.json()["filters"]) == 6

    # 7. Reports (PDF, CSV, JSON)
    pdf_resp = api_client.get(f"/api/reports/pdf?experiment_id={exp_id}")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF")

    csv_resp = api_client.get(f"/api/reports/csv?experiment_id={exp_id}")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]

    json_resp = api_client.get(f"/api/reports/json?experiment_id={exp_id}")
    assert json_resp.status_code == 200
    assert json_resp.json()["experiment"]["experiment_id"] == exp_id

    # 8. Populated dashboard
    dash_pop = api_client.get("/api/dashboard/overview").json()
    assert dash_pop["dataset"]["available"] is True
    assert dash_pop["model"]["available"] is True
    assert dash_pop["latest_test_metrics"] is not None
