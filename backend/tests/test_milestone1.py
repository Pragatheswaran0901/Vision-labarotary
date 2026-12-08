"""Milestone 1 tests: evaluation, prediction, Grad-CAM, feature maps, conv sim, and reporting."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.core.config import settings
from app.core.database import db
from app.schemas.model import ConvolutionSimulationRequest
from app.schemas.training import TrainingStartRequest
from app.services.dashboard_service import get_dashboard_overview
from app.services.dataset_service import DatasetService
from app.services.evaluation_service import evaluation_service
from app.services.explainability_service import explainability_service
from app.services.model_service import simulate_convolution
from app.services.prediction_service import prediction_service
from app.services.report_service import report_service
from app.services.training_service import training_service


def _make_img_bytes(seed: int, is_dog: bool, size: tuple[int, int] = (90, 70)) -> bytes:
    rng = np.random.default_rng(seed)
    base = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    base[:, :, 0 if is_dog else 2] = 200
    noise = rng.integers(0, 35, size=(size[1], size[0], 3), dtype=np.uint8)
    arr = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def trained_lab_env(tmp_path: Path):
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
    settings.DB_PATH = settings.STORAGE_DIR / "test_m1.db"
    settings.ensure_directories()
    db.set_db_path(settings.DB_PATH)
    db.init_db()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(15):
            zf.writestr(f"dataset/Cat/cat_{i:02d}.png", _make_img_bytes(10 + i, is_dog=False))
            zf.writestr(f"dataset/Dog/dog_{i:02d}.png", _make_img_bytes(200 + i, is_dog=True))

    ds = DatasetService().ingest_zip_bytes(buf.getvalue(), source_name="m1_synth.zip")
    training_service.start_training(
        TrainingStartRequest(
            dataset_id=ds.dataset_id,
            epochs=2,
            batch_size=8,
            learning_rate=1e-3,
            early_stopping_patience=3,
            random_seed=42,
            data_augmentation=False,
        )
    )
    status = training_service.wait_for_completion(timeout=90.0)
    assert status is not None and status.status == "completed"
    try:
        yield ds, status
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


def test_convolution_simulator_math() -> None:
    req = ConvolutionSimulationRequest(
        input_matrix=[
            [1, 2, 0, 1],
            [0, 1, 2, 3],
            [1, 0, 1, 2],
            [2, 1, 0, 1],
        ],
        kernel=[
            [1, 0, -1],
            [1, 0, -1],
            [1, 0, -1],
        ],
        padding="valid",
        apply_relu=True,
        apply_max_pool=True,
    )
    res = simulate_convolution(req)
    # Top-left 3x3: (1+0+1) - (0+2+1) = -1 -> ReLU=0
    # Top-right 3x3: (2+1+0) - (1+3+2) = -3 -> ReLU=0
    # Bottom-left 3x3: (0+1+2) - (2+1+0) = 0 -> ReLU=0
    # Bottom-right 3x3: (1+0+1) - (3+2+1) = -4 -> ReLU=0
    assert res.raw_feature_map == [[-1.0, -3.0], [0.0, -4.0]]
    assert res.relu_feature_map == [[0.0, 0.0], [0.0, 0.0]]
    assert res.pooled_feature_map == [[0.0]]
    assert len(res.steps) == 4


def test_evaluation_prediction_explainability_and_reports(trained_lab_env) -> None:
    ds, status = trained_lab_env
    exp_id = status.experiment_id
    assert exp_id is not None

    # 1. Evaluation on untouched test split
    eval_res = evaluation_service.evaluate(experiment_id=exp_id)
    assert eval_res.evaluated_split == "test"
    assert eval_res.test_sample_count == ds.test_count
    assert 0.0 <= eval_res.accuracy <= 1.0
    assert 0.0 <= eval_res.roc_auc <= 1.0
    cm = evaluation_service.get_confusion_matrix(exp_id)
    assert cm.tn + cm.fp + cm.fn + cm.tp == ds.test_count
    roc = evaluation_service.get_roc_curves(exp_id)
    assert len(roc.roc_points) >= 2
    assert len(roc.pr_points) >= 2

    # 2. Live image prediction
    sample_dog = _make_img_bytes(999, is_dog=True, size=(160, 120))
    pred = prediction_service.predict(sample_dog, filename="probe_dog.png", experiment_id=exp_id)
    assert pred.predicted_class in ("Cat", "Dog")
    assert abs(pred.dog_probability + pred.cat_probability - 1.0) < 1e-4
    assert pred.inference_ms > 0.0
    assert len(prediction_service.list_history()) == 1

    # 3. Grad-CAM for both Dog and Cat targets
    for target in ("Dog", "Cat"):
        gcam = explainability_service.generate_gradcam(
            raw_bytes=sample_dog,
            filename="probe_dog.png",
            target_class=target,
            experiment_id=exp_id,
        )
        assert gcam.target_layer == "conv2d_3"
        assert gcam.target_class == target
        assert gcam.original_width == 160 and gcam.original_height == 120
        assert np.isfinite(gcam.heatmap_min) and np.isfinite(gcam.heatmap_max) and np.isfinite(gcam.heatmap_mean)
        assert gcam.overlay_data_url.startswith("data:image/png;base64,")

    # 4. Intermediate feature maps across all 3 Conv2D layers
    for layer_name, expected_filters, expected_hw in (
        ("conv2d_1", 32, 128),
        ("conv2d_2", 64, 64),
        ("conv2d_3", 128, 32),
    ):
        fmaps = explainability_service.extract_feature_maps(
            raw_bytes=sample_dog,
            filename="probe_dog.png",
            layer_name=layer_name,
            start_filter=0,
            limit=8,
            selected_filter_index=2,
            experiment_id=exp_id,
        )
        assert fmaps.total_filters == expected_filters
        assert fmaps.spatial_height == expected_hw
        assert fmaps.spatial_width == expected_hw
        assert len(fmaps.filters) == 8
        assert fmaps.selected_filter is not None and fmaps.selected_filter.filter_index == 2

    # 5. Reports (PDF, CSV, JSON)
    pdf_bytes = report_service.generate_pdf_report(exp_id)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000

    csv_text = report_service.generate_csv_report(exp_id)
    lines = [l for l in csv_text.strip().splitlines() if l]
    assert len(lines) == 1 + ds.test_count
    assert "image_filename,actual_label,predicted_label" in lines[0]

    json_doc = report_service.generate_json_report(exp_id)
    assert json_doc["experiment"]["experiment_id"] == exp_id
    assert json_doc["architecture"]["trainable_params"] == 4_287_809
    assert len(json_doc["test_predictions"]) == ds.test_count

    # 6. Dashboard overview
    dash = get_dashboard_overview()
    assert dash["dataset"]["available"] is True
    assert dash["model"]["parameter_count"] == 4_287_809
    assert dash["latest_test_metrics"] is not None
