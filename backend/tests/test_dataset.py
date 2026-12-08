"""Phase 3 tests: preprocessing consistency, validation, deduplication, splitting, and manifests."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.core.config import settings
from app.core.database import db
from app.services.dataset_service import DatasetService
from app.services.preprocessing import (
    preprocess_image_bytes,
    preprocess_image_path,
    validate_and_decode_image_bytes,
)


def _make_png_bytes(seed: int, size: tuple[int, int] = (64, 64), mode: str = "RGB") -> bytes:
    rng = np.random.default_rng(seed)
    if mode == "L":
        arr = rng.integers(0, 256, size=(size[1], size[0]), dtype=np.uint8)
    else:
        arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def isolated_storage(tmp_path: Path):
    """Redirect storage and SQLite DB to a temporary directory for each test."""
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
    settings.DB_PATH = settings.STORAGE_DIR / "test_vision.db"
    settings.ensure_directories()
    db.set_db_path(settings.DB_PATH)
    db.init_db()
    try:
        yield tmp_path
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


def _build_synthetic_zip(
    num_cat: int = 20,
    num_dog: int = 20,
    include_corrupted: bool = False,
    include_duplicates: bool = False,
    include_outside_file: bool = False,
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        cat_0_bytes = None
        for i in range(num_cat):
            # Include one grayscale image to verify RGB conversion
            mode = "L" if i == 0 else "RGB"
            img_bytes = _make_png_bytes(seed=100 + i, size=(80 + i, 70 + i), mode=mode)
            if i == 0:
                cat_0_bytes = img_bytes
            zf.writestr(f"dataset/Cat/cat_{i:02d}.png", img_bytes)

        for i in range(num_dog):
            img_bytes = _make_png_bytes(seed=500 + i, size=(90 + i, 90 + i))
            zf.writestr(f"dataset/Dog/dog_{i:02d}.png", img_bytes)

        if include_corrupted:
            zf.writestr("dataset/Cat/corrupted.jpg", b"not-a-valid-image-stream")
            zf.writestr("dataset/Dog/bad_ext.txt", b"hello world")

        if include_duplicates and cat_0_bytes is not None:
            # Exact byte duplicate in Cat AND cross-class identical pixel duplicate in Dog (BMP re-encoded)
            zf.writestr("dataset/Cat/cat_dup_exact.png", cat_0_bytes)
            with Image.open(io.BytesIO(cat_0_bytes)) as im:
                bmp_buf = io.BytesIO()
                im.convert("RGB").save(bmp_buf, format="BMP")
                zf.writestr("dataset/Dog/dog_dup_pixels.bmp", bmp_buf.getvalue())

        if include_outside_file:
            zf.writestr("dataset/readme.txt", b"attribution info")

    return buf.getvalue()


def test_preprocessing_pipeline_consistency(tmp_path: Path) -> None:
    gray_png = _make_png_bytes(seed=7, size=(200, 150), mode="L")
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(gray_png)

    tensor_bytes, label_b, info = preprocess_image_bytes(
        gray_png, label=1, allowed_extensions=settings.ALLOWED_DATASET_EXTENSIONS, filename="sample.png"
    )
    tensor_path, label_p = preprocess_image_path(img_path, label=1)

    assert tensor_bytes.shape == (128, 128, 3)
    assert tensor_bytes.dtype == np.float32
    assert 0.0 <= float(tensor_bytes.min()) <= float(tensor_bytes.max()) <= 1.0
    assert label_b == 1 and label_p == 1
    assert info.width == 200 and info.height == 150
    np.testing.assert_allclose(tensor_bytes, tensor_path, atol=0.0)


def test_invalid_image_rejected() -> None:
    with pytest.raises(ValueError):
        validate_and_decode_image_bytes(b"corrupted bytes", filename="broken.jpg")
    with pytest.raises(ValueError):
        validate_and_decode_image_bytes(_make_png_bytes(1), filename="script.py")


def test_zip_ingestion_dedup_quarantine_and_stratified_split(isolated_storage: Path) -> None:
    service = DatasetService()
    zip_bytes = _build_synthetic_zip(
        num_cat=20,
        num_dog=20,
        include_corrupted=True,
        include_duplicates=True,
        include_outside_file=True,
    )

    overview = service.ingest_zip_bytes(
        zip_bytes,
        source_name="cats_dogs_test.zip",
        attribution="Synthetic Test Fixture",
    )

    assert overview.version_number == 1
    assert overview.total_accepted == 40
    assert overview.cat_count == 20
    assert overview.dog_count == 20
    assert overview.total_rejected == 3  # corrupted.jpg + bad_ext.txt + readme.txt
    assert overview.total_duplicates == 2  # exact dup + cross-class pixel dup
    assert overview.train_count == 32
    assert overview.val_count == 4
    assert overview.test_count == 4
    assert overview.splits["train"].cat == 16 and overview.splits["train"].dog == 16
    assert overview.splits["val"].cat == 2 and overview.splits["val"].dog == 2
    assert overview.splits["test"].cat == 2 and overview.splits["test"].dog == 2

    splits = service.get_splits(overview.dataset_id)
    assert splits.leakage_free is True
    assert splits.cross_split_hash_overlaps == 0
    assert splits.random_state == 42

    validation = service.validate_dataset(overview.dataset_id)
    assert validation.valid is True
    assert validation.verified_files == 40
    assert validation.missing_files == 0
    assert validation.corrupted_or_modified_files == 0

    manifest = service.get_manifest(overview.dataset_id)
    assert manifest["dataset_id"] == overview.dataset_id
    assert len(manifest["entries"]) == 40
    assert len(manifest["quarantined"]) == 5


def test_reimport_and_deterministic_splitting(isolated_storage: Path) -> None:
    service = DatasetService()
    zip_bytes = _build_synthetic_zip(num_cat=15, num_dog=15)

    v1 = service.ingest_zip_bytes(zip_bytes, source_name="v1.zip")
    v2 = service.ingest_zip_bytes(zip_bytes, source_name="v2.zip")

    assert v1.dataset_id != v2.dataset_id
    assert v1.version_number == 1 and v2.version_number == 2
    assert v1.manifest_hash != v2.manifest_hash

    m1 = service.get_manifest(v1.dataset_id)
    m2 = service.get_manifest(v2.dataset_id)
    assert m1["content_hash"] == m2["content_hash"]

    # Deterministic split assignment across identical content
    split_map_1 = {(e["raw_sha256"], e["label"]): e["split"] for e in m1["entries"]}
    split_map_2 = {(e["raw_sha256"], e["label"]): e["split"] for e in m2["entries"]}
    assert split_map_1 == split_map_2

    # Ensure isolated directories exist separately
    assert (settings.DATASETS_DIR / v1.dataset_id).exists()
    assert (settings.DATASETS_DIR / v2.dataset_id).exists()


def test_directory_ingestion_and_zipslip_protection(isolated_storage: Path, tmp_path: Path) -> None:
    service = DatasetService()

    # ZipSlip check
    bad_zip = io.BytesIO()
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../evil.png", _make_png_bytes(1))
    with pytest.raises(ValueError, match="Path traversal"):
        service.ingest_zip_bytes(bad_zip.getvalue())

    # Directory ingestion check
    ds_dir = tmp_path / "local_ds"
    (ds_dir / "Cat").mkdir(parents=True)
    (ds_dir / "Dog").mkdir(parents=True)
    for i in range(10):
        (ds_dir / "Cat" / f"c_{i}.png").write_bytes(_make_png_bytes(10 + i))
        (ds_dir / "Dog" / f"d_{i}.png").write_bytes(_make_png_bytes(50 + i))

    overview = service.ingest_directory(str(ds_dir), attribution="Local Dir")
    assert overview.source_type == "directory"
    assert overview.total_accepted == 20
    assert overview.train_count == 16
    assert overview.val_count == 2
    assert overview.test_count == 2
