"""Dataset ingestion, validation, deduplication, deterministic splitting, and manifest management."""

import hashlib
import io
import json
import re
import shutil
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sklearn.model_selection import train_test_split

from app.core.config import settings
from app.core.database import db
from app.core.logging import get_logger
from app.schemas.dataset import (
    DatasetImageItem,
    DatasetImagesResponse,
    DatasetOverviewResponse,
    DatasetSplitCounts,
    DatasetSplitsResponse,
    DatasetValidationResponse,
)
from app.services.preprocessing import compute_bytes_sha256, validate_and_decode_image_bytes

logger = get_logger(__name__)

MIN_IMAGES_PER_CLASS = 10
MAX_ZIP_FILES = 50_000
MAX_ZIP_UNCOMPRESSED_RATIO = 10


@dataclass
class _CandidateImage:
    image_id: str
    original_filename: str
    relative_path: str
    label: str
    label_index: int
    raw_bytes: bytes
    raw_sha256: str
    pixel_sha256: str
    width: int
    height: int
    extension: str
    split: str = ""


@dataclass
class _QuarantinedItem:
    image_id: str
    original_filename: str
    label: Optional[str]
    status: str  # "rejected" | "duplicate"
    reason: str
    raw_bytes: bytes
    raw_sha256: str


def _sanitize_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned[:120] or "unnamed_file"


def _infer_label_from_parts(parts: Sequence[str]) -> Optional[Tuple[str, int]]:
    """Infer ('Cat', 0) or ('Dog', 1) from directory segments containing Cat/ or Dog/."""
    lowered = [p.lower() for p in parts]
    if any(p.startswith(".") or p == "__macosx" for p in lowered):
        return None
    # Match immediate parent or top-level class folder
    for segment in reversed(lowered[:-1]):
        if segment == "cat":
            return ("Cat", 0)
        if segment == "dog":
            return ("Dog", 1)
    return None


def _safe_zip_member_parts(member_name: str) -> Optional[Tuple[str, ...]]:
    """Validate zip member path against ZipSlip traversal and return normalized parts."""
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or ":" in normalized:
        raise ValueError(f"Unsafe archive path detected: {member_name}")
    posix = PurePosixPath(normalized)
    parts = posix.parts
    if any(part in ("..", "") for part in parts):
        if any(part == ".." for part in parts):
            raise ValueError(f"Path traversal detected in archive: {member_name}")
    cleaned_parts = tuple(p for p in parts if p not in ("", "."))
    if not cleaned_parts:
        return None
    if any(p == "__MACOSX" or p.startswith(".") for p in cleaned_parts):
        return None
    return cleaned_parts


class DatasetService:
    """Service managing dataset lifecycle, isolation, deduplication, and manifests."""

    def ingest_zip_bytes(
        self,
        zip_bytes: bytes,
        source_name: str = "uploaded_dataset.zip",
        attribution: str = "",
    ) -> DatasetOverviewResponse:
        """Ingest a ZIP archive containing Cat/ and Dog/ image folders."""
        if not zip_bytes:
            raise ValueError("Uploaded ZIP file is empty.")
        if len(zip_bytes) > settings.MAX_ZIP_UPLOAD_BYTES:
            raise ValueError(
                f"ZIP archive exceeds maximum size of {settings.MAX_ZIP_UPLOAD_BYTES // (1024 * 1024)} MB."
            )

        try:
            zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Invalid ZIP archive: {exc}") from exc

        entries: List[Tuple[Tuple[str, ...], bytes]] = []
        with zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            if len(infos) > MAX_ZIP_FILES:
                raise ValueError(f"ZIP archive contains too many files (limit: {MAX_ZIP_FILES}).")

            total_uncompressed = sum(info.file_size for info in infos)
            max_uncompressed = settings.MAX_ZIP_UPLOAD_BYTES * MAX_ZIP_UNCOMPRESSED_RATIO
            if total_uncompressed > max_uncompressed:
                raise ValueError("ZIP archive uncompressed size exceeds safety limit.")

            for info in infos:
                parts = _safe_zip_member_parts(info.filename)
                if parts is None:
                    continue
                entries.append((parts, zf.read(info.filename)))

        return self._process_entries(
            entries=entries,
            source_type="zip",
            source_name=_sanitize_filename(source_name),
            attribution=attribution.strip(),
        )

    def ingest_directory(
        self,
        directory_path: str,
        dataset_name: Optional[str] = None,
        attribution: str = "",
    ) -> DatasetOverviewResponse:
        """Ingest a local directory containing Cat/ and Dog/ subdirectories."""
        root = Path(directory_path).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise ValueError(f"Directory does not exist: {directory_path}")

        entries: List[Tuple[Tuple[str, ...], bytes]] = []
        for file_path in sorted(root.rglob("*")):
            if not file_path.is_file():
                continue
            rel_parts = file_path.relative_to(root).parts
            if any(p.startswith(".") or p == "__MACOSX" for p in rel_parts):
                continue
            entries.append((rel_parts, file_path.read_bytes()))

        name = _sanitize_filename(dataset_name or root.name)
        return self._process_entries(
            entries=entries,
            source_type="directory",
            source_name=name,
            attribution=attribution.strip(),
        )

    def _process_entries(
        self,
        entries: List[Tuple[Tuple[str, ...], bytes]],
        source_type: str,
        source_name: str,
        attribution: str,
    ) -> DatasetOverviewResponse:
        if not entries:
            raise ValueError("No files found in dataset source.")

        settings.ensure_directories()

        row = db.fetch_one("SELECT COALESCE(MAX(version_number), 0) AS max_ver FROM datasets")
        version_number = int(row["max_ver"]) + 1 if row else 1
        dataset_id = f"ds_v{version_number:03d}_{uuid.uuid4().hex[:8]}"
        created_at = datetime.now(timezone.utc).isoformat()

        accepted: List[_CandidateImage] = []
        quarantined: List[_QuarantinedItem] = []
        seen_raw_hashes: Dict[str, str] = {}
        seen_pixel_hashes: Dict[str, str] = {}

        # Sort entries deterministically before deduplication and splitting
        sorted_entries = sorted(entries, key=lambda item: "/".join(item[0]).lower())

        for parts, raw_bytes in sorted_entries:
            rel_path = "/".join(parts)
            orig_name = _sanitize_filename(parts[-1])
            label_info = _infer_label_from_parts(parts)
            if label_info is None:
                quarantined.append(
                    _QuarantinedItem(
                        image_id=f"q_{uuid.uuid4().hex[:10]}",
                        original_filename=orig_name,
                        label=None,
                        status="rejected",
                        reason=f"File outside Cat/ or Dog/ folders: {rel_path}",
                        raw_bytes=raw_bytes,
                        raw_sha256=compute_bytes_sha256(raw_bytes),
                    )
                )
                continue

            label, label_index = label_info
            ext = Path(orig_name).suffix.lower()

            try:
                _, info = validate_and_decode_image_bytes(
                    raw_bytes=raw_bytes,
                    allowed_extensions=settings.ALLOWED_DATASET_EXTENSIONS,
                    filename=orig_name,
                )
            except ValueError as exc:
                quarantined.append(
                    _QuarantinedItem(
                        image_id=f"q_{uuid.uuid4().hex[:10]}",
                        original_filename=orig_name,
                        label=label,
                        status="rejected",
                        reason=str(exc),
                        raw_bytes=raw_bytes,
                        raw_sha256=compute_bytes_sha256(raw_bytes),
                    )
                )
                continue

            # Deduplicate strictly BEFORE splitting (by exact bytes OR identical RGB pixels)
            dup_of = seen_raw_hashes.get(info.raw_sha256) or seen_pixel_hashes.get(info.pixel_sha256)
            if dup_of is not None:
                quarantined.append(
                    _QuarantinedItem(
                        image_id=f"dup_{uuid.uuid4().hex[:10]}",
                        original_filename=orig_name,
                        label=label,
                        status="duplicate",
                        reason=f"Duplicate of {dup_of}",
                        raw_bytes=raw_bytes,
                        raw_sha256=info.raw_sha256,
                    )
                )
                continue

            seen_raw_hashes[info.raw_sha256] = orig_name
            seen_pixel_hashes[info.pixel_sha256] = orig_name
            accepted.append(
                _CandidateImage(
                    image_id=f"img_{uuid.uuid4().hex[:12]}",
                    original_filename=orig_name,
                    relative_path=rel_path,
                    label=label,
                    label_index=label_index,
                    raw_bytes=raw_bytes,
                    raw_sha256=info.raw_sha256,
                    pixel_sha256=info.pixel_sha256,
                    width=info.width,
                    height=info.height,
                    extension=ext,
                )
            )

        cat_items = [item for item in accepted if item.label == "Cat"]
        dog_items = [item for item in accepted if item.label == "Dog"]

        if len(cat_items) < MIN_IMAGES_PER_CLASS or len(dog_items) < MIN_IMAGES_PER_CLASS:
            raise ValueError(
                f"Dataset requires at least {MIN_IMAGES_PER_CLASS} valid unique images per class "
                f"for stratified 80/10/10 splitting. Found Cat={len(cat_items)}, Dog={len(dog_items)}."
            )

        # Deterministic sort prior to stratified splitting
        accepted.sort(key=lambda item: (item.label_index, item.raw_sha256, item.relative_path))
        self._assign_stratified_splits(accepted)

        # Persist files cleanly into isolated versioned directories
        dataset_root = settings.DATASETS_DIR / dataset_id
        quarantine_root = settings.QUARANTINE_DIR / dataset_id
        if dataset_root.exists():
            shutil.rmtree(dataset_root)
        dataset_root.mkdir(parents=True, exist_ok=True)
        quarantine_root.mkdir(parents=True, exist_ok=True)

        manifest_entries: List[Dict[str, Any]] = []
        db_image_rows: List[Tuple[Any, ...]] = []

        for item in accepted:
            split_dir = dataset_root / item.split / item.label
            split_dir.mkdir(parents=True, exist_ok=True)
            safe_disk_name = f"{item.image_id}{item.extension}"
            stored_path = split_dir / safe_disk_name
            stored_path.write_bytes(item.raw_bytes)

            manifest_entries.append(
                {
                    "image_id": item.image_id,
                    "filename": item.original_filename,
                    "relative_path": item.relative_path,
                    "stored_relative_path": f"{item.split}/{item.label}/{safe_disk_name}",
                    "label": item.label,
                    "label_index": item.label_index,
                    "split": item.split,
                    "raw_sha256": item.raw_sha256,
                    "pixel_sha256": item.pixel_sha256,
                    "width": item.width,
                    "height": item.height,
                    "file_size": len(item.raw_bytes),
                }
            )
            db_image_rows.append(
                (
                    dataset_id,
                    item.image_id,
                    item.original_filename,
                    str(stored_path),
                    item.label,
                    item.label_index,
                    item.split,
                    item.raw_sha256,
                    item.width,
                    item.height,
                    len(item.raw_bytes),
                    "accepted",
                    "",
                )
            )

        quarantine_records: List[Dict[str, Any]] = []
        for q_item in quarantined:
            q_path = quarantine_root / f"{q_item.image_id}_{q_item.original_filename}"
            q_path.write_bytes(q_item.raw_bytes)
            quarantine_records.append(
                {
                    "image_id": q_item.image_id,
                    "filename": q_item.original_filename,
                    "label": q_item.label,
                    "status": q_item.status,
                    "reason": q_item.reason,
                    "raw_sha256": q_item.raw_sha256,
                }
            )
            db_image_rows.append(
                (
                    dataset_id,
                    q_item.image_id,
                    q_item.original_filename,
                    str(q_path),
                    q_item.label,
                    0 if q_item.label == "Cat" else (1 if q_item.label == "Dog" else None),
                    None,
                    q_item.raw_sha256,
                    None,
                    None,
                    len(q_item.raw_bytes),
                    q_item.status,
                    q_item.reason,
                )
            )

        train_count = sum(1 for i in accepted if i.split == "train")
        val_count = sum(1 for i in accepted if i.split == "val")
        test_count = sum(1 for i in accepted if i.split == "test")
        total_rejected = sum(1 for q in quarantined if q.status == "rejected")
        total_duplicates = sum(1 for q in quarantined if q.status == "duplicate")

        content_payload = json.dumps(
            [
                {
                    "label": e["label"],
                    "split": e["split"],
                    "raw_sha256": e["raw_sha256"],
                    "pixel_sha256": e["pixel_sha256"],
                }
                for e in manifest_entries
            ],
            sort_keys=True,
        )
        content_hash = hashlib.sha256(content_payload.encode("utf-8")).hexdigest()
        manifest_hash = hashlib.sha256(f"{dataset_id}:{content_hash}".encode("utf-8")).hexdigest()

        manifest_doc: Dict[str, Any] = {
            "dataset_id": dataset_id,
            "version_number": version_number,
            "manifest_hash": manifest_hash,
            "content_hash": content_hash,
            "source_type": source_type,
            "source_name": source_name,
            "attribution": attribution,
            "created_at": created_at,
            "split_config": {
                "train_ratio": settings.TRAIN_RATIO,
                "val_ratio": settings.VAL_RATIO,
                "test_ratio": settings.TEST_RATIO,
                "random_state": settings.SPLIT_RANDOM_STATE,
                "stratified": True,
            },
            "preprocessing_config": {
                "width": settings.IMAGE_WIDTH,
                "height": settings.IMAGE_HEIGHT,
                "channels": settings.IMAGE_CHANNELS,
                "color_mode": "RGB",
                "normalization": "1/255.0",
            },
            "statistics": {
                "total_accepted": len(accepted),
                "total_rejected": total_rejected,
                "total_duplicates": total_duplicates,
                "cat_count": len(cat_items),
                "dog_count": len(dog_items),
                "train_count": train_count,
                "val_count": val_count,
                "test_count": test_count,
            },
            "entries": manifest_entries,
            "quarantined": quarantine_records,
        }

        manifest_path = settings.MANIFESTS_DIR / f"{dataset_id}_manifest.json"
        manifest_path.write_text(json.dumps(manifest_doc, indent=2), encoding="utf-8")

        with db.connection() as conn:
            conn.execute("UPDATE datasets SET is_active = 0")
            conn.execute(
                """
                INSERT INTO datasets (
                    dataset_id, version_number, manifest_hash, source_type, source_name,
                    total_accepted, total_rejected, total_duplicates,
                    cat_count, dog_count, train_count, val_count, test_count,
                    manifest_path, attribution, created_at, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    dataset_id,
                    version_number,
                    manifest_hash,
                    source_type,
                    source_name,
                    len(accepted),
                    total_rejected,
                    total_duplicates,
                    len(cat_items),
                    len(dog_items),
                    train_count,
                    val_count,
                    test_count,
                    str(manifest_path),
                    attribution,
                    created_at,
                ),
            )
            conn.executemany(
                """
                INSERT INTO dataset_images (
                    dataset_id, image_id, filename, stored_path, label, label_index,
                    split, sha256, width, height, file_size, status, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                db_image_rows,
            )

        logger.info(
            "Ingested dataset %s (v%d): accepted=%d, rejected=%d, duplicates=%d, split=%d/%d/%d",
            dataset_id,
            version_number,
            len(accepted),
            total_rejected,
            total_duplicates,
            train_count,
            val_count,
            test_count,
        )
        return self.get_overview(dataset_id)

    def _assign_stratified_splits(self, accepted: List[_CandidateImage]) -> None:
        """Assign deterministic stratified 80% train / 10% val / 10% test splits."""
        indices = list(range(len(accepted)))
        labels = [item.label_index for item in accepted]

        train_idx, temp_idx = train_test_split(
            indices,
            test_size=(settings.VAL_RATIO + settings.TEST_RATIO),
            stratify=labels,
            random_state=settings.SPLIT_RANDOM_STATE,
        )
        temp_labels = [labels[i] for i in temp_idx]
        val_proportion_of_temp = settings.VAL_RATIO / (settings.VAL_RATIO + settings.TEST_RATIO)
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=(1.0 - val_proportion_of_temp),
            stratify=temp_labels,
            random_state=settings.SPLIT_RANDOM_STATE,
        )

        for idx in train_idx:
            accepted[idx].split = "train"
        for idx in val_idx:
            accepted[idx].split = "val"
        for idx in test_idx:
            accepted[idx].split = "test"

    def _resolve_dataset_row(self, dataset_id: Optional[str] = None) -> Dict[str, Any]:
        if dataset_id:
            row = db.fetch_one("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,))
        else:
            row = db.fetch_one("SELECT * FROM datasets WHERE is_active = 1 LIMIT 1")
            if row is None:
                row = db.fetch_one("SELECT * FROM datasets ORDER BY version_number DESC LIMIT 1")
        if row is None:
            raise LookupError("No dataset available. Upload or import a dataset first.")
        return row

    def get_overview(self, dataset_id: Optional[str] = None) -> DatasetOverviewResponse:
        row = self._resolve_dataset_row(dataset_id)
        ds_id = row["dataset_id"]

        split_rows = db.fetch_all(
            """
            SELECT split, label, COUNT(*) AS cnt
            FROM dataset_images
            WHERE dataset_id = ? AND status = 'accepted'
            GROUP BY split, label
            """,
            (ds_id,),
        )
        splits_map: Dict[str, Dict[str, int]] = {
            "train": {"total": 0, "cat": 0, "dog": 0},
            "val": {"total": 0, "cat": 0, "dog": 0},
            "test": {"total": 0, "cat": 0, "dog": 0},
        }
        for sr in split_rows:
            sp = sr["split"]
            lbl = (sr["label"] or "").lower()
            cnt = int(sr["cnt"])
            if sp in splits_map:
                splits_map[sp]["total"] += cnt
                if lbl in ("cat", "dog"):
                    splits_map[sp][lbl] = cnt

        cat_count = int(row["cat_count"])
        dog_count = int(row["dog_count"])
        min_cls = min(cat_count, dog_count)
        max_cls = max(cat_count, dog_count)
        balance_ratio = round(min_cls / max_cls, 4) if max_cls > 0 else 0.0

        return DatasetOverviewResponse(
            dataset_id=ds_id,
            version_number=int(row["version_number"]),
            manifest_hash=row["manifest_hash"],
            source_type=row["source_type"],
            source_name=row["source_name"],
            attribution=row["attribution"] or "",
            created_at=row["created_at"],
            is_active=bool(row["is_active"]),
            total_accepted=int(row["total_accepted"]),
            total_rejected=int(row["total_rejected"]),
            total_duplicates=int(row["total_duplicates"]),
            cat_count=cat_count,
            dog_count=dog_count,
            class_balance_ratio=balance_ratio,
            train_count=int(row["train_count"]),
            val_count=int(row["val_count"]),
            test_count=int(row["test_count"]),
            splits={k: DatasetSplitCounts(**v) for k, v in splits_map.items()},
        )

    def list_datasets(self) -> List[DatasetOverviewResponse]:
        rows = db.fetch_all("SELECT dataset_id FROM datasets ORDER BY version_number DESC")
        return [self.get_overview(r["dataset_id"]) for r in rows]

    def list_images(
        self,
        dataset_id: Optional[str] = None,
        split: Optional[str] = None,
        label: Optional[str] = None,
        status: str = "accepted",
        page: int = 1,
        page_size: int = 24,
    ) -> DatasetImagesResponse:
        row = self._resolve_dataset_row(dataset_id)
        ds_id = row["dataset_id"]

        clauses = ["dataset_id = ?", "status = ?"]
        params: List[Any] = [ds_id, status]

        if split:
            clauses.append("split = ?")
            params.append(split)
        if label:
            clauses.append("LOWER(label) = LOWER(?)")
            params.append(label)

        where_sql = " AND ".join(clauses)
        total_row = db.fetch_one(f"SELECT COUNT(*) AS cnt FROM dataset_images WHERE {where_sql}", tuple(params))
        total = int(total_row["cnt"]) if total_row else 0

        offset = max(0, (page - 1) * page_size)
        rows = db.fetch_all(
            f"""
            SELECT image_id, dataset_id, filename, label, label_index, split, sha256,
                   width, height, file_size, status, reason
            FROM dataset_images
            WHERE {where_sql}
            ORDER BY id ASC
            LIMIT ? OFFSET ?
            """,
            tuple(params + [page_size, offset]),
        )

        return DatasetImagesResponse(
            dataset_id=ds_id,
            total=total,
            page=page,
            page_size=page_size,
            items=[DatasetImageItem(**r) for r in rows],
        )

    def get_image_path(self, dataset_id: str, image_id: str) -> Path:
        row = db.fetch_one(
            "SELECT stored_path FROM dataset_images WHERE dataset_id = ? AND image_id = ?",
            (dataset_id, image_id),
        )
        if row is None:
            raise LookupError(f"Image '{image_id}' not found in dataset '{dataset_id}'.")
        path = Path(row["stored_path"])
        if not path.exists():
            raise LookupError("Image file is missing on disk.")
        return path

    def get_splits(self, dataset_id: Optional[str] = None) -> DatasetSplitsResponse:
        overview = self.get_overview(dataset_id)
        overlaps = self._count_cross_split_hash_overlaps(overview.dataset_id)
        return DatasetSplitsResponse(
            dataset_id=overview.dataset_id,
            manifest_hash=overview.manifest_hash,
            random_state=settings.SPLIT_RANDOM_STATE,
            ratios={
                "train": settings.TRAIN_RATIO,
                "val": settings.VAL_RATIO,
                "test": settings.TEST_RATIO,
            },
            splits=overview.splits,
            cross_split_hash_overlaps=overlaps,
            leakage_free=(overlaps == 0),
        )

    def _count_cross_split_hash_overlaps(self, dataset_id: str) -> int:
        rows = db.fetch_all(
            """
            SELECT split, sha256
            FROM dataset_images
            WHERE dataset_id = ? AND status = 'accepted' AND sha256 IS NOT NULL
            """,
            (dataset_id,),
        )
        split_hashes: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
        for r in rows:
            sp = r["split"]
            if sp in split_hashes:
                split_hashes[sp].add(r["sha256"])

        overlaps = (
            len(split_hashes["train"] & split_hashes["val"])
            + len(split_hashes["train"] & split_hashes["test"])
            + len(split_hashes["val"] & split_hashes["test"])
        )
        return overlaps

    def validate_dataset(self, dataset_id: Optional[str] = None) -> DatasetValidationResponse:
        row = self._resolve_dataset_row(dataset_id)
        ds_id = row["dataset_id"]
        manifest_path = Path(row["manifest_path"])
        issues: List[str] = []

        if not manifest_path.exists():
            return DatasetValidationResponse(
                dataset_id=ds_id,
                manifest_hash=row["manifest_hash"],
                valid=False,
                verified_files=0,
                missing_files=0,
                corrupted_or_modified_files=0,
                cross_split_hash_overlaps=0,
                issues=["Manifest file missing on disk."],
            )

        records = db.fetch_all(
            """
            SELECT image_id, stored_path, sha256, split
            FROM dataset_images
            WHERE dataset_id = ? AND status = 'accepted'
            """,
            (ds_id,),
        )
        verified = 0
        missing = 0
        corrupted = 0
        for rec in records:
            path = Path(rec["stored_path"])
            if not path.exists():
                missing += 1
                issues.append(f"Missing file for image_id={rec['image_id']}")
                continue
            try:
                raw = path.read_bytes()
                if compute_bytes_sha256(raw) != rec["sha256"]:
                    corrupted += 1
                    issues.append(f"Checksum mismatch for image_id={rec['image_id']}")
                    continue
                validate_and_decode_image_bytes(raw)
                verified += 1
            except Exception as exc:
                corrupted += 1
                issues.append(f"Corrupted file for image_id={rec['image_id']}: {exc}")

        overlaps = self._count_cross_split_hash_overlaps(ds_id)
        if overlaps > 0:
            issues.append(f"Detected {overlaps} cross-split hash overlaps.")

        return DatasetValidationResponse(
            dataset_id=ds_id,
            manifest_hash=row["manifest_hash"],
            valid=(missing == 0 and corrupted == 0 and overlaps == 0),
            verified_files=verified,
            missing_files=missing,
            corrupted_or_modified_files=corrupted,
            cross_split_hash_overlaps=overlaps,
            issues=issues[:50],
        )

    def get_manifest(self, dataset_id: Optional[str] = None) -> Dict[str, Any]:
        row = self._resolve_dataset_row(dataset_id)
        manifest_path = Path(row["manifest_path"])
        if not manifest_path.exists():
            raise LookupError("Manifest file not found.")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def get_split_records(self, dataset_id: str, split: str) -> List[Dict[str, Any]]:
        """Return accepted image records for a specific split ('train', 'val', or 'test')."""
        return db.fetch_all(
            """
            SELECT image_id, filename, stored_path, label, label_index, split, sha256
            FROM dataset_images
            WHERE dataset_id = ? AND split = ? AND status = 'accepted'
            ORDER BY id ASC
            """,
            (dataset_id, split),
        )


dataset_service = DatasetService()
