"""Pydantic schemas for dataset management, splitting, validation, and manifests."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DirectoryImportRequest(BaseModel):
    """Request payload for importing a local dataset directory."""

    directory_path: str = Field(..., min_length=1)
    dataset_name: Optional[str] = None
    attribution: str = ""


class DatasetSplitCounts(BaseModel):
    """Class counts within a single dataset partition."""

    total: int
    cat: int
    dog: int


class DatasetOverviewResponse(BaseModel):
    """Summary statistics and metadata for a dataset version."""

    dataset_id: str
    version_number: int
    manifest_hash: str
    source_type: str
    source_name: str
    attribution: str
    created_at: str
    is_active: bool
    total_accepted: int
    total_rejected: int
    total_duplicates: int
    cat_count: int
    dog_count: int
    class_balance_ratio: float
    train_count: int
    val_count: int
    test_count: int
    splits: Dict[str, DatasetSplitCounts]


class DatasetImageItem(BaseModel):
    """Metadata for a single dataset image record."""

    image_id: str
    dataset_id: str
    filename: str
    label: Optional[str]
    label_index: Optional[int]
    split: Optional[str]
    sha256: Optional[str]
    width: Optional[int]
    height: Optional[int]
    file_size: Optional[int]
    status: str
    reason: str = ""


class DatasetImagesResponse(BaseModel):
    """Paginated image gallery response."""

    dataset_id: str
    total: int
    page: int
    page_size: int
    items: List[DatasetImageItem]


class DatasetSplitsResponse(BaseModel):
    """Detailed train/validation/test partition breakdown and leakage verification."""

    dataset_id: str
    manifest_hash: str
    random_state: int
    ratios: Dict[str, float]
    splits: Dict[str, DatasetSplitCounts]
    cross_split_hash_overlaps: int
    leakage_free: bool


class DatasetValidationResponse(BaseModel):
    """Result of on-disk integrity and leakage validation."""

    dataset_id: str
    manifest_hash: str
    valid: bool
    verified_files: int
    missing_files: int
    corrupted_or_modified_files: int
    cross_split_hash_overlaps: int
    issues: List[str]


class DatasetListResponse(BaseModel):
    """List of all imported dataset versions."""

    datasets: List[DatasetOverviewResponse]


class DatasetManifestResponse(BaseModel):
    """Complete dataset manifest document."""

    manifest: Dict[str, Any]
