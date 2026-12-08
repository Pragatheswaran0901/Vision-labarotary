"""Dataset upload, directory import, inspection, splitting, and validation routes."""

from typing import Optional

from fastapi import APIRouter, File, Form, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.api.errors import translate_service_error
from app.schemas.dataset import (
    DatasetImagesResponse,
    DatasetListResponse,
    DatasetManifestResponse,
    DatasetOverviewResponse,
    DatasetSplitsResponse,
    DatasetValidationResponse,
    DirectoryImportRequest,
)
from app.services.dataset_service import dataset_service

router = APIRouter(prefix="/api/dataset", tags=["Dataset"])


@router.post("/upload", response_model=DatasetOverviewResponse, status_code=201)
async def upload_dataset_zip(
    file: UploadFile = File(...),
    attribution: str = Form(default=""),
) -> DatasetOverviewResponse:
    """Upload a ZIP archive containing Cat/ and Dog/ directories."""
    try:
        raw_bytes = await file.read()
        return dataset_service.ingest_zip_bytes(
            zip_bytes=raw_bytes,
            source_name=file.filename or "dataset.zip",
            attribution=attribution,
        )
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.post("/import-directory", response_model=DatasetOverviewResponse, status_code=201)
def import_dataset_directory(payload: DirectoryImportRequest) -> DatasetOverviewResponse:
    """Import an existing local directory containing Cat/ and Dog/ folders."""
    try:
        return dataset_service.ingest_directory(
            directory_path=payload.directory_path,
            dataset_name=payload.dataset_name,
            attribution=payload.attribution,
        )
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/versions", response_model=DatasetListResponse)
def list_dataset_versions() -> DatasetListResponse:
    """List all imported dataset versions."""
    return DatasetListResponse(datasets=dataset_service.list_datasets())


@router.get("/overview", response_model=DatasetOverviewResponse)
def get_dataset_overview(dataset_id: Optional[str] = Query(default=None)) -> DatasetOverviewResponse:
    """Get summary statistics and split counts for the active or specified dataset."""
    try:
        return dataset_service.get_overview(dataset_id=dataset_id)
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/images", response_model=DatasetImagesResponse)
def get_dataset_images(
    dataset_id: Optional[str] = Query(default=None),
    split: Optional[str] = Query(default=None),
    label: Optional[str] = Query(default=None),
    status: str = Query(default="accepted"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=100),
) -> DatasetImagesResponse:
    """Return paginated image records filtered by split, label, and status."""
    try:
        return dataset_service.list_images(
            dataset_id=dataset_id,
            split=split,
            label=label,
            status=status,
            page=page,
            page_size=page_size,
        )
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/images/{dataset_id}/{image_id}/file")
def get_dataset_image_file(dataset_id: str, image_id: str) -> FileResponse:
    """Stream an image file belonging to a specific dataset version."""
    try:
        path = dataset_service.get_image_path(dataset_id=dataset_id, image_id=image_id)
        return FileResponse(path)
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/splits", response_model=DatasetSplitsResponse)
def get_dataset_splits(dataset_id: Optional[str] = Query(default=None)) -> DatasetSplitsResponse:
    """Return deterministic 80/10/10 partition counts and leakage verification."""
    try:
        return dataset_service.get_splits(dataset_id=dataset_id)
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.post("/validate", response_model=DatasetValidationResponse)
def validate_dataset(dataset_id: Optional[str] = Query(default=None)) -> DatasetValidationResponse:
    """Verify on-disk file integrity, checksums, and zero cross-split leakage."""
    try:
        return dataset_service.validate_dataset(dataset_id=dataset_id)
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/manifest", response_model=DatasetManifestResponse)
def get_dataset_manifest(
    dataset_id: Optional[str] = Query(default=None),
    download: bool = Query(default=False),
) -> JSONResponse | DatasetManifestResponse:
    """Return or download the full dataset manifest JSON."""
    try:
        manifest = dataset_service.get_manifest(dataset_id=dataset_id)
        if download:
            return JSONResponse(
                content=manifest,
                headers={
                    "Content-Disposition": f'attachment; filename="{manifest["dataset_id"]}_manifest.json"'
                },
            )
        return DatasetManifestResponse(manifest=manifest)
    except Exception as exc:
        raise translate_service_error(exc) from exc
