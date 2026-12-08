"""Shared image validation and preprocessing pipeline for training, evaluation, and inference."""

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import settings


@dataclass(frozen=True)
class ValidatedImageInfo:
    """Metadata extracted from a validated image."""

    width: int
    height: int
    image_format: str
    raw_sha256: str
    pixel_sha256: str


def compute_bytes_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def validate_and_decode_image_bytes(
    raw_bytes: bytes,
    allowed_extensions: Tuple[str, ...] = settings.ALLOWED_DATASET_EXTENSIONS,
    filename: Optional[str] = None,
) -> Tuple[Image.Image, ValidatedImageInfo]:
    """Validate raw image bytes, normalize EXIF orientation, and convert to RGB PIL Image.

    Raises:
        ValueError: If filename extension, integrity check, or decoding fails.
    """
    if not raw_bytes:
        raise ValueError("Empty image payload.")

    if filename is not None:
        ext = Path(filename).suffix.lower()
        if ext not in allowed_extensions:
            raise ValueError(f"Unsupported file extension '{ext}'. Allowed: {allowed_extensions}")

    raw_sha256 = compute_bytes_sha256(raw_bytes)

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            image_format = (probe.format or "").upper()
            probe.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            img_oriented = ImageOps.exif_transpose(img)
            rgb_img = img_oriented.convert("RGB")
            width, height = rgb_img.size
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ValueError(f"Corrupted or unreadable image: {exc}") from exc

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}.")

    pixel_hasher = hashlib.sha256()
    pixel_hasher.update(f"{width}x{height}:".encode("ascii"))
    pixel_hasher.update(rgb_img.tobytes())
    pixel_sha256 = pixel_hasher.hexdigest()

    info = ValidatedImageInfo(
        width=width,
        height=height,
        image_format=image_format or "UNKNOWN",
        raw_sha256=raw_sha256,
        pixel_sha256=pixel_sha256,
    )
    return rgb_img, info


def preprocess_pil_image(
    rgb_image: Image.Image,
    label: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[int]]:
    """Preprocess an RGB PIL image into a normalized (128, 128, 3) float32 NumPy tensor.

    Steps:
        1. Ensure RGB mode.
        2. Resize to 128 x 128 using bilinear resampling.
        3. Convert to float32 NumPy array.
        4. Normalize pixel values by 1/255.0.
        5. Return (tensor, label).
    """
    if rgb_image.mode != "RGB":
        rgb_image = rgb_image.convert("RGB")

    resized = rgb_image.resize(
        (settings.IMAGE_WIDTH, settings.IMAGE_HEIGHT),
        resample=Image.Resampling.BILINEAR,
    )
    tensor = np.asarray(resized, dtype=np.float32) / 255.0
    return tensor, label


def preprocess_image_bytes(
    raw_bytes: bytes,
    label: Optional[int] = None,
    allowed_extensions: Tuple[str, ...] = settings.ALLOWED_INFERENCE_EXTENSIONS,
    filename: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[int], ValidatedImageInfo]:
    """Validate and preprocess raw image bytes identically for inference and evaluation."""
    rgb_img, info = validate_and_decode_image_bytes(
        raw_bytes=raw_bytes,
        allowed_extensions=allowed_extensions,
        filename=filename,
    )
    tensor, out_label = preprocess_pil_image(rgb_img, label=label)
    return tensor, out_label, info


def preprocess_image_path(
    image_path: Path,
    label: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[int]]:
    """Load, validate, and preprocess an image file from disk."""
    raw_bytes = image_path.read_bytes()
    tensor, out_label, _ = preprocess_image_bytes(
        raw_bytes=raw_bytes,
        label=label,
        allowed_extensions=settings.ALLOWED_DATASET_EXTENSIONS,
        filename=image_path.name,
    )
    return tensor, out_label
