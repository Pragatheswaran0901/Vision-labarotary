"""Application configuration and immutable deep learning invariants."""

from pathlib import Path
from typing import Tuple

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized configuration for Vision AI Laboratory."""

    model_config = SettingsConfigDict(
        env_prefix="VISION_LAB_",
        env_file=".env",
        extra="ignore",
    )

    APP_NAME: str = "Vision AI Laboratory"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Storage paths
    STORAGE_DIR: Path = BACKEND_ROOT / "storage"
    DATASETS_DIR: Path = BACKEND_ROOT / "storage" / "datasets"
    QUARANTINE_DIR: Path = BACKEND_ROOT / "storage" / "quarantine"
    MANIFESTS_DIR: Path = BACKEND_ROOT / "storage" / "manifests"
    CHECKPOINTS_DIR: Path = BACKEND_ROOT / "storage" / "checkpoints"
    REPORTS_DIR: Path = BACKEND_ROOT / "storage" / "reports"
    DB_PATH: Path = BACKEND_ROOT / "storage" / "vision_lab.db"

    # Strict CNN & preprocessing constants (cannot be altered)
    IMAGE_WIDTH: int = 128
    IMAGE_HEIGHT: int = 128
    IMAGE_CHANNELS: int = 3
    CLASS_NAMES: Tuple[str, str] = ("Cat", "Dog")
    CLASSIFICATION_THRESHOLD: float = 0.5
    EXPECTED_CONV_LAYERS: int = 3
    EXPECTED_TRAINABLE_PARAMS: int = 4_287_809

    # Deterministic dataset splitting (80% / 10% / 10%)
    TRAIN_RATIO: float = 0.80
    VAL_RATIO: float = 0.10
    TEST_RATIO: float = 0.10
    SPLIT_RANDOM_STATE: int = 42

    # Upload & security constraints
    MAX_ZIP_UPLOAD_BYTES: int = 500 * 1024 * 1024  # 500 MB
    MAX_IMAGE_UPLOAD_BYTES: int = 20 * 1024 * 1024  # 20 MB
    ALLOWED_DATASET_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    ALLOWED_INFERENCE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")

    # CORS
    CORS_ORIGINS: Tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    )

    def ensure_directories(self) -> None:
        """Create required persistent storage directories."""
        for directory in (
            self.STORAGE_DIR,
            self.DATASETS_DIR,
            self.QUARANTINE_DIR,
            self.MANIFESTS_DIR,
            self.CHECKPOINTS_DIR,
            self.REPORTS_DIR,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
