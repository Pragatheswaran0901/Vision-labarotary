"""Pydantic schemas for training configuration, live status, and experiment persistence."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TrainingStartRequest(BaseModel):
    """Hyperparameters and execution settings for starting a CNN training run."""

    dataset_id: Optional[str] = None
    epochs: int = Field(default=15, ge=1, le=200)
    batch_size: int = Field(default=16, ge=1, le=128)
    learning_rate: float = Field(default=1e-3, gt=0.0, le=0.1)
    early_stopping_patience: int = Field(default=5, ge=1, le=50)
    random_seed: int = Field(default=42, ge=0, le=2_147_483_647)
    data_augmentation: bool = True


class EpochMetrics(BaseModel):
    """Telemetry snapshot recorded at the end of a single Keras training epoch."""

    epoch: int
    total_epochs: int
    loss: float
    accuracy: float
    val_loss: float
    val_accuracy: float
    elapsed_seconds: float
    eta_seconds: Optional[float] = None


class TrainingStatusResponse(BaseModel):
    """Current or historical training status for an experiment."""

    experiment_id: Optional[str] = None
    dataset_id: Optional[str] = None
    dataset_manifest_hash: Optional[str] = None
    status: str  # idle | running | stopping | completed | stopped | failed
    current_epoch: int = 0
    total_epochs: int = 0
    best_epoch: Optional[int] = None
    latest_metrics: Optional[EpochMetrics] = None
    elapsed_seconds: float = 0.0
    eta_seconds: Optional[float] = None
    checkpoint_path: Optional[str] = None
    error_message: str = ""
    created_at: Optional[str] = None
    completed_at: Optional[str] = None


class TrainingHistoryResponse(BaseModel):
    """Full epoch-by-epoch training history for an experiment."""

    experiment_id: str
    dataset_id: str
    status: str
    best_epoch: Optional[int] = None
    history: List[EpochMetrics]


class ExperimentSummary(BaseModel):
    """Persisted experiment record."""

    experiment_id: str
    dataset_id: str
    dataset_manifest_hash: str
    status: str
    hyperparameters: Dict[str, Any]
    random_seed: int
    current_epoch: int
    total_epochs: int
    best_epoch: Optional[int] = None
    val_metrics: Dict[str, Any] = {}
    test_metrics: Dict[str, Any] = {}
    checkpoint_path: str
    duration_seconds: float
    error_message: str = ""
    created_at: str
    completed_at: Optional[str] = None


class ExperimentListResponse(BaseModel):
    """List of recorded training experiments."""

    experiments: List[ExperimentSummary]
