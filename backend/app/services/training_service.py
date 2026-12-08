"""Thread-safe TensorFlow/Keras training service with independent checkpoint persistence."""

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import keras
import numpy as np
import tensorflow as tf

from app.core.config import settings
from app.core.database import db
from app.core.logging import get_logger
from app.schemas.training import (
    EpochMetrics,
    ExperimentSummary,
    TrainingHistoryResponse,
    TrainingStartRequest,
    TrainingStatusResponse,
)
from app.services.dataset_service import dataset_service
from app.services.model_service import build_cnn_model, get_architecture_spec
from app.services.preprocessing import preprocess_image_path

logger = get_logger(__name__)

TelemetryListener = Callable[[Dict[str, Any]], None]


def _load_split_tensors(records: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """Load and preprocess image tensors for a given split using the canonical preprocessing pipeline."""
    images: List[np.ndarray] = []
    labels: List[int] = []
    for rec in records:
        tensor, label = preprocess_image_path(Path(rec["stored_path"]), label=int(rec["label_index"]))
        images.append(tensor)
        labels.append(int(label))
    if not images:
        raise ValueError("Dataset split is empty.")
    x = np.stack(images, axis=0).astype(np.float32)
    y = np.asarray(labels, dtype=np.float32).reshape(-1, 1)
    return x, y


def _augment_training_batch(image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Apply label-preserving augmentations to training batches only."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.08)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


class _LiveTrainingCallback(keras.callbacks.Callback):
    """Keras callback recording real epoch metrics, handling safe stops, and emitting telemetry."""

    def __init__(
        self,
        experiment_id: str,
        total_epochs: int,
        start_time: float,
        stop_event: threading.Event,
        on_epoch_recorded: Callable[[EpochMetrics], None],
    ) -> None:
        super().__init__()
        self.experiment_id = experiment_id
        self.total_epochs = total_epochs
        self.start_time = start_time
        self.stop_event = stop_event
        self.on_epoch_recorded = on_epoch_recorded

    def on_train_batch_end(self, batch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if self.stop_event.is_set():
            self.model.stop_training = True

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        logs = logs or {}
        elapsed = max(0.0, time.perf_counter() - self.start_time)
        completed_epochs = epoch + 1
        avg_per_epoch = elapsed / completed_epochs
        remaining = max(0, self.total_epochs - completed_epochs)
        eta = round(avg_per_epoch * remaining, 3)

        metrics = EpochMetrics(
            epoch=completed_epochs,
            total_epochs=self.total_epochs,
            loss=float(logs.get("loss", 0.0)),
            accuracy=float(logs.get("accuracy", 0.0)),
            val_loss=float(logs.get("val_loss", 0.0)),
            val_accuracy=float(logs.get("val_accuracy", 0.0)),
            elapsed_seconds=round(elapsed, 3),
            eta_seconds=eta,
        )
        self.on_epoch_recorded(metrics)

        if self.stop_event.is_set():
            self.model.stop_training = True


class TrainingService:
    """Thread-safe training orchestrator managing background TensorFlow jobs and checkpoints."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_experiment_id: Optional[str] = None
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._listeners: List[TelemetryListener] = []
        self._live_state: Optional[Dict[str, Any]] = None

    def register_listener(self, listener: TelemetryListener) -> None:
        """Register a callback invoked on training status and epoch telemetry updates."""
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def unregister_listener(self, listener: TelemetryListener) -> None:
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def _emit_telemetry(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(payload)
            except Exception as exc:
                logger.warning("Telemetry listener error: %s", exc)

    def is_training_active(self) -> bool:
        with self._lock:
            return self._worker_thread is not None and self._worker_thread.is_alive()

    def start_training(self, request: TrainingStartRequest) -> TrainingStatusResponse:
        """Validate dataset, create an experiment record, and launch background training."""
        with self._lock:
            if self.is_training_active():
                raise RuntimeError(
                    f"Training is already active for experiment '{self._active_experiment_id}'. "
                    "Stop or wait for the current run before starting another."
                )

            overview = dataset_service.get_overview(request.dataset_id)
            if overview.train_count == 0 or overview.val_count == 0:
                raise ValueError("Dataset must contain non-empty train and validation splits.")

            settings.ensure_directories()
            ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            experiment_id = f"exp_{ts_tag}_{uuid.uuid4().hex[:6]}"
            checkpoint_path = settings.CHECKPOINTS_DIR / f"{experiment_id}_best.keras"
            created_at = datetime.now(timezone.utc).isoformat()

            # Build architecture metadata snapshot before starting thread
            arch_spec = get_architecture_spec().model_dump()
            hyperparams = request.model_dump()
            hyperparams["dataset_id"] = overview.dataset_id

            with db.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO experiments (
                        experiment_id, dataset_id, dataset_manifest_hash, status,
                        hyperparameters_json, architecture_json, random_seed,
                        current_epoch, total_epochs, best_epoch,
                        history_json, val_metrics_json, test_metrics_json,
                        checkpoint_path, duration_seconds, error_message, created_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, NULL, '[]', '{}', '{}', ?, 0.0, '', ?, NULL)
                    """,
                    (
                        experiment_id,
                        overview.dataset_id,
                        overview.manifest_hash,
                        "running",
                        json.dumps(hyperparams),
                        json.dumps(arch_spec),
                        request.random_seed,
                        request.epochs,
                        str(checkpoint_path),
                        created_at,
                    ),
                )

            self._active_experiment_id = experiment_id
            self._stop_event = threading.Event()
            self._live_state = {
                "experiment_id": experiment_id,
                "dataset_id": overview.dataset_id,
                "dataset_manifest_hash": overview.manifest_hash,
                "status": "running",
                "current_epoch": 0,
                "total_epochs": request.epochs,
                "best_epoch": None,
                "latest_metrics": None,
                "elapsed_seconds": 0.0,
                "eta_seconds": None,
                "checkpoint_path": str(checkpoint_path),
                "error_message": "",
                "created_at": created_at,
                "completed_at": None,
            }

            self._worker_thread = threading.Thread(
                target=self._run_training_worker,
                args=(experiment_id, overview.dataset_id, overview.manifest_hash, request, checkpoint_path),
                name=f"trainer-{experiment_id}",
                daemon=True,
            )
            self._worker_thread.start()

            self._emit_telemetry(
                {
                    "type": "training_status",
                    "experiment_id": experiment_id,
                    "current_epoch": 0,
                    "total_epochs": request.epochs,
                    "training_loss": None,
                    "validation_loss": None,
                    "training_accuracy": None,
                    "validation_accuracy": None,
                    "elapsed_time": 0.0,
                    "estimated_remaining_time": None,
                    "status": "running",
                }
            )
            return TrainingStatusResponse(**self._live_state)

    def _run_training_worker(
        self,
        experiment_id: str,
        dataset_id: str,
        manifest_hash: str,
        request: TrainingStartRequest,
        checkpoint_path: Path,
    ) -> None:
        start_time = time.perf_counter()
        history_records: List[EpochMetrics] = []
        best_val_loss = float("inf")
        best_epoch: Optional[int] = None
        best_val_metrics: Dict[str, Any] = {}

        try:
            keras.utils.set_random_seed(request.random_seed)
            np.random.seed(request.random_seed)
            tf.random.set_seed(request.random_seed)

            # Strictly load ONLY train and val splits — test split remains untouched
            train_records = dataset_service.get_split_records(dataset_id, "train")
            val_records = dataset_service.get_split_records(dataset_id, "val")
            x_train, y_train = _load_split_tensors(train_records)
            x_val, y_val = _load_split_tensors(val_records)

            train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
            train_ds = train_ds.shuffle(
                buffer_size=max(1, len(x_train)),
                seed=request.random_seed,
                reshuffle_each_iteration=True,
            )
            train_ds = train_ds.batch(request.batch_size)
            if request.data_augmentation:
                train_ds = train_ds.map(_augment_training_batch, num_parallel_calls=tf.data.AUTOTUNE)
            train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

            # Never augment validation data
            val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(request.batch_size).prefetch(tf.data.AUTOTUNE)

            model = build_cnn_model(learning_rate=request.learning_rate, seed=request.random_seed)

            def on_epoch_recorded(metrics: EpochMetrics) -> None:
                nonlocal best_val_loss, best_epoch, best_val_metrics
                history_records.append(metrics)
                if metrics.val_loss < best_val_loss:
                    best_val_loss = metrics.val_loss
                    best_epoch = metrics.epoch
                    best_val_metrics = {
                        "best_epoch": best_epoch,
                        "val_loss": round(metrics.val_loss, 6),
                        "val_accuracy": round(metrics.val_accuracy, 6),
                        "train_loss": round(metrics.loss, 6),
                        "train_accuracy": round(metrics.accuracy, 6),
                    }

                with self._lock:
                    if self._live_state and self._live_state["experiment_id"] == experiment_id:
                        self._live_state["current_epoch"] = metrics.epoch
                        self._live_state["best_epoch"] = best_epoch
                        self._live_state["latest_metrics"] = metrics
                        self._live_state["elapsed_seconds"] = metrics.elapsed_seconds
                        self._live_state["eta_seconds"] = metrics.eta_seconds

                db.execute(
                    """
                    UPDATE experiments
                    SET current_epoch = ?, best_epoch = ?, history_json = ?,
                        val_metrics_json = ?, duration_seconds = ?
                    WHERE experiment_id = ?
                    """,
                    (
                        metrics.epoch,
                        best_epoch,
                        json.dumps([m.model_dump() for m in history_records]),
                        json.dumps(best_val_metrics),
                        metrics.elapsed_seconds,
                        experiment_id,
                    ),
                )

                self._emit_telemetry(
                    {
                        "type": "epoch_end",
                        "experiment_id": experiment_id,
                        "current_epoch": metrics.epoch,
                        "total_epochs": metrics.total_epochs,
                        "training_loss": metrics.loss,
                        "validation_loss": metrics.val_loss,
                        "training_accuracy": metrics.accuracy,
                        "validation_accuracy": metrics.val_accuracy,
                        "elapsed_time": metrics.elapsed_seconds,
                        "estimated_remaining_time": metrics.eta_seconds,
                        "status": "stopping" if self._stop_event.is_set() else "running",
                    }
                )

            callbacks = [
                keras.callbacks.ModelCheckpoint(
                    filepath=str(checkpoint_path),
                    monitor="val_loss",
                    mode="min",
                    save_best_only=True,
                    verbose=0,
                ),
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    mode="min",
                    patience=request.early_stopping_patience,
                    restore_best_weights=True,
                    verbose=0,
                ),
                _LiveTrainingCallback(
                    experiment_id=experiment_id,
                    total_epochs=request.epochs,
                    start_time=start_time,
                    stop_event=self._stop_event,
                    on_epoch_recorded=on_epoch_recorded,
                ),
            ]

            model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=request.epochs,
                shuffle=False,
                callbacks=callbacks,
                verbose=0,
            )

            total_duration = round(max(0.0, time.perf_counter() - start_time), 3)
            was_stopped = self._stop_event.is_set()
            final_status = "stopped" if was_stopped else "completed"

            # Ensure checkpoint exists if at least one epoch ran
            if history_records and not checkpoint_path.exists():
                model.save(str(checkpoint_path))

            completed_at = datetime.now(timezone.utc).isoformat()
            db.execute(
                """
                UPDATE experiments
                SET status = ?, duration_seconds = ?, completed_at = ?,
                    history_json = ?, val_metrics_json = ?, best_epoch = ?
                WHERE experiment_id = ?
                """,
                (
                    final_status,
                    total_duration,
                    completed_at,
                    json.dumps([m.model_dump() for m in history_records]),
                    json.dumps(best_val_metrics),
                    best_epoch,
                    experiment_id,
                ),
            )

            with self._lock:
                if self._live_state and self._live_state["experiment_id"] == experiment_id:
                    self._live_state["status"] = final_status
                    self._live_state["elapsed_seconds"] = total_duration
                    self._live_state["eta_seconds"] = 0.0
                    self._live_state["completed_at"] = completed_at
                    self._live_state["best_epoch"] = best_epoch

            latest = history_records[-1] if history_records else None
            self._emit_telemetry(
                {
                    "type": "training_finished",
                    "experiment_id": experiment_id,
                    "current_epoch": len(history_records),
                    "total_epochs": request.epochs,
                    "training_loss": latest.loss if latest else None,
                    "validation_loss": latest.val_loss if latest else None,
                    "training_accuracy": latest.accuracy if latest else None,
                    "validation_accuracy": latest.val_accuracy if latest else None,
                    "elapsed_time": total_duration,
                    "estimated_remaining_time": 0.0,
                    "status": final_status,
                }
            )
            logger.info(
                "Experiment %s finished (%s) in %.2fs, epochs=%d, best_epoch=%s",
                experiment_id,
                final_status,
                total_duration,
                len(history_records),
                best_epoch,
            )

        except Exception as exc:
            total_duration = round(max(0.0, time.perf_counter() - start_time), 3)
            completed_at = datetime.now(timezone.utc).isoformat()
            err_msg = str(exc)
            logger.exception("Training failed for experiment %s: %s", experiment_id, exc)
            db.execute(
                """
                UPDATE experiments
                SET status = 'failed', error_message = ?, duration_seconds = ?, completed_at = ?
                WHERE experiment_id = ?
                """,
                (err_msg, total_duration, completed_at, experiment_id),
            )
            with self._lock:
                if self._live_state and self._live_state["experiment_id"] == experiment_id:
                    self._live_state["status"] = "failed"
                    self._live_state["error_message"] = err_msg
                    self._live_state["elapsed_seconds"] = total_duration
                    self._live_state["completed_at"] = completed_at

            self._emit_telemetry(
                {
                    "type": "training_failed",
                    "experiment_id": experiment_id,
                    "current_epoch": len(history_records),
                    "total_epochs": request.epochs,
                    "training_loss": None,
                    "validation_loss": None,
                    "training_accuracy": None,
                    "validation_accuracy": None,
                    "elapsed_time": total_duration,
                    "estimated_remaining_time": 0.0,
                    "status": "failed",
                    "error": err_msg,
                }
            )
        finally:
            keras.backend.clear_session()
            with self._lock:
                self._active_experiment_id = None

    def stop_training(self) -> TrainingStatusResponse:
        """Signal the active training worker to stop safely at the next batch/epoch boundary."""
        with self._lock:
            if not self.is_training_active():
                return self.get_status()
            self._stop_event.set()
            if self._live_state is not None:
                self._live_state["status"] = "stopping"
                exp_id = self._live_state["experiment_id"]
                db.execute("UPDATE experiments SET status = 'stopping' WHERE experiment_id = ?", (exp_id,))
            return TrainingStatusResponse(**self._live_state) if self._live_state else self.get_status()

    def wait_for_completion(self, timeout: float = 120.0) -> Optional[TrainingStatusResponse]:
        """Wait for the active training thread to complete (primarily for tests)."""
        thread = self._worker_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        return self.get_status()

    def get_status(self, experiment_id: Optional[str] = None) -> TrainingStatusResponse:
        """Return live training state if active, otherwise load the requested or latest experiment."""
        with self._lock:
            if (
                self._live_state is not None
                and (experiment_id is None or experiment_id == self._live_state["experiment_id"])
                and self.is_training_active()
            ):
                return TrainingStatusResponse(**self._live_state)

        if experiment_id:
            row = db.fetch_one("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,))
            if row is None:
                raise LookupError(f"Experiment '{experiment_id}' not found.")
        else:
            row = db.fetch_one("SELECT * FROM experiments ORDER BY created_at DESC LIMIT 1")
            if row is None:
                return TrainingStatusResponse(status="idle")

        history = [EpochMetrics(**item) for item in json.loads(row["history_json"] or "[]")]
        latest = history[-1] if history else None
        return TrainingStatusResponse(
            experiment_id=row["experiment_id"],
            dataset_id=row["dataset_id"],
            dataset_manifest_hash=row["dataset_manifest_hash"],
            status=row["status"],
            current_epoch=int(row["current_epoch"]),
            total_epochs=int(row["total_epochs"]),
            best_epoch=row["best_epoch"],
            latest_metrics=latest,
            elapsed_seconds=float(row["duration_seconds"]),
            eta_seconds=0.0 if row["status"] in ("completed", "stopped", "failed") else None,
            checkpoint_path=row["checkpoint_path"],
            error_message=row["error_message"] or "",
            created_at=row["created_at"],
            completed_at=row["completed_at"],
        )

    def get_history(self, experiment_id: Optional[str] = None) -> TrainingHistoryResponse:
        if experiment_id:
            row = db.fetch_one("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,))
        else:
            row = db.fetch_one("SELECT * FROM experiments ORDER BY created_at DESC LIMIT 1")
        if row is None:
            raise LookupError("No training experiment found.")
        history = [EpochMetrics(**item) for item in json.loads(row["history_json"] or "[]")]
        return TrainingHistoryResponse(
            experiment_id=row["experiment_id"],
            dataset_id=row["dataset_id"],
            status=row["status"],
            best_epoch=row["best_epoch"],
            history=history,
        )

    def list_experiments(self) -> List[ExperimentSummary]:
        rows = db.fetch_all("SELECT * FROM experiments ORDER BY created_at DESC")
        result: List[ExperimentSummary] = []
        for row in rows:
            result.append(
                ExperimentSummary(
                    experiment_id=row["experiment_id"],
                    dataset_id=row["dataset_id"],
                    dataset_manifest_hash=row["dataset_manifest_hash"],
                    status=row["status"],
                    hyperparameters=json.loads(row["hyperparameters_json"] or "{}"),
                    random_seed=int(row["random_seed"]),
                    current_epoch=int(row["current_epoch"]),
                    total_epochs=int(row["total_epochs"]),
                    best_epoch=row["best_epoch"],
                    val_metrics=json.loads(row["val_metrics_json"] or "{}"),
                    test_metrics=json.loads(row["test_metrics_json"] or "{}"),
                    checkpoint_path=row["checkpoint_path"],
                    duration_seconds=float(row["duration_seconds"]),
                    error_message=row["error_message"] or "",
                    created_at=row["created_at"],
                    completed_at=row["completed_at"],
                )
            )
        return result

    def resolve_experiment(self, experiment_id: Optional[str] = None, require_checkpoint: bool = True) -> Dict[str, Any]:
        """Load an experiment row (defaulting to latest with an existing checkpoint)."""
        if experiment_id:
            row = db.fetch_one("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,))
            if row is None:
                raise LookupError(f"Experiment '{experiment_id}' not found.")
        else:
            row = db.fetch_one(
                """
                SELECT * FROM experiments
                WHERE status IN ('completed', 'stopped')
                ORDER BY created_at DESC LIMIT 1
                """
            )
            if row is None:
                row = db.fetch_one("SELECT * FROM experiments ORDER BY created_at DESC LIMIT 1")
            if row is None:
                raise LookupError("No trained model experiment exists yet. Train a model first.")

        if require_checkpoint:
            ckpt = Path(row["checkpoint_path"])
            if not ckpt.exists():
                raise LookupError(f"Model checkpoint not found for experiment '{row['experiment_id']}'.")
        return row


training_service = TrainingService()
