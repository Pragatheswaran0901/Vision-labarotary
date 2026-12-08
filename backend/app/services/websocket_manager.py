"""Thread-safe WebSocket manager bridging background training threads to asyncio clients."""

import asyncio
import threading
from typing import Any, Dict, List, Optional, Set

from fastapi import WebSocket

from app.core.logging import get_logger
from app.services.training_service import training_service

logger = get_logger(__name__)


class TrainingWebSocketManager:
    """Manages WebSocket subscribers per experiment and relays real Keras telemetry."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._connections: Dict[str, Set[WebSocket]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._registered = False

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            self._loop = loop

    def ensure_registered(self) -> None:
        with self._lock:
            if not self._registered:
                training_service.register_listener(self.handle_training_event)
                self._registered = True

    async def connect(self, experiment_id: str, websocket: WebSocket) -> None:
        """Accept WebSocket client and send an immediate state + history snapshot for reconnection."""
        self.set_event_loop(asyncio.get_running_loop())
        self.ensure_registered()
        await websocket.accept()

        with self._lock:
            self._connections.setdefault(experiment_id, set()).add(websocket)

        snapshot = self._build_snapshot(experiment_id)
        if snapshot is not None:
            await websocket.send_json(snapshot)

    def disconnect(self, experiment_id: str, websocket: WebSocket) -> None:
        with self._lock:
            clients = self._connections.get(experiment_id)
            if clients and websocket in clients:
                clients.discard(websocket)
                if not clients:
                    self._connections.pop(experiment_id, None)

    def _build_snapshot(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        try:
            status_obj = training_service.get_status(experiment_id)
        except LookupError:
            return {
                "type": "snapshot",
                "experiment_id": experiment_id,
                "current_epoch": 0,
                "total_epochs": 0,
                "training_loss": None,
                "validation_loss": None,
                "training_accuracy": None,
                "validation_accuracy": None,
                "elapsed_time": 0.0,
                "estimated_remaining_time": None,
                "status": "unknown",
                "history": [],
            }

        history_items: List[Dict[str, Any]] = []
        try:
            hist_resp = training_service.get_history(experiment_id)
            history_items = [
                {
                    "experiment_id": experiment_id,
                    "current_epoch": item.epoch,
                    "total_epochs": item.total_epochs,
                    "training_loss": item.loss,
                    "validation_loss": item.val_loss,
                    "training_accuracy": item.accuracy,
                    "validation_accuracy": item.val_accuracy,
                    "elapsed_time": item.elapsed_seconds,
                    "estimated_remaining_time": item.eta_seconds,
                    "status": status_obj.status,
                }
                for item in hist_resp.history
            ]
        except LookupError:
            history_items = []

        latest = status_obj.latest_metrics
        return {
            "type": "snapshot",
            "experiment_id": status_obj.experiment_id or experiment_id,
            "current_epoch": status_obj.current_epoch,
            "total_epochs": status_obj.total_epochs,
            "training_loss": latest.loss if latest else None,
            "validation_loss": latest.val_loss if latest else None,
            "training_accuracy": latest.accuracy if latest else None,
            "validation_accuracy": latest.val_accuracy if latest else None,
            "elapsed_time": status_obj.elapsed_seconds,
            "estimated_remaining_time": status_obj.eta_seconds,
            "status": status_obj.status,
            "best_epoch": status_obj.best_epoch,
            "history": history_items,
        }

    def handle_training_event(self, payload: Dict[str, Any]) -> None:
        """Thread-safe callback invoked by TrainingService worker threads."""
        experiment_id = payload.get("experiment_id")
        if not experiment_id:
            return

        with self._lock:
            loop = self._loop
            has_clients = bool(self._connections.get(experiment_id))

        if loop is None or loop.is_closed() or not has_clients:
            return

        loop.call_soon_threadsafe(
            asyncio.create_task,
            self.broadcast(experiment_id, payload),
        )

    async def broadcast(self, experiment_id: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            clients = list(self._connections.get(experiment_id, ()))

        if not clients:
            return

        stale: List[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_json(payload)
            except Exception as exc:
                logger.debug("Dropping disconnected WebSocket for %s: %s", experiment_id, exc)
                stale.append(ws)

        for ws in stale:
            self.disconnect(experiment_id, ws)


ws_manager = TrainingWebSocketManager()
