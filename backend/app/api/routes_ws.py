"""WebSocket routes for real-time training telemetry."""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.services.websocket_manager import ws_manager

router = APIRouter(tags=["WebSocket"])


@router.websocket("/ws/training/{experiment_id}")
async def training_telemetry_ws(websocket: WebSocket, experiment_id: str) -> None:
    """Stream real-time Keras epoch telemetry and support seamless reconnection."""
    await ws_manager.connect(experiment_id, websocket)
    try:
        while True:
            # Keep connection alive and handle optional client ping messages
            message = await websocket.receive_text()
            if message.strip().lower() == "ping":
                await websocket.send_json({"type": "pong", "experiment_id": experiment_id})
    except WebSocketDisconnect:
        pass
    finally:
        ws_manager.disconnect(experiment_id, websocket)
