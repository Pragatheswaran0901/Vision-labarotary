"""Executive dashboard overview route."""

from typing import Any, Dict

from fastapi import APIRouter

from app.services.dashboard_service import get_dashboard_overview

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/overview")
def dashboard_overview() -> Dict[str, Any]:
    """Return aggregated real-time dataset, model, training, and evaluation metrics."""
    return get_dashboard_overview()
