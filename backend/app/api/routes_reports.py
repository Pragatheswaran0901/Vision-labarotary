"""Automated PDF, CSV, and JSON research report download routes."""

import json
from typing import Optional

from fastapi import APIRouter, Query
from fastapi.responses import Response

from app.api.errors import translate_service_error
from app.services.report_service import report_service

router = APIRouter(prefix="/api/reports", tags=["Reports"])


@router.get("/pdf")
def download_pdf_report(experiment_id: Optional[str] = Query(default=None)) -> Response:
    """Generate and stream a ReportLab PDF experiment report."""
    try:
        pdf_bytes = report_service.generate_pdf_report(experiment_id=experiment_id)
        name_tag = experiment_id or "latest"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="vision_lab_report_{name_tag}.pdf"'},
        )
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/csv")
def download_csv_report(experiment_id: Optional[str] = Query(default=None)) -> Response:
    """Generate and stream per-image test predictions CSV."""
    try:
        csv_text = report_service.generate_csv_report(experiment_id=experiment_id)
        name_tag = experiment_id or "latest"
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="vision_lab_predictions_{name_tag}.csv"'},
        )
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.get("/json")
def download_json_report(experiment_id: Optional[str] = Query(default=None)) -> Response:
    """Generate and stream complete JSON experiment artifact."""
    try:
        payload = report_service.generate_json_report(experiment_id=experiment_id)
        name_tag = payload["experiment"]["experiment_id"]
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="vision_lab_report_{name_tag}.json"'},
        )
    except Exception as exc:
        raise translate_service_error(exc) from exc
