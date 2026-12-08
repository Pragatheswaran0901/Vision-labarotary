"""Shared HTTP error translation helpers for thin FastAPI route handlers."""

from fastapi import HTTPException


def translate_service_error(exc: Exception) -> HTTPException:
    """Translate domain exceptions into appropriate HTTP status codes."""
    if isinstance(exc, LookupError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, RuntimeError):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))
