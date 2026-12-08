"""CNN architecture inspection and convolution simulator routes."""

from fastapi import APIRouter

from app.api.errors import translate_service_error
from app.schemas.model import (
    ConvolutionSimulationRequest,
    ConvolutionSimulationResponse,
    ModelArchitectureResponse,
)
from app.services.model_service import get_architecture_spec, simulate_convolution

router = APIRouter(prefix="/api/model", tags=["Model"])


@router.get("/architecture", response_model=ModelArchitectureResponse)
def get_model_architecture() -> ModelArchitectureResponse:
    """Return verified layer-by-layer specification of the exact 3-Conv2D CNN."""
    try:
        return get_architecture_spec()
    except Exception as exc:
        raise translate_service_error(exc) from exc


@router.post("/simulate-convolution", response_model=ConvolutionSimulationResponse)
def run_convolution_simulation(payload: ConvolutionSimulationRequest) -> ConvolutionSimulationResponse:
    """Execute exact 3x3 convolution, ReLU activation, and 2x2 max pooling on a matrix."""
    try:
        return simulate_convolution(payload)
    except Exception as exc:
        raise translate_service_error(exc) from exc
