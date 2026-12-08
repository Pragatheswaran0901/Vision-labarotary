"""Pydantic schemas for CNN architecture inspection and verification."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class LayerSpec(BaseModel):
    """Detailed specification of a single CNN layer."""

    index: int
    name: str
    layer_type: str
    input_shape: List[Optional[int]]
    output_shape: List[Optional[int]]
    params: int
    trainable_params: int
    activation: Optional[str] = None
    filters: Optional[int] = None
    kernel_size: Optional[List[int]] = None
    strides: Optional[List[int]] = None
    padding: Optional[str] = None
    pool_size: Optional[List[int]] = None
    units: Optional[int] = None
    dropout_rate: Optional[float] = None
    description: str = ""
    math_formula: str = ""


class ModelArchitectureResponse(BaseModel):
    """Complete CNN architecture summary and layer-by-layer specification."""

    model_name: str
    framework: str
    input_shape: List[int]
    output_shape: List[int]
    conv2d_layer_count: int
    total_params: int
    trainable_params: int
    non_trainable_params: int
    loss_function: str
    optimizer: str
    classification_threshold: float
    class_mapping: Dict[str, int]
    output_interpretation: str
    verified: bool
    layers: List[LayerSpec]
    extra_notes: Dict[str, Any] = {}


class ConvolutionSimulationRequest(BaseModel):
    """Input matrix and 3x3 kernel for real mathematical convolution simulation."""

    input_matrix: List[List[float]]
    kernel: List[List[float]]
    padding: str = "valid"  # "valid" or "same"
    apply_relu: bool = True
    apply_max_pool: bool = True


class ConvolutionStep(BaseModel):
    """Single sliding-window calculation details."""

    out_row: int
    out_col: int
    patch: List[List[float]]
    products: List[List[float]]
    raw_sum: float
    relu_value: float


class ConvolutionSimulationResponse(BaseModel):
    """Real mathematical outputs of 2D convolution, ReLU, and 2x2 max pooling."""

    padding: str
    raw_feature_map: List[List[float]]
    relu_feature_map: List[List[float]]
    pooled_feature_map: List[List[float]]
    steps: List[ConvolutionStep]
