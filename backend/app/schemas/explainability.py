"""Pydantic schemas for Grad-CAM explainability and intermediate feature map extraction."""

from typing import List, Optional

from pydantic import BaseModel


class GradCamResponse(BaseModel):
    """Genuine Grad-CAM explanation computed from conv2d_3 pre-sigmoid logits."""

    experiment_id: str
    filename: str
    target_class: str
    predicted_class: str
    dog_probability: float
    cat_probability: float
    threshold: float
    target_layer: str
    original_width: int
    original_height: int
    heatmap_min: float
    heatmap_max: float
    heatmap_mean: float
    original_image_data_url: str
    heatmap_data_url: str
    overlay_data_url: str
    disclaimer: str


class FeatureMapItem(BaseModel):
    """Single convolutional filter activation map."""

    filter_index: int
    min_activation: float
    max_activation: float
    mean_activation: float
    data_url: str


class FeatureMapsResponse(BaseModel):
    """Intermediate Conv2D layer activations for an input image."""

    experiment_id: str
    filename: str
    layer_name: str
    total_filters: int
    spatial_height: int
    spatial_width: int
    layer_explanation: str
    filters: List[FeatureMapItem]
    selected_filter: Optional[FeatureMapItem] = None
