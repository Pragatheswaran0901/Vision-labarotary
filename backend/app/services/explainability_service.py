"""Genuine Grad-CAM (conv2d_3 pre-sigmoid logits) and intermediate Conv2D feature map extraction."""

import base64
import io
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import keras
import numpy as np
import tensorflow as tf
from PIL import Image

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.explainability import (
    FeatureMapItem,
    FeatureMapsResponse,
    GradCamResponse,
)
from app.services.model_service import verify_model_architecture
from app.services.preprocessing import preprocess_pil_image, validate_and_decode_image_bytes
from app.services.training_service import training_service

logger = get_logger(__name__)

_LAYER_EXPLANATIONS: Dict[str, str] = {
    "conv2d_1": (
        "Layer 1 (32 filters, 128x128): Extracts low-level visual primitives such as oriented edges, "
        "color contrasts, whiskers, and fur texture gradients directly from the RGB input."
    ),
    "conv2d_2": (
        "Layer 2 (64 filters, 64x64): Combines Layer 1 primitives into mid-level spatial motifs "
        "like ear contours, eye regions, snout shapes, and coat patterns."
    ),
    "conv2d_3": (
        "Layer 3 (128 filters, 32x32): Captures high-level class-discriminative semantic concepts "
        "used by the dense classifier and Grad-CAM spatial attribution."
    ),
}


def _rgb_array_to_data_url(rgb_arr: np.ndarray) -> str:
    img = Image.fromarray(rgb_arr.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _grayscale_map_to_data_url(act_2d: np.ndarray, target_size: int = 96) -> str:
    """Normalize a 2D activation map to [0, 255] and render a clean cyan-slate visualization."""
    arr = act_2d.astype(np.float32)
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    if max_v - min_v > 1e-8:
        norm = (arr - min_v) / (max_v - min_v)
    else:
        norm = np.zeros_like(arr, dtype=np.float32)
    u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_VIRIDIS)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(colored_rgb, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
    return _rgb_array_to_data_url(resized)


class ExplainabilityService:
    """Provides genuine Grad-CAM attributions and real intermediate Conv2D feature maps."""

    def generate_gradcam(
        self,
        raw_bytes: bytes,
        filename: str,
        target_class: Optional[str] = None,
        experiment_id: Optional[str] = None,
    ) -> GradCamResponse:
        if len(raw_bytes) > settings.MAX_IMAGE_UPLOAD_BYTES:
            raise ValueError("Uploaded image exceeds maximum size limit.")

        rgb_img, info = validate_and_decode_image_bytes(
            raw_bytes=raw_bytes,
            allowed_extensions=settings.ALLOWED_DATASET_EXTENSIONS,
            filename=filename,
        )
        tensor, _ = preprocess_pil_image(rgb_img)
        batch = tf.convert_to_tensor(np.expand_dims(tensor, axis=0), dtype=tf.float32)

        exp_row = training_service.resolve_experiment(experiment_id, require_checkpoint=True)
        exp_id = exp_row["experiment_id"]
        checkpoint_path = Path(exp_row["checkpoint_path"])

        model = keras.models.load_model(checkpoint_path)
        try:
            verify_model_architecture(model)
            conv3_layer = model.get_layer("conv2d_3")
            dense_layer = model.get_layer("dense_128")
            out_layer = model.get_layer("output_sigmoid")

            grad_model = keras.Model(
                inputs=model.inputs[0],
                outputs=[conv3_layer.output, dense_layer.output, out_layer.output],
            )

            # Determine predicted probabilities first
            _, _, prob_tensor = grad_model(batch, training=False)
            dog_prob = round(float(np.clip(prob_tensor.numpy()[0][0], 0.0, 1.0)), 6)
            cat_prob = round(1.0 - dog_prob, 6)
            predicted_class = "Dog" if dog_prob >= settings.CLASSIFICATION_THRESHOLD else "Cat"

            resolved_target = (target_class or predicted_class).strip().capitalize()
            if resolved_target not in ("Cat", "Dog"):
                raise ValueError("target_class must be 'Cat' or 'Dog'.")

            with tf.GradientTape() as tape:
                conv_outputs, dense_h, _ = grad_model(batch, training=False)
                # Use exact pre-sigmoid logit z = W*h + b to avoid sigmoid saturation
                out_kernel, out_bias = out_layer.weights[0], out_layer.weights[1]
                pre_sigmoid_logit = tf.linalg.matmul(dense_h, out_kernel) + out_bias
                target_score = pre_sigmoid_logit[:, 0] if resolved_target == "Dog" else -pre_sigmoid_logit[:, 0]

            grads = tape.gradient(target_score, conv_outputs)
            if grads is None:
                raise RuntimeError("Failed to compute Grad-CAM gradients for conv2d_3.")

            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            conv_map = conv_outputs[0]
            heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
            heatmap = tf.maximum(heatmap, 0.0)
            heatmap_np = heatmap.numpy().astype(np.float32)

            if not np.all(np.isfinite(heatmap_np)):
                raise RuntimeError("Non-finite values encountered in Grad-CAM computation.")

            max_val = float(np.max(heatmap_np))
            if max_val > 1e-12:
                heatmap_norm = heatmap_np / max_val
            else:
                heatmap_norm = np.zeros_like(heatmap_np, dtype=np.float32)
        finally:
            keras.backend.clear_session()

        orig_np = np.asarray(rgb_img, dtype=np.uint8)
        orig_h, orig_w = orig_np.shape[:2]

        resized_heatmap = cv2.resize(heatmap_norm, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        resized_heatmap = np.clip(resized_heatmap, 0.0, 1.0)

        heatmap_u8 = np.uint8(255.0 * resized_heatmap)
        heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay_rgb = np.clip(0.58 * orig_np.astype(np.float32) + 0.42 * heatmap_rgb.astype(np.float32), 0, 255).astype(
            np.uint8
        )

        return GradCamResponse(
            experiment_id=exp_id,
            filename=Path(filename).name,
            target_class=resolved_target,
            predicted_class=predicted_class,
            dog_probability=dog_prob,
            cat_probability=cat_prob,
            threshold=settings.CLASSIFICATION_THRESHOLD,
            target_layer="conv2d_3",
            original_width=info.width,
            original_height=info.height,
            heatmap_min=round(float(np.min(resized_heatmap)), 6),
            heatmap_max=round(float(np.max(resized_heatmap)), 6),
            heatmap_mean=round(float(np.mean(resized_heatmap)), 6),
            original_image_data_url=_rgb_array_to_data_url(orig_np),
            heatmap_data_url=_rgb_array_to_data_url(heatmap_rgb),
            overlay_data_url=_rgb_array_to_data_url(overlay_rgb),
            disclaimer=(
                "Grad-CAM highlights image regions that positively influenced the pre-sigmoid class logit "
                "in conv2d_3. It reveals spatial correlation, not causal human-like reasoning."
            ),
        )

    def extract_feature_maps(
        self,
        raw_bytes: bytes,
        filename: str,
        layer_name: str = "conv2d_1",
        start_filter: int = 0,
        limit: int = 16,
        selected_filter_index: Optional[int] = None,
        experiment_id: Optional[str] = None,
    ) -> FeatureMapsResponse:
        if layer_name not in _LAYER_EXPLANATIONS:
            raise ValueError("layer_name must be one of: conv2d_1, conv2d_2, conv2d_3.")
        if limit < 1 or limit > 64:
            raise ValueError("limit must be between 1 and 64.")

        rgb_img, _ = validate_and_decode_image_bytes(
            raw_bytes=raw_bytes,
            allowed_extensions=settings.ALLOWED_DATASET_EXTENSIONS,
            filename=filename,
        )
        tensor, _ = preprocess_pil_image(rgb_img)
        batch = np.expand_dims(tensor, axis=0).astype(np.float32)

        exp_row = training_service.resolve_experiment(experiment_id, require_checkpoint=True)
        exp_id = exp_row["experiment_id"]
        checkpoint_path = Path(exp_row["checkpoint_path"])

        model = keras.models.load_model(checkpoint_path)
        try:
            verify_model_architecture(model)
            target_layer = model.get_layer(layer_name)
            act_model = keras.Model(inputs=model.inputs[0], outputs=target_layer.output)
            activations = act_model(batch, training=False).numpy()[0]  # (H, W, C)
        finally:
            keras.backend.clear_session()

        spatial_h, spatial_w, total_filters = activations.shape
        safe_start = max(0, min(start_filter, total_filters - 1))
        safe_end = min(total_filters, safe_start + limit)

        items: List[FeatureMapItem] = []
        for idx in range(safe_start, safe_end):
            fmap = activations[:, :, idx]
            items.append(
                FeatureMapItem(
                    filter_index=idx,
                    min_activation=round(float(np.min(fmap)), 6),
                    max_activation=round(float(np.max(fmap)), 6),
                    mean_activation=round(float(np.mean(fmap)), 6),
                    data_url=_grayscale_map_to_data_url(fmap),
                )
            )

        selected_item: Optional[FeatureMapItem] = None
        if selected_filter_index is not None:
            if not (0 <= selected_filter_index < total_filters):
                raise ValueError(f"selected_filter_index must be in [0, {total_filters - 1}].")
            fmap = activations[:, :, selected_filter_index]
            selected_item = FeatureMapItem(
                filter_index=selected_filter_index,
                min_activation=round(float(np.min(fmap)), 6),
                max_activation=round(float(np.max(fmap)), 6),
                mean_activation=round(float(np.mean(fmap)), 6),
                data_url=_grayscale_map_to_data_url(fmap, target_size=192),
            )
        elif items:
            fmap = activations[:, :, items[0].filter_index]
            selected_item = FeatureMapItem(
                filter_index=items[0].filter_index,
                min_activation=items[0].min_activation,
                max_activation=items[0].max_activation,
                mean_activation=items[0].mean_activation,
                data_url=_grayscale_map_to_data_url(fmap, target_size=192),
            )

        return FeatureMapsResponse(
            experiment_id=exp_id,
            filename=Path(filename).name,
            layer_name=layer_name,
            total_filters=int(total_filters),
            spatial_height=int(spatial_h),
            spatial_width=int(spatial_w),
            layer_explanation=_LAYER_EXPLANATIONS[layer_name],
            filters=items,
            selected_filter=selected_item,
        )


explainability_service = ExplainabilityService()
