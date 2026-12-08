"""Exact three-Conv2D-layer CNN builder, compiler, and programmatic verifier."""

from typing import Any, Dict, List, Optional

import keras
import numpy as np
import tensorflow as tf

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.model import (
    ConvolutionSimulationRequest,
    ConvolutionSimulationResponse,
    ConvolutionStep,
    LayerSpec,
    ModelArchitectureResponse,
)

logger = get_logger(__name__)

EXPECTED_LAYER_PARAMS: Dict[str, int] = {
    "input_image": 0,
    "conv2d_1": 896,
    "max_pool_1": 0,
    "conv2d_2": 18_496,
    "max_pool_2": 0,
    "conv2d_3": 73_856,
    "max_pool_3": 0,
    "flatten": 0,
    "dense_128": 4_194_432,
    "dropout": 0,
    "output_sigmoid": 129,
}

EXPECTED_CONV_CONFIGS = [
    {"name": "conv2d_1", "filters": 32, "kernel_size": (3, 3), "strides": (1, 1), "padding": "same", "activation": "relu", "output_shape": (None, 128, 128, 32), "params": 896},
    {"name": "conv2d_2", "filters": 64, "kernel_size": (3, 3), "strides": (1, 1), "padding": "same", "activation": "relu", "output_shape": (None, 64, 64, 64), "params": 18_496},
    {"name": "conv2d_3", "filters": 128, "kernel_size": (3, 3), "strides": (1, 1), "padding": "same", "activation": "relu", "output_shape": (None, 32, 32, 128), "params": 73_856},
]

_LAYER_DOCS: Dict[str, Dict[str, str]] = {
    "input_image": {
        "description": "Normalized RGB input tensor (128x128x3) scaled to [0, 1].",
        "math_formula": "X_norm = X_rgb / 255.0",
    },
    "conv2d_1": {
        "description": "First convolutional block learning low-level edges, color gradients, and textures.",
        "math_formula": "Z1 = ReLU(W1 * X + b1), params = (3*3*3 + 1) * 32 = 896",
    },
    "max_pool_1": {
        "description": "2x2 spatial downsampling reducing resolution from 128x128 to 64x64.",
        "math_formula": "P1[i,j,k] = max_{u,v in 0..1} Z1[2i+u, 2j+v, k]",
    },
    "conv2d_2": {
        "description": "Second convolutional block combining edges into fur, ear, eye, and contour motifs.",
        "math_formula": "Z2 = ReLU(W2 * P1 + b2), params = (3*3*32 + 1) * 64 = 18,496",
    },
    "max_pool_2": {
        "description": "2x2 spatial downsampling reducing resolution from 64x64 to 32x32.",
        "math_formula": "P2[i,j,k] = max_{u,v in 0..1} Z2[2i+u, 2j+v, k]",
    },
    "conv2d_3": {
        "description": "Third convolutional block capturing high-level semantic features (Grad-CAM target).",
        "math_formula": "Z3 = ReLU(W3 * P2 + b3), params = (3*3*64 + 1) * 128 = 73,856",
    },
    "max_pool_3": {
        "description": "2x2 spatial downsampling reducing resolution from 32x32 to 16x16.",
        "math_formula": "P3[i,j,k] = max_{u,v in 0..1} Z3[2i+u, 2j+v, k]",
    },
    "flatten": {
        "description": "Flattens 16x16x128 spatial feature maps into a 32,768-D feature vector.",
        "math_formula": "f = vec(P3) in R^{16*16*128} = R^{32768}",
    },
    "dense_128": {
        "description": "Fully connected hidden layer learning non-linear combinations of spatial features.",
        "math_formula": "h = ReLU(W_d f + b_d), params = (32768 + 1) * 128 = 4,194,432",
    },
    "dropout": {
        "description": "Stochastic regularization zeroing 50% of activations during training only.",
        "math_formula": "h_drop = (m * h) / (1 - 0.5), m ~ Bernoulli(0.5)",
    },
    "output_sigmoid": {
        "description": "Single-unit sigmoid classifier outputting P(Dog | image).",
        "math_formula": "p = sigmoid(w_o^T h_drop + b_o), params = (128 + 1) * 1 = 129",
    },
}


def build_cnn_model(
    learning_rate: float = 1e-3,
    seed: Optional[int] = None,
) -> keras.Model:
    """Build and compile the exact 3-Conv2D CNN architecture from scratch."""
    if seed is not None:
        keras.utils.set_random_seed(seed)

    inputs = keras.Input(
        shape=(settings.IMAGE_HEIGHT, settings.IMAGE_WIDTH, settings.IMAGE_CHANNELS),
        name="input_image",
    )

    # Block 1
    x = keras.layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        strides=(1, 1),
        padding="same",
        activation="relu",
        name="conv2d_1",
    )(inputs)
    x = keras.layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2), name="max_pool_1")(x)

    # Block 2
    x = keras.layers.Conv2D(
        filters=64,
        kernel_size=(3, 3),
        strides=(1, 1),
        padding="same",
        activation="relu",
        name="conv2d_2",
    )(x)
    x = keras.layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2), name="max_pool_2")(x)

    # Block 3
    x = keras.layers.Conv2D(
        filters=128,
        kernel_size=(3, 3),
        strides=(1, 1),
        padding="same",
        activation="relu",
        name="conv2d_3",
    )(x)
    x = keras.layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2), name="max_pool_3")(x)

    # Classification head
    x = keras.layers.Flatten(name="flatten")(x)
    x = keras.layers.Dense(units=128, activation="relu", name="dense_128")(x)
    x = keras.layers.Dropout(rate=0.5, name="dropout")(x)
    outputs = keras.layers.Dense(units=1, activation="sigmoid", name="output_sigmoid")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="vision_lab_cnn_3conv")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )

    verify_model_architecture(model)
    return model


def verify_model_architecture(model: keras.Model) -> None:
    """Strictly verify that the model matches the required 3-Conv2D architecture and 4,287,809 parameters."""
    conv_layers = [layer for layer in model.layers if isinstance(layer, keras.layers.Conv2D)]
    if len(conv_layers) != settings.EXPECTED_CONV_LAYERS:
        raise ValueError(
            f"Architecture violation: expected exactly {settings.EXPECTED_CONV_LAYERS} Conv2D layers, "
            f"found {len(conv_layers)}."
        )

    for layer in model.layers:
        if isinstance(layer, (keras.Model, keras.layers.DepthwiseConv2D, keras.layers.SeparableConv2D)):
            raise ValueError(f"Forbidden nested or alternative convolutional layer detected: {layer.name}")

    for conv_layer, expected in zip(conv_layers, EXPECTED_CONV_CONFIGS):
        if conv_layer.filters != expected["filters"]:
            raise ValueError(f"{conv_layer.name} filters={conv_layer.filters}, expected {expected['filters']}")
        if tuple(conv_layer.kernel_size) != expected["kernel_size"]:
            raise ValueError(f"{conv_layer.name} kernel_size={conv_layer.kernel_size}, expected {expected['kernel_size']}")
        if tuple(conv_layer.strides) != expected["strides"]:
            raise ValueError(f"{conv_layer.name} strides={conv_layer.strides}, expected {expected['strides']}")
        if conv_layer.padding != expected["padding"]:
            raise ValueError(f"{conv_layer.name} padding={conv_layer.padding}, expected {expected['padding']}")
        if conv_layer.activation.__name__ != expected["activation"]:
            raise ValueError(
                f"{conv_layer.name} activation={conv_layer.activation.__name__}, expected {expected['activation']}"
            )
        if tuple(conv_layer.output.shape) != expected["output_shape"]:
            raise ValueError(
                f"{conv_layer.name} output_shape={conv_layer.output.shape}, expected {expected['output_shape']}"
            )
        if conv_layer.count_params() != expected["params"]:
            raise ValueError(
                f"{conv_layer.name} params={conv_layer.count_params()}, expected {expected['params']}"
            )

    output_layer = model.layers[-1]
    if not isinstance(output_layer, keras.layers.Dense) or output_layer.units != 1:
        raise ValueError("Output layer must be Dense(1).")
    if output_layer.activation.__name__ != "sigmoid":
        raise ValueError("Output layer activation must be sigmoid.")

    trainable_params = int(sum(int(tf.keras.backend.count_params(w)) for w in model.trainable_weights))
    non_trainable_params = int(sum(int(tf.keras.backend.count_params(w)) for w in model.non_trainable_weights))

    if trainable_params != settings.EXPECTED_TRAINABLE_PARAMS:
        raise ValueError(
            f"Trainable parameter mismatch: got {trainable_params}, expected {settings.EXPECTED_TRAINABLE_PARAMS}."
        )
    if non_trainable_params != 0:
        raise ValueError(f"Expected 0 non-trainable parameters, got {non_trainable_params}.")


def _shape_to_list(shape: Any) -> List[Optional[int]]:
    return [int(dim) if dim is not None else None for dim in tuple(shape)]


def _tensor_shape_list(tensor_or_list: Any) -> List[Optional[int]]:
    if isinstance(tensor_or_list, (list, tuple)):
        if not tensor_or_list:
            return []
        tensor_or_list = tensor_or_list[0]
    return _shape_to_list(tensor_or_list.shape)


def get_architecture_spec(model: Optional[keras.Model] = None) -> ModelArchitectureResponse:
    """Return full serializable architecture inspection metadata."""
    own_model = model is None
    target_model = model or build_cnn_model()
    try:
        verify_model_architecture(target_model)
        layers_spec: List[LayerSpec] = []

        for idx, layer in enumerate(target_model.layers):
            in_shape = _tensor_shape_list(layer.input) if hasattr(layer, "input") else []
            out_shape = _tensor_shape_list(layer.output) if hasattr(layer, "output") else []
            total_p = int(layer.count_params())
            trainable_p = int(sum(int(tf.keras.backend.count_params(w)) for w in layer.trainable_weights))
            docs = _LAYER_DOCS.get(layer.name, {"description": "", "math_formula": ""})

            activation_name: Optional[str] = None
            if hasattr(layer, "activation") and layer.activation is not None:
                activation_name = getattr(layer.activation, "__name__", str(layer.activation))

            spec = LayerSpec(
                index=idx,
                name=layer.name,
                layer_type=layer.__class__.__name__,
                input_shape=in_shape,
                output_shape=out_shape,
                params=total_p,
                trainable_params=trainable_p,
                activation=activation_name,
                filters=int(layer.filters) if isinstance(layer, keras.layers.Conv2D) else None,
                kernel_size=[int(v) for v in layer.kernel_size] if isinstance(layer, keras.layers.Conv2D) else None,
                strides=[int(v) for v in layer.strides] if isinstance(layer, (keras.layers.Conv2D, keras.layers.MaxPooling2D)) else None,
                padding=str(layer.padding) if isinstance(layer, (keras.layers.Conv2D, keras.layers.MaxPooling2D)) else None,
                pool_size=[int(v) for v in layer.pool_size] if isinstance(layer, keras.layers.MaxPooling2D) else None,
                units=int(layer.units) if isinstance(layer, keras.layers.Dense) else None,
                dropout_rate=float(layer.rate) if isinstance(layer, keras.layers.Dropout) else None,
                description=docs["description"],
                math_formula=docs["math_formula"],
            )
            layers_spec.append(spec)

        trainable_total = sum(l.trainable_params for l in layers_spec)
        total_params = sum(l.params for l in layers_spec)

        return ModelArchitectureResponse(
            model_name=target_model.name,
            framework=f"TensorFlow {tf.__version__} / Keras {keras.__version__}",
            input_shape=[settings.IMAGE_HEIGHT, settings.IMAGE_WIDTH, settings.IMAGE_CHANNELS],
            output_shape=[1],
            conv2d_layer_count=sum(1 for l in layers_spec if l.layer_type == "Conv2D"),
            total_params=total_params,
            trainable_params=trainable_total,
            non_trainable_params=total_params - trainable_total,
            loss_function="BinaryCrossentropy",
            optimizer="Adam",
            classification_threshold=settings.CLASSIFICATION_THRESHOLD,
            class_mapping={"Cat": 0, "Dog": 1},
            output_interpretation="P(Dog | image) >= 0.5 -> Dog; P(Dog | image) < 0.5 -> Cat",
            verified=True,
            layers=layers_spec,
            extra_notes={
                "conv_blocks": 3,
                "pretrained": False,
                "grad_cam_target_layer": "conv2d_3",
            },
        )
    finally:
        if own_model:
            keras.backend.clear_session()


def simulate_convolution(request: ConvolutionSimulationRequest) -> ConvolutionSimulationResponse:
    """Perform exact 2D 3x3 convolution (CNN cross-correlation), ReLU, and 2x2 max pooling."""
    mat = np.asarray(request.input_matrix, dtype=np.float64)
    ker = np.asarray(request.kernel, dtype=np.float64)

    if mat.ndim != 2 or mat.shape[0] < 3 or mat.shape[1] < 3 or mat.shape[0] > 16 or mat.shape[1] > 16:
        raise ValueError("Input matrix must be 2D with dimensions between 3x3 and 16x16.")
    if ker.shape != (3, 3):
        raise ValueError("Kernel must be an exact 3x3 matrix.")
    if request.padding not in ("valid", "same"):
        raise ValueError("Padding must be 'valid' or 'same'.")

    padded = np.pad(mat, ((1, 1), (1, 1)), mode="constant", constant_values=0.0) if request.padding == "same" else mat
    out_h = padded.shape[0] - 2
    out_w = padded.shape[1] - 2

    raw_map = np.zeros((out_h, out_w), dtype=np.float64)
    relu_map = np.zeros((out_h, out_w), dtype=np.float64)
    steps: List[ConvolutionStep] = []

    for r in range(out_h):
        for c in range(out_w):
            patch = padded[r : r + 3, c : c + 3]
            products = patch * ker
            raw_val = float(np.sum(products))
            relu_val = max(0.0, raw_val) if request.apply_relu else raw_val
            raw_map[r, c] = round(raw_val, 6)
            relu_map[r, c] = round(relu_val, 6)
            steps.append(
                ConvolutionStep(
                    out_row=r,
                    out_col=c,
                    patch=[[round(float(v), 4) for v in row] for row in patch],
                    products=[[round(float(v), 4) for v in row] for row in products],
                    raw_sum=round(raw_val, 6),
                    relu_value=round(relu_val, 6),
                )
            )

    source_for_pool = relu_map if request.apply_relu else raw_map
    if request.apply_max_pool and source_for_pool.shape[0] >= 2 and source_for_pool.shape[1] >= 2:
        ph = source_for_pool.shape[0] // 2
        pw = source_for_pool.shape[1] // 2
        pooled = np.zeros((ph, pw), dtype=np.float64)
        for r in range(ph):
            for c in range(pw):
                pooled[r, c] = float(np.max(source_for_pool[2 * r : 2 * r + 2, 2 * c : 2 * c + 2]))
        pooled_list = [[round(float(v), 6) for v in row] for row in pooled]
    else:
        pooled_list = [[round(float(v), 6) for v in row] for row in source_for_pool]

    return ConvolutionSimulationResponse(
        padding=request.padding,
        raw_feature_map=[[round(float(v), 6) for v in row] for row in raw_map],
        relu_feature_map=[[round(float(v), 6) for v in row] for row in relu_map],
        pooled_feature_map=pooled_list,
        steps=steps,
    )
