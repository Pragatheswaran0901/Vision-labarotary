"""Phase 4 tests: exact 3-Conv2D architecture, tensor dimensions, and 4,287,809 parameter verification."""

import keras
import numpy as np
import pytest

from app.services.model_service import (
    EXPECTED_LAYER_PARAMS,
    build_cnn_model,
    get_architecture_spec,
    verify_model_architecture,
)


def test_exact_cnn_architecture_and_parameters() -> None:
    model = build_cnn_model(learning_rate=1e-3, seed=42)
    try:
        verify_model_architecture(model)

        conv_layers = [l for l in model.layers if isinstance(l, keras.layers.Conv2D)]
        assert len(conv_layers) == 3

        assert [l.filters for l in conv_layers] == [32, 64, 128]
        assert [tuple(l.kernel_size) for l in conv_layers] == [(3, 3), (3, 3), (3, 3)]
        assert [tuple(l.strides) for l in conv_layers] == [(1, 1), (1, 1), (1, 1)]
        assert [l.padding for l in conv_layers] == ["same", "same", "same"]

        # Verify exact parameter counts per layer
        for layer in model.layers:
            assert layer.count_params() == EXPECTED_LAYER_PARAMS[layer.name]

        # Verify exact tensor shapes across every layer
        expected_shapes = {
            "input_image": (None, 128, 128, 3),
            "conv2d_1": (None, 128, 128, 32),
            "max_pool_1": (None, 64, 64, 32),
            "conv2d_2": (None, 64, 64, 64),
            "max_pool_2": (None, 32, 32, 64),
            "conv2d_3": (None, 32, 32, 128),
            "max_pool_3": (None, 16, 16, 128),
            "flatten": (None, 32768),
            "dense_128": (None, 128),
            "dropout": (None, 128),
            "output_sigmoid": (None, 1),
        }
        for layer in model.layers:
            assert tuple(layer.output.shape) == expected_shapes[layer.name]

        assert model.count_params() == 4_287_809

        # Verify forward pass produces valid sigmoid probability in [0, 1]
        dummy = np.zeros((2, 128, 128, 3), dtype=np.float32)
        preds = model(dummy, training=False).numpy()
        assert preds.shape == (2, 1)
        assert np.all((preds >= 0.0) & (preds <= 1.0))

        # Verify architecture spec metadata
        spec = get_architecture_spec(model)
        assert spec.verified is True
        assert spec.conv2d_layer_count == 3
        assert spec.trainable_params == 4_287_809
        assert spec.non_trainable_params == 0
        assert len(spec.layers) == 11
    finally:
        keras.backend.clear_session()


def test_architecture_verifier_rejects_extra_conv_layer() -> None:
    bad_model = keras.Sequential(
        [
            keras.Input(shape=(128, 128, 3)),
            keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            keras.layers.Flatten(),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    try:
        with pytest.raises(ValueError, match="expected exactly 3 Conv2D layers"):
            verify_model_architecture(bad_model)
    finally:
        keras.backend.clear_session()
