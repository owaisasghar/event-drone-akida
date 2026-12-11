"""Akida-compatible Keras version of the event-based drone detector.

Only layers BrainChip's MetaTF can quantize and convert to Akida are used:
Rescaling -> Conv2D / DepthwiseConv2D (strided) -> BatchNormalization -> ReLU(6).
No upsampling or skip connections, so the whole network maps onto the chip.
The layer list is shared with the PyTorch twin (torch_model.LAYERS) used for training.

Output: stride-8 grid, 5 channels per cell (see centernet_targets.py).
"""
from __future__ import annotations

import tf_keras as keras
from tf_keras import layers

from .torch_model_spec import LAYERS, N_OUT


def build_detector(input_hw=(352, 640)) -> keras.Model:
    inp = keras.Input((*input_hw, 3), name="events")
    x = layers.Rescaling(1.0 / 255, name="rescale")(inp)
    for name, cout, stride, sep in LAYERS:
        if sep:  # SeparableConv2D is not an Akida 2 block; DW + ReLU then 1x1 + ReLU is
            x = layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False, name=name + "_dw")(x)
            x = layers.BatchNormalization(epsilon=1e-3, name=name + "_dw_bn")(x)
            x = layers.ReLU(6.0, name=name + "_dw_relu")(x)
            x = layers.Conv2D(cout, 1, use_bias=False, name=name)(x)
        else:
            x = layers.Conv2D(cout, 3, strides=stride, padding="same", use_bias=False, name=name)(x)
        x = layers.BatchNormalization(epsilon=1e-3, name=name + "_bn")(x)
        x = layers.ReLU(6.0, name=name + "_relu")(x)
    out = layers.Conv2D(N_OUT, 1, padding="same", name="out")(x)
    return keras.Model(inp, out, name="event_drone_centernet")
