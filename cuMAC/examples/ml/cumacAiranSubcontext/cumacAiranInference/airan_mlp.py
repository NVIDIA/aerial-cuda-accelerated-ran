# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Write, read and evaluate cumacAiranInference multilayer perceptron (MLP) files.

An MLP file is the model both cumacAiranInference engines run: the direct CUDA
engine, and TensorRT, which builds a network from it. ``airanMlp.h`` documents
the layout. Every layer computes ``y = act(W x + b)``, or with a LayerNorm
``y = act(LayerNorm(W x + b))`` as ``torch.nn.LayerNorm`` with ``eps = 1e-5``.

Only NumPy is needed. Typical use::

    import airan_mlp
    layers = [airan_mlp.MlpLayer(w0, b0, "silu"), airan_mlp.MlpLayer(w1, b1)]
    airan_mlp.write_mlp("model.mlp", layers)
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike

MAGIC = b"AIRANMLP"
VERSION = 1
MAX_LAYERS = 16
MAX_WIDTH = 4096
LAYER_NORM = 1
LAYER_NORM_EPS = 1e-5
ACTIVATIONS = {"none": 0, "relu": 1, "silu": 2}


@dataclass
class MlpLayer:
    """One layer: ``weight`` [out, in], ``bias`` [out], an activation, and an optional LayerNorm."""

    weight: np.ndarray
    bias: np.ndarray
    activation: str = "none"           # "none", "relu" or "silu"
    gamma: Optional[np.ndarray] = None  # [out] LayerNorm scale; None for no LayerNorm
    beta: Optional[np.ndarray] = None   # [out] LayerNorm shift

    @property
    def in_width(self) -> int:
        return int(np.shape(self.weight)[1])

    @property
    def out_width(self) -> int:
        return int(np.shape(self.weight)[0])


def _f32(values: ArrayLike, shape: tuple[int, ...], what: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.shape != shape:
        raise ValueError(f"{what} has the shape {array.shape}, not {shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{what} has a non-finite value")
    return array


def validate(layers: Sequence[MlpLayer]) -> None:
    """Raises ValueError unless the layers form a valid MLP file."""
    if not 1 <= len(layers) <= MAX_LAYERS:
        raise ValueError(f"an MLP has 1..{MAX_LAYERS} layers, not {len(layers)}")
    for index, layer in enumerate(layers):
        if np.ndim(layer.weight) != 2:
            raise ValueError(f"layer {index}: the weight is not a matrix")
        rows, cols = layer.out_width, layer.in_width
        if not (0 < rows <= MAX_WIDTH and 0 < cols <= MAX_WIDTH):
            raise ValueError(f"layer {index}: widths {cols} -> {rows} are outside 1..{MAX_WIDTH}")
        if index > 0 and layers[index - 1].out_width != cols:
            raise ValueError(f"layer {index}: input width {cols} != output width {layers[index - 1].out_width} "
                             "of the previous layer")
        if layer.activation not in ACTIVATIONS:
            raise ValueError(f"layer {index}: unknown activation '{layer.activation}' "
                             f"(supported: {', '.join(ACTIVATIONS)})")
        if (layer.gamma is None) != (layer.beta is None):
            raise ValueError(f"layer {index}: a LayerNorm needs both gamma and beta")
        _f32(layer.weight, (rows, cols), f"layer {index} weight")
        _f32(layer.bias, (rows,), f"layer {index} bias")
        if layer.gamma is not None:
            _f32(layer.gamma, (rows,), f"layer {index} gamma")
            _f32(layer.beta, (rows,), f"layer {index} beta")


def to_bytes(layers: Sequence[MlpLayer]) -> bytes:
    """The file bytes of an MLP (little-endian)."""
    validate(layers)
    parts = [MAGIC, struct.pack("<II", VERSION, len(layers))]
    for layer in layers:
        flags = LAYER_NORM if layer.gamma is not None else 0
        parts.append(struct.pack("<IIII", layer.in_width, layer.out_width, ACTIVATIONS[layer.activation], flags))
    for layer in layers:
        values = [layer.weight, layer.bias]
        if layer.gamma is not None:
            values += [layer.gamma, layer.beta]
        parts += [np.ascontiguousarray(v, dtype="<f4").tobytes() for v in values]
    return b"".join(parts)


def write_mlp(path: str, layers: Sequence[MlpLayer]) -> None:
    """Writes an MLP file."""
    data = to_bytes(layers)
    with open(path, "wb") as f:
        f.write(data)


def from_bytes(data: bytes) -> list[MlpLayer]:
    """Parses MLP file bytes; raises ValueError for a broken file."""
    header = len(MAGIC) + 8
    if len(data) < header or data[:len(MAGIC)] != MAGIC:
        raise ValueError("not an MLP file")
    version, count = struct.unpack_from("<II", data, len(MAGIC))
    if version != VERSION or not 1 <= count <= MAX_LAYERS or len(data) < header + 16 * count:
        raise ValueError(f"unsupported MLP file (version {version}, {count} layers)")
    names = {code: name for name, code in ACTIVATIONS.items()}
    shapes = []
    previous_out = None
    for index in range(count):
        in_width, out_width, activation, flags = struct.unpack_from("<IIII", data, header + 16 * index)
        # Every descriptor is checked before any parameter array is read.
        if activation not in names or flags & ~LAYER_NORM:
            raise ValueError(f"layer {index}: unknown activation {activation} or flags {flags}")
        if not (0 < in_width <= MAX_WIDTH and 0 < out_width <= MAX_WIDTH):
            raise ValueError(f"layer {index}: widths {in_width} -> {out_width} are outside 1..{MAX_WIDTH}")
        if previous_out is not None and in_width != previous_out:
            raise ValueError(f"layer {index}: input width {in_width} != output width {previous_out} "
                             "of the previous layer")
        previous_out = out_width
        shapes.append((in_width, out_width, names[activation], bool(flags & LAYER_NORM)))
    cursor = header + 16 * count
    expected = cursor + 4 * sum(o * i + o + (2 * o if norm else 0) for i, o, _, norm in shapes)
    if len(data) != expected:
        raise ValueError(f"MLP file: {len(data)} B, the layers need {expected} B")

    def take(count_values: int) -> np.ndarray:
        nonlocal cursor
        values = np.frombuffer(data, dtype="<f4", count=count_values, offset=cursor).astype(np.float32)
        cursor += 4 * count_values
        return values

    layers = []
    for in_width, out_width, activation, norm in shapes:
        weight = take(out_width * in_width).reshape(out_width, in_width)
        bias = take(out_width)
        gamma = take(out_width) if norm else None
        beta = take(out_width) if norm else None
        layers.append(MlpLayer(weight, bias, activation, gamma, beta))
    validate(layers)
    return layers


def read_mlp(path: str) -> list[MlpLayer]:
    """Reads an MLP file."""
    with open(path, "rb") as f:
        return from_bytes(f.read())


def _stored(values: ArrayLike) -> np.ndarray:
    """The float32 values an MLP file stores, widened to float64."""
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def forward(layers: Sequence[MlpLayer], x: ArrayLike) -> np.ndarray:
    """Reference forward pass in float64 on the parameters as an MLP file stores them (float32).

    Args:
        layers: Layers that pass ``validate()``; they are not checked here.
        x: Input of shape [rows, in_width of the first layer].

    Returns:
        Output of shape [rows, out_width of the last layer], in float64. A model gives the same output before it is
        written and after it is read back.
    """
    y = np.asarray(x, dtype=np.float64)
    for layer in layers:
        z = y @ _stored(layer.weight).T + _stored(layer.bias)
        if layer.gamma is not None:
            mean = z.mean(axis=-1, keepdims=True)
            var = ((z - mean) ** 2).mean(axis=-1, keepdims=True)
            z = (z - mean) / np.sqrt(var + LAYER_NORM_EPS) * _stored(layer.gamma) + _stored(layer.beta)
        if layer.activation == "relu":
            z = np.maximum(z, 0.0)
        elif layer.activation == "silu":
            z = z / (1.0 + np.exp(-z))
        y = z
    return y
