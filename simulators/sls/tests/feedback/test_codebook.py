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

"""Offline tests for the Type-I codebook.

Structure / anomaly replication — shapes, ``arraySize``, the ``i13``-overwrite
(only ``i13=3`` survives in rank 2), and the column-major flatten/unravel
round-trip the feedback code relies on.
"""

from __future__ import annotations

import torch

from aerial_sls.feedback.codebook import (
    build_codebooks,
    flatten_for_search,
    type1_codebook,
    unravel_beam_index,
)

COMPLEX = torch.complex64


# --------------------------------------------------------------------------- #
# structure + anomaly replication (offline)
# --------------------------------------------------------------------------- #
def test_codebook_shapes_and_arraysize() -> None:
    cb = build_codebooks()
    assert tuple(cb.rank1.shape) == (64, 32, 16, 4)
    assert tuple(cb.rank2.shape) == (64, 2, 32, 16, 2)
    assert cb.array_size_rank1 == (32, 16, 4)
    assert cb.array_size_rank2 == (32, 16, 2)


def test_rank1_precoders_unit_norm() -> None:
    """Each single-layer precoder is unit-norm (DFT beam + co-phasing)."""
    cb = build_codebooks()
    norms = cb.rank1.reshape(64, -1).abs().pow(2).sum(0).sqrt()
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-12)


def test_rank2_columns_orthogonal() -> None:
    """Two-layer precoders have orthogonal columns; W^H W = 0.5*I_2.

    (Each layer is ``(1/sqrt(2))*[u; ±c·u]`` with ``||u||^2 = 0.5``, so each
    column has norm^2 = 0.5.)
    """
    w = type1_codebook(8, 4, 4, 4, 2, 3, 2, 3, 1)
    gram = w.conj().transpose(0, 1) @ w
    assert torch.allclose(gram, 0.5 * torch.eye(2, dtype=COMPLEX), atol=1e-12)


def test_rank2_only_i13_eq_3_survives() -> None:
    """Anomaly (a): the rank-2 store ignores i13, so only i13=3 remains."""
    cb = build_codebooks()
    for i11, i12, i2 in [(0, 0, 0), (1, 1, 0), (10, 7, 1), (31, 15, 1)]:
        stored = cb.rank2[:, :, i11, i12, i2]
        assert torch.allclose(stored, type1_codebook(8, 4, 4, 4, 2, i11, i12, 3, i2))
    # and i13=3 genuinely differs from i13=0 (so it is not a no-op overwrite)
    assert not torch.allclose(
        type1_codebook(8, 4, 4, 4, 2, 1, 1, 0, 0),
        type1_codebook(8, 4, 4, 4, 2, 1, 1, 3, 0),
    )


def test_flatten_unravel_roundtrip_rank1() -> None:
    """Anomaly (b): column-major collapse → linear index maps to (i11,i12,i2)."""
    cb = build_codebooks()
    flat = flatten_for_search(cb.rank1, 1)
    assert tuple(flat.shape) == (64, 32 * 16 * 4)
    for idx in (0, 1, 32, 33, 700, 2047):
        i11, i12, i2 = unravel_beam_index(idx, cb.array_size_rank1)
        ref = type1_codebook(8, 4, 4, 4, 1, i11, i12, 0, i2)[:, 0]
        assert torch.allclose(flat[:, idx], ref), idx


def test_flatten_unravel_roundtrip_rank2() -> None:
    cb = build_codebooks()
    flat = flatten_for_search(cb.rank2, 2)
    assert tuple(flat.shape) == (64, 2, 32 * 16 * 2)
    for idx in (0, 1, 32, 500, 1023):
        i11, i12, i2 = unravel_beam_index(idx, cb.array_size_rank2)
        ref = type1_codebook(8, 4, 4, 4, 2, i11, i12, 3, i2)  # i13=3 survives
        assert torch.allclose(flat[:, :, idx], ref), idx
