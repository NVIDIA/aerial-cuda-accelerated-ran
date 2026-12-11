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

"""Lazy terminal NumPy materialization for retained Torch channel state."""

from __future__ import annotations

from typing import Any

import torch


class LazyNumpyArray:
    """Retain a tensor and copy its current contents on first materialization.

    The tensor must remain stable until that first call. Later calls reuse the
    same writable ndarray, independent of subsequent tensor mutations."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor
        self._array = None

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._tensor.shape)

    @property
    def ndim(self) -> int:
        return self._tensor.ndim

    @property
    def size(self) -> int:
        return self._tensor.numel()

    @property
    def dtype(self):
        return torch.empty((), dtype=self._tensor.dtype).numpy().dtype

    @property
    def materialized(self) -> bool:
        return self._array is not None

    def materialize(self):
        if self._array is None:
            self._array = self._tensor.detach().cpu().numpy().copy()
        return self._array

    def __array__(self, dtype: Any = None, copy: bool | None = None):
        array = self.materialize()
        if dtype is not None:
            array = array.astype(dtype, copy=False)
        if copy:
            array = array.copy()
        return array

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, item):
        return self.materialize()[item]


def lazy_numpy(tensor: torch.Tensor, *, enabled: bool):
    """Return a deferred copy when enabled, otherwise copy the tensor immediately."""

    if enabled:
        return LazyNumpyArray(tensor)
    return tensor.detach().cpu().numpy().copy()


def tensor_to_numpy_snapshot(value, *, dtype=None):
    """Copy a tensor once per version/dtype; reuse the resulting writable ndarray.

    Tensor in-place writes invalidate the copy through Torch's version counter.
    Keep the source stable while readers use the cached array; writes through
    NumPy bypass that counter. Non-tensor inputs follow np.asarray semantics
    and may share storage instead of copying. Selecting another dtype replaces
    the cached entry rather than retaining multiple host copies."""

    if not isinstance(value, torch.Tensor):
        import numpy as np

        return np.asarray(value, dtype=dtype)
    cache = getattr(value, "_lls_host_snapshots", None)
    if cache is None:
        cache = {}
        value._lls_host_snapshots = cache
    dtype_key = None if dtype is None else str(dtype)
    key = (int(value._version), dtype_key)
    snapshot = cache.get(key)
    if snapshot is None:
        snapshot = value.detach().cpu().numpy().copy()
        if dtype is not None:
            snapshot = snapshot.astype(dtype, copy=False)
        cache.clear()
        cache[key] = snapshot
    return snapshot


__all__ = ["LazyNumpyArray", "lazy_numpy", "tensor_to_numpy_snapshot"]
