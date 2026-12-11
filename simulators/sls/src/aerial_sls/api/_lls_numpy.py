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

"""Stream native complex arrays and metadata into standard NumPy archives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch
from numpy.typing import ArrayLike


class _NpzMatrices:
    def __init__(
        self,
        directory: Path,
        slots: Sequence[int],
        cells: Sequence[int],
        ues: Sequence[int],
        metadata: Mapping[str, ArrayLike],
    ) -> None:
        self._stack = ExitStack()
        self._files = {}
        directory.mkdir(parents=True)
        metadata = dict(metadata, slot_indices=slots, cell_indices=cells, ue_indices=ues)
        try:
            for name in ("channel", "bfw"):
                self._files[name] = self._stack.enter_context(
                    ZipFile(
                        directory / f"{name}.npz",
                        "w",
                        compression=ZIP_STORED,
                    )
                )
                for key, value in metadata.items():
                    self._array(name, f"metadata/{key}", value)
        except BaseException:
            self._stack.close()
            raise

    def _array(self, name: str, key: str, values: ArrayLike) -> None:
        dtype = np.int64 if key.endswith("_indices") else None
        # ZIP64 and member streaming keep whole-network dumps independent of archive size.
        with self._files[name].open(f"{key}.npy", "w", force_zip64=True) as stream:
            np.lib.format.write_array(stream, np.asarray(values, dtype=dtype), allow_pickle=False)

    def _write(
        self, name: str, slot: int, index: int, matrix: torch.Tensor, **metadata: ArrayLike
    ) -> None:
        kind = "cell" if name == "bfw" else "ue"
        key = f"slot_{slot}/{kind}_{index}"
        self._array(name, key, matrix.detach().cpu().contiguous().numpy())
        for attribute, value in metadata.items():
            self._array(name, f"metadata/{key}/{attribute}", value)

    def _close(self) -> None:
        self._stack.close()
