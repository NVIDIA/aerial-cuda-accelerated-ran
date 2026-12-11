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

"""Typed root-dataset documents for single-pass HDF5 composition."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterator


class MemoryH5Dataset:
    """Small ndarray-backed subset of the h5py Dataset interface."""

    def __init__(self, document: "MemoryH5Document", name: str, data: Any) -> None:
        self._document = document
        self.name = name
        self._data = data

    @property
    def dtype(self):
        return self._data.dtype

    @property
    def shape(self):
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    def __getitem__(self, key: object):
        return self._data[key]

    def __setitem__(self, key: object, value: Any) -> None:
        self._data[key] = value


class MemoryH5Document:
    """Typed root-dataset projection used before the sole HDF5 emission."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._datasets: dict[str, MemoryH5Dataset] = {}
        self.attrs: dict[str, Any] = {}

    @property
    def filename(self) -> str:
        return str(self._path)

    def __iter__(self):
        return iter(self._datasets)

    def keys(self):
        return self._datasets.keys()

    def __contains__(self, name: object) -> bool:
        return name in self._datasets

    def __getitem__(self, name: str) -> MemoryH5Dataset:
        return self._datasets[name]

    def __delitem__(self, name: str) -> None:
        del self._datasets[name]

    def create_dataset(
        self, name: str, data: Any = None, dtype: Any = None, **kwargs: Any
    ) -> MemoryH5Dataset:
        del kwargs
        import numpy as np

        value = np.asarray(data, dtype=dtype).copy()
        dataset = MemoryH5Dataset(self, name, value)
        self._datasets[name] = dataset
        return dataset

    def move(self, source: str, destination: str) -> None:
        dataset = self._datasets.pop(source)
        dataset.name = destination
        self._datasets[destination] = dataset

    def copy(
        self,
        source: str | MemoryH5Dataset,
        destination: Any,
        name: str | None = None,
    ) -> None:
        dataset = self[source] if isinstance(source, str) else source
        if not isinstance(destination, (str, Path)):
            target = destination
            target_name = name or dataset.name
        else:
            target = self
            target_name = str(destination)
        target.create_dataset(target_name, data=dataset[()])

    def clone(self, path: str | Path | None = None) -> "MemoryH5Document":
        result = MemoryH5Document(self._path if path is None else path)
        result.attrs.update(deepcopy(self.attrs))
        for name, dataset in self._datasets.items():
            result.create_dataset(name, data=dataset[()])
        return result

    def write_to(self, path: str | Path | None = None) -> Path:
        from aerial_lls.artifacts.serialization.hdf5_write_nv import create_h5_file

        destination = self._path if path is None else Path(path)
        with create_h5_file(destination) as output:
            for name, value in self.attrs.items():
                output.attrs[name] = value
            for name, dataset in self._datasets.items():
                output.create_dataset(name, data=dataset[()])
        return destination

    def close(self) -> None:
        """Match the h5py handle lifecycle; arrays remain immutable inputs."""

    def __enter__(self) -> "MemoryH5Document":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


_DOCUMENT_COLLECTOR: ContextVar[list[MemoryH5Document] | None] = ContextVar(
    "lls_h5_document_collector", default=None
)


def captured_h5_document_collector() -> list[MemoryH5Document] | None:
    return _DOCUMENT_COLLECTOR.get()


@contextmanager
def capture_h5_documents() -> Iterator[list[MemoryH5Document]]:
    """Capture channel writers as typed datasets without serializing HDF5."""

    documents: list[MemoryH5Document] = []
    token = _DOCUMENT_COLLECTOR.set(documents)
    try:
        yield documents
    finally:
        _DOCUMENT_COLLECTOR.reset(token)


__all__ = [
    "MemoryH5Dataset",
    "MemoryH5Document",
    "capture_h5_documents",
    "captured_h5_document_collector",
]
