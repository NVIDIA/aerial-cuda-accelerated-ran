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

"""Minimal ``hdf5_write_nv``-compatible helpers for LLS TV emission."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from aerial_lls.artifacts.h5_projection import (
    MemoryH5Document,
    captured_h5_document_collector,
)
from aerial_lls.runtime.artifact_value import (
    CapturedArtifact,
    captured_artifact_collector,
)
from aerial_lls.runtime.artifact_value import (
    CapturedH5Artifact as CapturedH5Artifact,
)
from aerial_lls.runtime.artifact_value import (
    artifact_capture_active as artifact_capture_active,
)
from aerial_lls.runtime.artifact_value import (
    capture_h5_artifacts as capture_h5_artifacts,
)
from aerial_lls.runtime.artifact_value import (
    emit_captured_h5 as emit_captured_h5,
)
from aerial_lls.runtime.artifact_value import (
    prepare_artifact_path as prepare_artifact_path,
)
from aerial_lls.runtime.artifact_value import (
    write_artifact_bytes as write_artifact_bytes,
)
from aerial_lls.runtime.artifact_value import (
    write_artifact_text as write_artifact_text,
)
from aerial_lls.runtime.host_snapshot import tensor_to_numpy_snapshot
from aerial_lls.runtime.profiling import profile_start, record_profile_event

if TYPE_CHECKING:
    import numpy as np


class _CapturedH5File:
    def __init__(
        self, h5py: Any, path: Path, collector: list[CapturedArtifact]
    ) -> None:
        self._path = path
        self._collector = collector
        self._closed = False
        self._file = h5py.File(
            f"aerial_lls-capture-{id(self)}.h5",
            "w",
            driver="core",
            backing_store=False,
        )

    @property
    def filename(self) -> str:
        return str(self._path)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._file, name)

    def __contains__(self, name: object) -> bool:
        return name in self._file

    def __getitem__(self, name: str) -> Any:
        return self._file[name]

    def __delitem__(self, name: str) -> None:
        del self._file[name]

    def __enter__(self) -> "_CapturedH5File":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._file.flush()
        payload = bytes(self._file.id.get_file_image())
        self._file.close()
        self._collector.append(CapturedArtifact(self._path, payload))
        self._closed = True


def create_h5_file(path: str | Path):
    h5py, _np = _import_h5_dependencies()
    output_path = Path(path)
    documents = captured_h5_document_collector()
    if documents is not None:
        document = MemoryH5Document(output_path)
        documents.append(document)
        return document
    collector = captured_artifact_collector()
    if collector is not None:
        return _CapturedH5File(h5py, output_path, collector)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    return h5py.File(output_path, "w")


def hdf5_write_nv(h5_file: Any, name: str, A: Any, *varargin: str) -> None:
    """Write arrays or structures, using variable-length fields where needed."""
    started = profile_start()
    np = _import_numpy()
    options = set(varargin)
    use_fp16 = "fp16" in options
    data = _prepare_data(
        np,
        A,
        use_fp16=use_fp16,
        matlab_hdf5_110="matlab_hdf5_110" in options,
    )
    if name in h5_file:
        del h5_file[name]
    h5_file.create_dataset(name, data=data, dtype=data.dtype)
    record_profile_event(
        "artifact_write",
        started,
        artifact_kind="hdf5_dataset",
        path=str(h5_file.filename),
        dataset=name,
        bytes=int(data.nbytes),
    )


def uint8_convert(data_bits: Any, b7msb: int = 1):
    np = _import_numpy()
    from .uint8_convert import _pack_bits

    bits = np.asarray(data_bits, dtype=np.uint8).reshape(-1, order="C")
    return _pack_bits(bits, b7msb).reshape(-1, 1)


def complex_to_compound(values: Any, *, real_dtype: str):
    """Preserve shape and cast real/imaginary parts directly to real_dtype.

    No intermediate complex64 rounding is applied. Callers matching a format
    that rounds through complex64 must pre-cast before this conversion.
    """

    np = _import_numpy()
    complex_values = np.asarray(values)
    dtype = np.dtype([("re", real_dtype), ("im", real_dtype)])
    out = np.empty(complex_values.shape, dtype=dtype)
    out["re"] = complex_values.real.astype(real_dtype)
    out["im"] = complex_values.imag.astype(real_dtype)
    return out


def complex32(values: Any) -> np.ndarray:
    """Store complex64-rounded components as a float32 compound array."""
    np = _import_numpy()
    return complex_to_compound(np.asarray(values, dtype=np.complex64), real_dtype="<f4")


def complex16(values: Any) -> np.ndarray:
    """Store components rounded through complex64 as a float16 compound array."""
    np = _import_numpy()
    return complex_to_compound(np.asarray(values, dtype=np.complex64), real_dtype="<f2")


def compound_record(fields: list[tuple[str, Any, Any]]) -> np.ndarray:
    """Build one record using declared field types and subarray shapes."""
    np = _import_numpy()
    output = np.zeros((1,), dtype=np.dtype([(name, spec) for name, spec, _ in fields]))
    for name, _spec, value in fields:
        output[name][0] = value
    return output


def compound_scalar(fields: list[tuple[str, str, Any]]):
    """Build one record, inferring vector fields from list/tuple values.

    Scalar values produce scalar fields; even a one-element list retains a
    length-one subarray field in the HDF5 dtype.
    """

    np = _import_numpy()
    dtype = []
    values = []
    for name, field_dtype, value in fields:
        if isinstance(value, (list, tuple)):
            dtype.append((name, field_dtype, (len(value),)))
            values.append(tuple(value))
        else:
            dtype.append((name, field_dtype))
            values.append(value)
    return np.array([tuple(values)], dtype=np.dtype(dtype))


def ue_group_pars_array(np: Any, ueGrp_pars: Any, ue_grp_idx_lists: Any):
    """Preserve fixed UE-index fields or encode unequal group sizes as HDF5 vlen."""
    lengths = {len(idx_list) for idx_list in ue_grp_idx_lists}
    if len(lengths) == 1:
        return np.asarray(ueGrp_pars, dtype=ueGrp_pars[0].dtype)

    try:
        import h5py  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install h5py to emit variable-length ueGrp_pars") from exc

    base_dtype = ueGrp_pars[0].dtype
    dtype = []
    for name in base_dtype.names:
        if name == "UePrmIdxs":
            dtype.append((name, h5py.vlen_dtype(np.dtype("<u2"))))
        else:
            field_dtype = base_dtype.fields[name][0]
            dtype.append((name, field_dtype))
    out = np.empty(len(ueGrp_pars), dtype=np.dtype(dtype))
    for idx, record in enumerate(ueGrp_pars):
        for name in base_dtype.names:
            if name == "UePrmIdxs":
                out[name][idx] = np.asarray(ue_grp_idx_lists[idx], dtype="<u2")
            else:
                out[name][idx] = record[name]
    return out


def _prepare_data(np: Any, A: Any, *, use_fp16: bool, matlab_hdf5_110: bool = False):
    from collections.abc import Mapping

    if isinstance(A, Mapping) or (
        isinstance(A, (list, tuple)) and A and isinstance(A[0], Mapping)
    ):
        return _structured_data(A)
    if isinstance(A, torch.Tensor):
        A = tensor_to_numpy_snapshot(A)
    arr = np.asarray(A)
    if np.iscomplexobj(arr) and arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[:, :, 0]
    if matlab_hdf5_110:
        if not use_fp16 or not np.iscomplexobj(arr) or arr.dtype != np.complex128:
            raise ValueError(
                "matlab_hdf5_110 requires complex128 input with fp16 output"
            )
        if arr.ndim > 1:
            arr = np.transpose(arr, tuple(reversed(range(arr.ndim))))
        from .matlab_hdf5_compat import complex_double_to_matlab_fp16

        return complex_double_to_matlab_fp16(arr)
    if np.iscomplexobj(arr):
        real_dtype = (
            "<f2" if use_fp16 else ("<f4" if arr.dtype == np.complex64 else "<f8")
        )
        arr = complex_to_compound(arr, real_dtype=real_dtype)
    elif use_fp16:
        arr = arr.astype("<f2")
    if arr.ndim > 1:
        arr = np.transpose(arr, tuple(reversed(range(arr.ndim))))
    return arr


def get_hdf5_type(value: Any):
    """Return the NumPy/HDF5 atomic representation used for a MATLAB value."""
    np = _import_numpy()
    arr = np.asarray(value)
    if arr.dtype.kind in "uibf":
        return arr.dtype
    if arr.dtype.kind == "c":
        return complex_to_compound(
            arr, real_dtype="<f4" if arr.dtype == np.complex64 else "<f8"
        ).dtype
    if arr.dtype.kind == "b":
        return np.dtype("u1")
    raise TypeError(f"Unexpected element class ({arr.dtype})")


def get_squeeze_dims(value: Any):
    np = _import_numpy()
    shape = np.asarray(value).shape
    if np.asarray(value).size == 1:
        return (1,)
    squeezed = tuple(dim for dim in shape if dim != 1)
    return squeezed or (1,)


def create_fp16_type():
    return _import_numpy().dtype("<f2")


def _coerce_structured_field_arrays(np: Any, field_values: list[Any]):
    """Admit primitive values and return arrays, original shapes and field dtype."""

    from collections.abc import Mapping

    if any(isinstance(value, Mapping) for value in field_values):
        raise TypeError("Exported structures cannot have nested structure fields")
    arrays = [np.asarray(value) for value in field_values]
    shapes = [array.shape for array in arrays]
    dtype = np.result_type(*[array.dtype for array in arrays])
    if dtype.kind == "b":
        dtype = np.dtype("u1")
    if dtype.kind == "O":
        raise TypeError("Exported structures must contain supported primitive types")
    if dtype.kind == "c":
        real = "<f4" if dtype == np.complex64 else "<f8"
        arrays = [complex_to_compound(array, real_dtype=real) for array in arrays]
        dtype = arrays[0].dtype
    return arrays, shapes, dtype


def _prepare_structured_field(np: Any, name: str, field_values: list[Any]):
    """Return one field's dtype descriptor and values in HDF5 storage order."""

    arrays, shapes, dtype = _coerce_structured_field_arrays(np, field_values)
    uniform = all(shape == shapes[0] for shape in shapes)
    scalar = uniform and all(array.size == 1 for array in arrays)
    if scalar:
        return (name, dtype), [array.reshape(-1)[0] for array in arrays]
    if uniform:
        # HDF5 array-member dimensions follow MATLAB order; reverse them
        # just as the outer dataset dimensions are reversed.
        member_shape = tuple(reversed(shapes[0])) if shapes[0] else (1,)
        return (name, dtype, member_shape), [
            np.transpose(array, tuple(reversed(range(array.ndim))))
            if array.ndim > 1
            else array
            for array in arrays
        ]
    import h5py

    return (name, h5py.vlen_dtype(dtype)), [
        array.reshape(-1, order="F") for array in arrays
    ]


def _structured_data(values: Any):
    from collections.abc import Mapping

    np = _import_numpy()
    items = [values] if isinstance(values, Mapping) else list(values)
    if not items:
        return np.empty((0,), dtype=[])
    names = list(items[0].keys())
    descriptors = []
    prepared = {}
    for name in names:
        field_values = [item[name] for item in items]
        descriptor, prepared[name] = _prepare_structured_field(np, name, field_values)
        descriptors.append(descriptor)
    result = np.empty((len(items),), dtype=np.dtype(descriptors))
    for index in range(len(items)):
        for name in names:
            result[name][index] = prepared[name][index]
    return result


def _import_h5_dependencies() -> tuple[Any, Any]:
    try:
        import h5py  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install h5py and numpy to emit LLS H5 TVs") from exc
    return h5py, np


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to emit LLS H5 TVs") from exc
    return np
