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

"""MATLAB HDF5 1.10 conversion compatibility at the artifact boundary."""

from __future__ import annotations

import ctypes
import ctypes.util
from functools import lru_cache
from threading import Lock
from typing import Any

_HID = ctypes.c_longlong
_H5T_COMPOUND = 6
_H5P_DEFAULT = _HID(0)
_CONVERSION_BUFFER_BYTES = 1024 * 1024
_CONVERSION_LOCK = Lock()


def complex_double_to_matlab_fp16(values: Any):
    """Match MATLAB R2024a's HDF5 compound-complex FP16 conversion.

    MATLAB hands complex doubles to HDF5 1.10 and lets the library convert the
    two-member compound type to a four-byte compound of custom half types.  For
    arrays larger than HDF5's 1 MiB temporary conversion buffer, the compound
    conversion is observably different from independently casting the real and
    imaginary components.  Preserve that behavior only where MATLAB uses it as
    part of the test-vector file format.
    """
    import numpy as np

    source_dtype = np.dtype([("re", "<f8"), ("im", "<f8")])
    output_dtype = np.dtype([("re", "<f2"), ("im", "<f2")])
    complex_values = np.asarray(values, dtype=np.complex128)
    source = np.empty(complex_values.shape, dtype=source_dtype)
    source["re"] = complex_values.real
    source["im"] = complex_values.imag
    source = np.ascontiguousarray(source).reshape(-1)
    output = np.empty(source.size, dtype=output_dtype)

    lib = _hdf5_110_library()
    chunk_capacity = _CONVERSION_BUFFER_BYTES // source_dtype.itemsize
    with _CONVERSION_LOCK:
        half, memory_type, storage_type = _create_conversion_types(lib)
        try:
            work = np.empty(chunk_capacity, dtype=source_dtype)
            background = np.zeros(chunk_capacity, dtype=source_dtype)
            for offset in range(0, source.size, chunk_capacity):
                count = min(chunk_capacity, source.size - offset)
                work[:count] = source[offset : offset + count]
                status = lib.H5Tconvert(
                    memory_type,
                    storage_type,
                    count,
                    work.ctypes.data,
                    background.ctypes.data,
                    _H5P_DEFAULT,
                )
                if status < 0:
                    raise RuntimeError("HDF5 1.10 compound FP16 conversion failed")
                converted = np.frombuffer(work.data, dtype=output_dtype, count=count)
                output[offset : offset + count] = converted
        finally:
            for type_id in (storage_type, memory_type, half):
                lib.H5Tclose(type_id)
    return output.reshape(complex_values.shape)


@lru_cache(maxsize=1)
def _hdf5_110_library():
    candidates = [
        ctypes.util.find_library("hdf5_serial"),
        ctypes.util.find_library("hdf5"),
        "/lib/x86_64-linux-gnu/libhdf5_serial.so.103",
        "/usr/lib/x86_64-linux-gnu/libhdf5_serial.so.103",
    ]
    failures: list[str] = []
    for candidate in dict.fromkeys(item for item in candidates if item):
        try:
            lib = ctypes.CDLL(candidate, mode=ctypes.RTLD_LOCAL)
            _configure_library(lib)
            major = ctypes.c_uint()
            minor = ctypes.c_uint()
            release = ctypes.c_uint()
            if (
                lib.H5get_libversion(
                    ctypes.byref(major), ctypes.byref(minor), ctypes.byref(release)
                )
                < 0
            ):
                raise RuntimeError("could not query library version")
            if (major.value, minor.value) != (1, 10):
                raise RuntimeError(
                    f"found HDF5 {major.value}.{minor.value}.{release.value}, need 1.10.x"
                )
            return lib
        except (OSError, RuntimeError) as exc:
            failures.append(f"{candidate}: {exc}")
    detail = "; ".join(failures) if failures else "no HDF5 library was found"
    raise RuntimeError(
        f"MATLAB-compatible FP16 TV emission requires HDF5 1.10.x ({detail})"
    )


def _configure_library(lib: Any) -> None:
    lib.H5open.restype = ctypes.c_int
    if lib.H5open() < 0:
        raise RuntimeError("H5open failed")
    lib.H5get_libversion.argtypes = [ctypes.POINTER(ctypes.c_uint)] * 3
    lib.H5get_libversion.restype = ctypes.c_int
    lib.H5Tcopy.argtypes = [_HID]
    lib.H5Tcopy.restype = _HID
    lib.H5Tcreate.argtypes = [ctypes.c_int, ctypes.c_size_t]
    lib.H5Tcreate.restype = _HID
    lib.H5Tinsert.argtypes = [_HID, ctypes.c_char_p, ctypes.c_size_t, _HID]
    lib.H5Tinsert.restype = ctypes.c_int
    lib.H5Tset_fields.argtypes = [_HID] + [ctypes.c_size_t] * 5
    lib.H5Tset_fields.restype = ctypes.c_int
    lib.H5Tset_precision.argtypes = [_HID, ctypes.c_size_t]
    lib.H5Tset_precision.restype = ctypes.c_int
    lib.H5Tset_ebias.argtypes = [_HID, ctypes.c_size_t]
    lib.H5Tset_ebias.restype = ctypes.c_int
    lib.H5Tset_size.argtypes = [_HID, ctypes.c_size_t]
    lib.H5Tset_size.restype = ctypes.c_int
    lib.H5Tconvert.argtypes = [
        _HID,
        _HID,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        _HID,
    ]
    lib.H5Tconvert.restype = ctypes.c_int
    lib.H5Tclose.argtypes = [_HID]
    lib.H5Tclose.restype = ctypes.c_int


def _create_conversion_types(lib: Any) -> tuple[int, int, int]:
    native_float = _HID.in_dll(lib, "H5T_NATIVE_FLOAT_g").value
    native_double = _HID.in_dll(lib, "H5T_NATIVE_DOUBLE_g").value
    half = lib.H5Tcopy(native_float)
    if half < 0:
        raise RuntimeError("could not copy the HDF5 native-float type")
    memory_type = storage_type = -1
    try:
        statuses = (
            lib.H5Tset_fields(half, 15, 10, 5, 0, 10),
            lib.H5Tset_precision(half, 16),
            lib.H5Tset_ebias(half, 15),
            lib.H5Tset_size(half, 2),
        )
        if any(status < 0 for status in statuses):
            raise RuntimeError("could not construct the HDF5 custom-half type")
        memory_type = lib.H5Tcreate(_H5T_COMPOUND, 16)
        storage_type = lib.H5Tcreate(_H5T_COMPOUND, 4)
        if memory_type < 0 or storage_type < 0:
            raise RuntimeError("could not create the HDF5 compound-complex types")
        statuses = (
            lib.H5Tinsert(memory_type, b"re", 0, native_double),
            lib.H5Tinsert(memory_type, b"im", 8, native_double),
            lib.H5Tinsert(storage_type, b"re", 0, half),
            lib.H5Tinsert(storage_type, b"im", 2, half),
        )
        if any(status < 0 for status in statuses):
            raise RuntimeError("could not construct the HDF5 compound-complex types")
        return half, memory_type, storage_type
    except Exception:
        if storage_type >= 0:
            lib.H5Tclose(storage_type)
        if memory_type >= 0:
            lib.H5Tclose(memory_type)
        lib.H5Tclose(half)
        raise
