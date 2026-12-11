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

"""Read and write the weight pack that the cuPHY ML runtimes embed.

The ML runtimes under cuPHY/src/cuphy (ml_bfw, ml_chest) link their weights
in as one binary blob and parse it with a WeightPack class
(model/ml_*_weights.h). The container is the same for every runtime; only
the 8-byte magic tells them apart:

    [0  ..8 )  magic, one per runtime (b"MLBFWPK1", b"MLCHWPK1")
    [8  ..12)  uint32 version (1)
    [12 ..16)  uint32 entry count
    [16 ..24)  uint64 data offset
    [24 ..off) manifest: { uint32 name length, name bytes (UTF-8),
                           uint64 payload offset in bytes, uint64 FP16 count }
    [off..end) FP16 payload

All integers are little-endian. The manifest ends exactly at the data offset,
every payload offset is 2-byte aligned and names are unique; the runtime
parsers reject a blob that breaks any of these.

This module knows nothing about any model. Each model's export script maps
its checkpoint to an ordered {kernel tensor name: array} dict and calls
pack(); the order of the dict is the order of the manifest and the payload.
Needs only NumPy.
"""

import struct
from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

VERSION = 1
HEADER_SIZE = 24
MAGIC_SIZE = 8

MAGIC_ML_BFW = b"MLBFWPK1"
MAGIC_ML_CHEST = b"MLCHWPK1"


def _check_magic(magic: bytes) -> None:
    """Raise ValueError unless magic is exactly MAGIC_SIZE bytes."""
    if not isinstance(magic, bytes) or len(magic) != MAGIC_SIZE:
        raise ValueError(f"magic must be {MAGIC_SIZE} bytes, got {magic!r}")


def pack(magic: bytes, tensors: Mapping[str, ArrayLike]) -> bytes:
    """Serialize tensors into a weight pack.

    Args:
        magic: The 8-byte magic of the target runtime, e.g. MAGIC_ML_BFW.
        tensors: Ordered mapping of kernel tensor name to an array. Each array
            is flattened row-major and cast to little-endian FP16.

    Returns:
        The blob as bytes.

    Raises:
        ValueError: If the magic is malformed, a name is empty, or the
            manifest would leave the payload at an odd offset (the ml_chest
            parser requires an FP16-aligned payload; renaming one tensor by a
            character fixes it).
    """
    _check_magic(magic)
    payload, manifest = bytearray(), bytearray()
    for name, array in tensors.items():
        encoded = name.encode("utf-8")
        if not encoded:
            raise ValueError("tensor names must be non-empty")
        raw = np.asarray(array).astype("<f2").ravel().tobytes()
        manifest += struct.pack("<I", len(encoded)) + encoded
        manifest += struct.pack("<QQ", len(payload), len(raw) // 2)
        payload += raw  # FP16 only, so every payload offset stays 2-byte aligned
    data_offset = HEADER_SIZE + len(manifest)
    if data_offset % 2:
        raise ValueError(f"data offset {data_offset} is odd; the payload must be FP16-aligned")
    header = magic + struct.pack("<IIQ", VERSION, len(tensors), data_offset)
    return bytes(header + manifest + payload)


def unpack(blob: bytes, magic: bytes | None = None) -> dict[str, np.ndarray]:
    """Parse a weight pack.

    Args:
        blob: The weight pack bytes.
        magic: If given, the blob must carry this magic.

    Returns:
        A dict of kernel tensor name to a flat little-endian FP16 array, in
        manifest order. The arrays are read-only views into blob.

    Raises:
        ValueError: If the blob is malformed, carries another magic or
            version, has an empty tensor name, or breaks a rule the runtime
            parsers enforce.
    """
    if len(blob) < HEADER_SIZE:
        raise ValueError("blob is shorter than the header")
    if magic is not None:
        _check_magic(magic)
        if blob[:MAGIC_SIZE] != magic:
            raise ValueError(f"magic is {bytes(blob[:MAGIC_SIZE])!r}, expected {magic!r}")
    version, count, data_offset = struct.unpack_from("<IIQ", blob, MAGIC_SIZE)
    if version != VERSION:
        raise ValueError(f"unsupported weight pack version {version}")
    if not HEADER_SIZE <= data_offset <= len(blob) or data_offset % 2:
        raise ValueError(f"data offset {data_offset} is outside the blob or misaligned")
    payload_bytes = len(blob) - data_offset
    if payload_bytes % 2:
        raise ValueError("payload is not a whole number of FP16 values")

    pos, out = HEADER_SIZE, {}
    for _ in range(count):
        if pos + 4 > data_offset:
            raise ValueError("truncated manifest entry")
        (length,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        if pos + length + 16 > data_offset:
            raise ValueError("truncated manifest entry")
        name = bytes(blob[pos:pos + length]).decode("utf-8")
        if not name:
            raise ValueError("empty tensor name")
        pos += length
        offset, halves = struct.unpack_from("<QQ", blob, pos)
        pos += 16
        if offset % 2 or offset > payload_bytes or halves > (payload_bytes - offset) // 2:
            raise ValueError(f"{name}: tensor range is outside the payload")
        if name in out:
            raise ValueError(f"duplicate tensor name {name}")
        out[name] = np.frombuffer(blob, "<f2", halves, data_offset + offset)
    if pos != data_offset:
        raise ValueError("manifest does not end at the data offset")
    return out


def compare(tensors: Mapping[str, ArrayLike],
            reference: Mapping[str, ArrayLike]) -> list[tuple[str, float | None]]:
    """Compare two {name: FP16 array} dicts, e.g. a fresh export and a shipped pack.

    Args:
        tensors: The tensors to check, in the order to report them.
        reference: The tensors to compare against.

    Returns:
        A list of (name, max_abs_diff) in the order of tensors. max_abs_diff
        is None when reference lacks the name or holds a different count,
        and 0.0 when the two are identical.
    """
    rows = []
    for name, array in tensors.items():
        ref = reference.get(name)
        a = np.asarray(array, dtype=np.float32).ravel()
        if ref is None or np.size(ref) != a.size:
            rows.append((name, None))
            continue
        b = np.asarray(ref, dtype=np.float32).ravel()
        rows.append((name, float(np.abs(a - b).max(initial=0.0))))
    return rows
