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

"""Tests of the shared weight-pack container. NumPy only.

    python3 -m unittest discover -s tests      # from cuPHY/examples/ml/common/
"""

import struct
import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import weight_pack as wp  # noqa: E402


def tensors() -> dict[str, ArrayLike]:
    """Three small tensors, one of them empty, with an even data offset."""
    return {"ab": np.arange(6, dtype=np.float32).reshape(2, 3) / 4,
            "cd": np.array([-1.5, 65504.0]),
            "ef": np.zeros(0)}


class PackLayout(unittest.TestCase):
    """pack() writes the documented byte layout."""

    def test_header_and_manifest_bytes(self) -> None:
        """Header and manifest match the layout byte for byte."""
        blob = wp.pack(wp.MAGIC_ML_BFW, {"ab": np.array([1.0, -2.0]), "cd": np.array([0.5])})
        manifest = (struct.pack("<I", 2) + b"ab" + struct.pack("<QQ", 0, 2)
                    + struct.pack("<I", 2) + b"cd" + struct.pack("<QQ", 4, 1))
        expected = (b"MLBFWPK1" + struct.pack("<IIQ", 1, 2, 24 + len(manifest)) + manifest
                    + np.array([1.0, -2.0, 0.5], dtype="<f2").tobytes())
        self.assertEqual(blob, expected)

    def test_round_trip_is_an_fp16_cast_in_order(self) -> None:
        """unpack(pack(x)) is x cast to FP16, in insertion order."""
        src = tensors()
        back = wp.unpack(wp.pack(wp.MAGIC_ML_CHEST, src), wp.MAGIC_ML_CHEST)
        self.assertEqual(list(back), list(src))
        for name, array in src.items():
            np.testing.assert_array_equal(back[name], np.asarray(array).astype(np.float16).ravel())

    def test_odd_data_offset_is_rejected(self) -> None:
        """A manifest that leaves the payload misaligned is refused."""
        with self.assertRaises(ValueError):
            wp.pack(wp.MAGIC_ML_BFW, {"a": np.zeros(1)})

    def test_bad_magic_or_empty_name_is_rejected(self) -> None:
        """A malformed magic or an empty tensor name is refused."""
        for magic in (b"SHORT", "MLBFWPK1"):
            with self.assertRaises(ValueError):
                wp.pack(magic, tensors())
        with self.assertRaises(ValueError):
            wp.pack(wp.MAGIC_ML_BFW, {"": np.zeros(1), "ab": np.zeros(1)})


class UnpackValidation(unittest.TestCase):
    """unpack() rejects every pack the runtime parsers reject."""

    def setUp(self) -> None:
        """Build a valid pack to forge."""
        self.blob = wp.pack(wp.MAGIC_ML_BFW, tensors())

    def test_malformed_header_and_manifest(self) -> None:
        """Each forged field fails with the error for that field."""
        size = len(self.blob)
        data_offset = struct.unpack_from("<Q", self.blob, 16)[0]
        first_entry = 24 + 4 + len(b"ab")  # payload offset, then FP16 count
        cases = [
            ("data offset inside the header", "<Q", 16, 20, "outside the blob or misaligned"),
            ("data offset past the end", "<Q", 16, size + 2, "outside the blob or misaligned"),
            ("odd data offset", "<Q", 16, data_offset + 1, "outside the blob or misaligned"),
            ("count past the manifest", "<I", 12, 4, "truncated manifest entry"),
            ("count short of the manifest", "<I", 12, 2, "does not end at the data offset"),
            ("odd payload offset", "<Q", first_entry, 1, "outside the payload"),
            ("payload offset past the end", "<Q", first_entry, size, "outside the payload"),
            ("count past the payload", "<Q", first_entry + 8, size, "outside the payload"),
        ]
        for label, fmt, at, value, message in cases:
            with self.subTest(label):
                blob = bytearray(self.blob)
                struct.pack_into(fmt, blob, at, value)
                with self.assertRaisesRegex(ValueError, message):
                    wp.unpack(bytes(blob))

    def test_odd_payload_size(self) -> None:
        """A payload with half an FP16 value is refused."""
        with self.assertRaisesRegex(ValueError, "whole number of FP16 values"):
            wp.unpack(self.blob + b"\0")

    def test_wrong_magic(self) -> None:
        """A pack for another runtime is refused."""
        with self.assertRaises(ValueError):
            wp.unpack(self.blob, wp.MAGIC_ML_CHEST)

    def test_wrong_version(self) -> None:
        """An unknown container version is refused."""
        blob = bytearray(self.blob)
        struct.pack_into("<I", blob, 8, 2)
        with self.assertRaises(ValueError):
            wp.unpack(bytes(blob))

    def test_truncated_payload(self) -> None:
        """A payload cut short of its last tensor is refused."""
        with self.assertRaises(ValueError):
            wp.unpack(self.blob[:-2])

    def test_duplicate_name(self) -> None:
        """Two entries with the same name are refused."""
        blob = bytearray(self.blob)
        i = blob.index(b"cd")
        blob[i:i + 2] = b"ab"
        with self.assertRaises(ValueError):
            wp.unpack(bytes(blob))

    def test_short_blob(self) -> None:
        """A blob shorter than the header is refused."""
        with self.assertRaises(ValueError):
            wp.unpack(self.blob[:10])

    def test_empty_name(self) -> None:
        """An entry with an empty name is refused."""
        blob = wp.pack(wp.MAGIC_ML_BFW, {"ab": np.zeros(1), "cd": np.zeros(1)})
        # Drop the first entry's 2-byte name, then move the data offset back
        # by those 2 bytes so only the empty name is wrong.
        i = blob.index(b"ab") - 4
        forged = bytearray(blob[:i]) + struct.pack("<I", 0) + blob[i + 6:]
        struct.pack_into("<Q", forged, 16, struct.unpack_from("<Q", blob, 16)[0] - 2)
        with self.assertRaisesRegex(ValueError, "empty tensor name"):
            wp.unpack(bytes(forged))


class Compare(unittest.TestCase):
    """compare() reports per-tensor differences."""

    def test_reports_difference_and_absence(self) -> None:
        """Identical, different and missing tensors are told apart."""
        ref = wp.unpack(wp.pack(wp.MAGIC_ML_BFW, tensors()))
        new = dict(tensors(), cd=np.array([-1.0, 65504.0]), gh=np.zeros(2))
        self.assertEqual(wp.compare(new, ref),
                         [("ab", 0.0), ("cd", 0.5), ("ef", 0.0), ("gh", None)])


if __name__ == "__main__":
    unittest.main()
