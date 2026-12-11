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

"""Tests of the JSON data registry and of the least-squares baseline and band placement of ``eval_prb.py``."""
import json
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.data import DATA_VERSIONS, get_data_registration, load_registry_file  # noqa: E402
from eval_prb import ls_baseline  # noqa: E402

EXAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "configs", "examples", "data_registry_example.json")


def _write(directory: str, content: object) -> str:
    path = os.path.join(directory, "registry.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(content, handle)
    return path


class DataRegistryTest(unittest.TestCase):
    """``--data_registry``: validation, merging over the built-in versions, path resolution."""

    def test_example_file_is_valid_and_merged(self) -> None:
        """The shipped example loads; its version is resolved under the root; built-ins stay available."""
        self.assertIn("my_data", load_registry_file(EXAMPLE))
        reg = get_data_registration("my_data", root="/root", registry=EXAMPLE)
        self.assertEqual({e["path"] for e in reg["train"]}, {"/root/example"})
        self.assertEqual([e["mode"] for e in reg["test"]], ["simo", "cdm", "fdm"])
        self.assertIn("val", get_data_registration("uma", root="/root", registry=EXAMPLE))

    def test_environment_variable_and_builtin_untouched(self) -> None:
        """``$ML_CHEST_DATA_REGISTRY`` is honoured and the built-in table is not modified."""
        before = json.dumps(DATA_VERSIONS, sort_keys=True)
        os.environ["ML_CHEST_DATA_REGISTRY"] = EXAMPLE
        try:
            self.assertIn("train", get_data_registration("my_data", root="r"))
        finally:
            del os.environ["ML_CHEST_DATA_REGISTRY"]
        self.assertNotIn("my_data", DATA_VERSIONS)
        self.assertEqual(before, json.dumps(DATA_VERSIONS, sort_keys=True))
        with self.assertRaises(ValueError):
            get_data_registration("my_data", root="r")

    def test_same_name_replaces_builtin(self) -> None:
        """A version with a built-in name replaces it."""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, {"example": {"train": {"path": "p", "mode": "simo", "seed": 3}}})
            reg = get_data_registration("example", root="r", registry=path)
        self.assertEqual(reg["train"]["path"], os.path.join("r", "p"))
        self.assertNotIn("val", reg)

    def test_validation_errors(self) -> None:
        """Malformed files are rejected with a message naming the problem."""
        good = {"path": "p", "mode": "simo", "seed": 1}
        cases = {
            "unknown split": {"v": {"trainn": [good]}},
            "misses": {"v": {"train": [{"path": "p", "mode": "simo"}]}},
            "unknown mode": {"v": {"train": [dict(good, mode="siso")]}},
            "must map": {"v": []},
            "non-empty": {},
            "empty entry list": {"v": {"train": []}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            for message, content in cases.items():
                with self.assertRaisesRegex(ValueError, message):
                    load_registry_file(_write(tmp, content))


class LsBaselineTest(unittest.TestCase):
    """``ls_baseline``: gain removal, layout, pilot-pair de-spreading."""

    def test_gain_and_layout(self) -> None:
        """The band ``[B, 6N, P, R, T]`` becomes ``[B, P, R, 6N, T]`` divided by the gain."""
        band = torch.randn(2, 8, 1, 4, 1, dtype=torch.complex64)
        out = ls_baseline(band, 2.0, False)
        self.assertEqual(tuple(out.shape), (2, 1, 4, 8, 1))
        self.assertTrue(torch.allclose(out, band.permute(0, 2, 3, 1, 4) / 2.0))

    def test_despread_removes_occ(self) -> None:
        """A CDM pair ``h + w h_other`` with ``w = +1 / -1`` averages to ``h`` for a flat ``h_other``."""
        h = torch.randn(1, 1, 4, 1, 1, dtype=torch.complex64).expand(1, 1, 4, 8, 1)
        other = torch.randn(1, 1, 4, 1, 1, dtype=torch.complex64).expand(1, 1, 4, 8, 1)
        sign = torch.tensor([1.0, -1.0]).repeat(4).view(1, 1, 1, 8, 1)
        band = (h + sign * other).permute(0, 3, 1, 2, 4)                       # [B, 6N, P, R, T]
        plain = ls_baseline(band, 1.0, False)
        spread = ls_baseline(band, 1.0, True)
        self.assertGreater(float((plain - h).abs().max()), 0.1)
        self.assertTrue(torch.allclose(spread, h, atol=1e-6))


if __name__ == "__main__":
    unittest.main()


class BandStartTest(unittest.TestCase):
    """``band_start``: the runtime's whole-PRB placement."""

    def test_reference_values(self) -> None:
        """Known starts of the runtime rule: 4 PRB in 192, 31 PRB in 192, 273 PRB in 1664 (centred would be 13)."""
        from eval_prb import band_start
        self.assertEqual(band_start(192, 24), 84)
        self.assertEqual(band_start(192, 186), 0)
        self.assertEqual(band_start(1664, 1638), 12)

    def test_properties(self) -> None:
        """Whole-PRB start (multiple of 6), never right of the centre, the band always fits the grid."""
        from eval_prb import band_start
        for grid in (192, 256, 384, 768, 1664):
            for prb in range(1, 274):
                band = 6 * prb
                if band > grid:
                    continue
                start = band_start(grid, band)
                self.assertEqual(start % 6, 0)
                self.assertLessEqual(start, (grid - band) // 2)
                self.assertGreaterEqual(start, 0)
                self.assertLessEqual(start + band, grid)


if __name__ == "__main__":
    unittest.main()
