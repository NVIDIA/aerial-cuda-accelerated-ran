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


"""Tests of the runtime weight export (``python -m pytest tests`` or ``python -m unittest discover tests``).

The byte-exact test needs a deploy bundle and a GPU: set ``ML_CHEST_TEST_BUNDLE`` to the bundle directory,
``ML_CHEST_TEST_PARAMS_SHA256`` to the expected sha256 of ``params.bin`` and, if the reference export clipped the
calibrated bound, ``ML_CHEST_TEST_HC_HI_CLIP`` (e.g. ``4.25``). Without them it is skipped.
"""
import hashlib
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from quant import boundary, fp8  # noqa: E402
from quant.clamp import ClampConfig, all_sites, site_family  # noqa: E402
from quant.writer import write_params  # noqa: E402


class Fp8Test(unittest.TestCase):
    """E4M3 rounding and the weight quantiser."""

    def test_codes(self) -> None:
        """Known E4M3FN bit patterns, saturation and sign."""
        x = torch.tensor([0.0, 1.0, -1.0, 448.0, 1e6, -1e6, 0.5])
        codes = fp8.e4m3_codes(x).tolist()
        self.assertEqual(codes, [0x00, 0x38, 0xB8, 0x7E, 0x7E, 0xFE, 0x30])

    def test_round_is_nearest_even(self) -> None:
        """1.0625 is halfway between 1.0 and 1.125 and rounds to the even mantissa."""
        self.assertEqual(fp8.e4m3_round(torch.tensor([1.0625, 1.1875])).tolist(), [1.0, 1.25])

    def test_weight_scale_and_codes(self) -> None:
        """Per-output-channel scale ``amax / 448`` and the codes of the channel maximum."""
        w = torch.tensor([[1.0, -2.0, 0.5], [448.0, 1.0, 0.0]])
        codes, scale = fp8.quantize_weight(w, "lin")
        self.assertTrue(torch.allclose(scale, torch.tensor([2.0 / 448.0, 1.0])))
        self.assertEqual(codes[0, 1].item(), 0xFE)          # -amax -> -448
        self.assertEqual(codes[1, 0].item(), 0x7E)          # +amax -> +448
        _, scaled = fp8.quantize_weight(w, "lin", torch.tensor([2.0, 4.0]))
        self.assertTrue(torch.allclose(scaled, scale * torch.tensor([2.0, 4.0])))

    def test_block_dense_channel_order(self) -> None:
        """Block-dense weights ``[k, g, in, out]`` give channel ``group * out + n``."""
        w = torch.zeros(3, 2, 4, 5)
        w[1, 1, 2, 3] = 7.0
        amax = fp8.channel_amax(w, "bd")
        self.assertEqual(amax.shape, (10,))
        self.assertEqual(amax.nonzero().flatten().tolist(), [1 * 5 + 3])

    def test_registry(self) -> None:
        """The operator registry has unique names and a kind for each."""
        self.assertEqual(len(fp8.QNAMES), len(set(fp8.QNAMES)))
        self.assertEqual(set(fp8.OP_KIND.values()), {"lin", "pw", "bd", "conv"})
        self.assertEqual(fp8.act_key("dec_stages.0.up.skip_geglu_g"), "dec_stages.0.up.skip_geglu_v")


class ClampTest(unittest.TestCase):
    """Clamp configuration and boundary mode parsing."""

    def test_config(self) -> None:
        """Defaults, family and site overrides."""
        cfg = ClampConfig.from_meta({"pn": "hard", "site": {"dec_stages.1.up.skip_norm": "smooth"}})
        self.assertEqual(cfg.mode_of("pn", "embed.proj.v4_dn"), "hard")
        self.assertEqual(cfg.mode_of("pn", "dec_stages.1.up.skip_norm"), "smooth")
        self.assertEqual(cfg.mode_of("guard", "x#attn"), "smooth")
        with self.assertRaises(KeyError):
            ClampConfig.from_meta({"unknown": 1})

    def test_sites(self) -> None:
        """Every site has a family; names are unique."""
        sites = all_sites()
        self.assertEqual(len(sites), len(set(sites)))
        self.assertEqual({site_family(s) for s in sites}, {"pn", "guard", "gmc"})

    def test_parse_modes(self) -> None:
        """Modes strings, ``all`` and presets."""
        self.assertEqual(boundary.parse_modes("S0:qop,U0"), {"S0": "qop", "U0": "pt"})
        self.assertEqual(len(boundary.parse_modes("all:pt")), len(boundary.BOUNDARIES))
        self.assertEqual(boundary.parse_modes("none"), {})
        with self.assertRaises(ValueError):
            boundary.parse_modes("Z:pt")


class WriterTest(unittest.TestCase):
    """``params.bin`` / ``params.idx`` layout."""

    def test_layout(self) -> None:
        """4-byte alignment, storage types, index text and round trip."""
        tensors = {"a": torch.arange(3, dtype=torch.uint8), "b": torch.tensor([1.5, 2.5]),
                   "c": torch.tensor(7, dtype=torch.int64), "d": torch.zeros(2, 3, dtype=torch.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            prefix = os.path.join(tmp, "p")
            index = write_params(tensors, prefix)
            with open(prefix + ".bin", "rb") as handle:
                blob = handle.read()
            with open(prefix + ".idx", encoding="utf-8") as handle:
                lines = handle.read().splitlines()
        self.assertEqual([index[k]["offset"] for k in "abcd"], [0, 4, 12, 16])
        self.assertEqual([index[k]["dtype"] for k in "abcd"], ["u8", "f32", "i32", "f32"])
        self.assertEqual(lines, ["a u8 0 1 3", "b f32 4 1 2", "c i32 12 0 ", "d f32 16 2 2 3"])
        self.assertEqual(blob[:3], bytes([0, 1, 2]))
        self.assertEqual(blob[3:4], b"\0")
        self.assertEqual(torch.frombuffer(bytearray(blob[4:12]), dtype=torch.float32).tolist(), [1.5, 2.5])
        self.assertEqual(len(blob), 16 + 24)

    def test_rejects_other_types(self) -> None:
        """Only uint8, int32 and float32 are storage types."""
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TypeError):
                write_params({"x": torch.zeros(2, dtype=torch.float64)}, os.path.join(tmp, "p"))


@unittest.skipUnless(os.environ.get("ML_CHEST_TEST_BUNDLE") and os.environ.get("ML_CHEST_TEST_PARAMS_SHA256")
                     and torch.cuda.is_available(), "needs ML_CHEST_TEST_BUNDLE, ML_CHEST_TEST_PARAMS_SHA256, a GPU")
class BundleExportTest(unittest.TestCase):
    """Byte-exact export of a reference bundle."""

    def test_params_sha256(self) -> None:
        """``params.bin`` of the reference bundle has the expected sha256."""
        from quant import export_runtime_weights, load_bundle
        clip = os.environ.get("ML_CHEST_TEST_HC_HI_CLIP")
        bundle = load_bundle(os.environ["ML_CHEST_TEST_BUNDLE"], hc_hi_clip=float(clip) if clip else None)
        with tempfile.TemporaryDirectory() as tmp:
            files = export_runtime_weights(bundle, tmp)
            with open(files["params.bin"], "rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
        self.assertEqual(digest, os.environ["ML_CHEST_TEST_PARAMS_SHA256"])


if __name__ == "__main__":
    unittest.main()
