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

"""Tests of export_weights.py on synthetic M3 checkpoints and the shipped pack.

    python3 -m unittest discover -s tests      # from ml_bf_training_framework/
"""

import contextlib
import io
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

import export_weights as ew  # noqa: E402
import weight_pack  # noqa: E402  (export_weights puts ../common on the path)

RUNTIME_HEADER = ROOT.parents[2] / "src" / "cuphy" / "ml_bfw" / "model" / "ml_bfw_weights_io.h"

# Independent oracle for the tensor mapping: the kernel slot each trainer
# parameter must land in, written out by hand from ml_bfw_weights_io.h and the
# trainer's module names. It deliberately does not read ew.TENSORS, so a
# swapped or misnamed entry there (two same-shaped tensors trading slots, say)
# fails the tests below instead of agreeing with itself.
RUNTIME_SLOT = {
    "h_conv.weight": "hconv_w",
    "h_conv.bias": "hconv_b",
    "local_encoder.0.weight": "le0_w",
    "local_encoder.0.bias": "le0_b",
    "local_encoder.2.weight": "le2_w",
    "local_encoder.2.bias": "le2_b",
    "snr_film.gamma_net.0.weight": "g0_w",
    "snr_film.gamma_net.0.bias": "g0_b",
    "snr_film.gamma_net.2.weight": "g2_w",
    "snr_film.gamma_net.2.bias": "g2_b",
    "snr_film.beta_net.0.weight": "b0_w",
    "snr_film.beta_net.0.bias": "b0_b",
    "snr_film.beta_net.2.weight": "b2_w",
    "snr_film.beta_net.2.bias": "b2_b",
    "encoder.layers.0.self_attn.q_proj.weight": "q_w",
    "encoder.layers.0.self_attn.q_proj.bias": "q_b",
    "encoder.layers.0.self_attn.k_proj.weight": "k_w",
    "encoder.layers.0.self_attn.k_proj.bias": "k_b",
    "encoder.layers.0.self_attn.v_proj.weight": "v_w",
    "encoder.layers.0.self_attn.v_proj.bias": "v_b",
    "encoder.layers.0.self_attn.out_proj.weight": "o_w",
    "encoder.layers.0.self_attn.out_proj.bias": "o_b",
    "encoder.layers.0.linear1.weight": "l1_w",
    "encoder.layers.0.linear1.bias": "l1_b",
    "encoder.layers.0.linear2.weight": "l2_w",
    "encoder.layers.0.linear2.bias": "l2_b",
    "encoder.layers.0.norm1.weight": "n1_w",
    "encoder.layers.0.norm1.bias": "n1_b",
    "encoder.layers.0.norm2.weight": "n2_w",
    "encoder.layers.0.norm2.bias": "n2_b",
    "ue_output_head.0.weight": "oh0_w",
    "ue_output_head.0.bias": "oh0_b",
    "ue_output_head.2.weight": "oh2_w",
    "ue_output_head.2.bias": "oh2_b",
    "mu_head.0.weight": "mu0_w",
    "mu_head.0.bias": "mu0_b",
    "mu_head.2.weight": "mu2_w",
    "mu_head.2.bias": "mu2_b",
}

SHIPPED_PACK = (ROOT.parents[2] / "src" / "cuphy" / "ml_bfw" / "weights"
                / "ml_bfw_weights_conv_h_p4.bin")


def synthetic_state_dict(seed: int = 0) -> dict[str, torch.Tensor]:
    """Random weights with every deployed parameter name and shape."""
    g = torch.Generator().manual_seed(seed)
    return {key: torch.randn(shape, generator=g) for _, key, shape in ew.TENSORS}


def shipped_pack() -> bytes | None:
    """The shipped pack, or None when it is absent or a Git LFS pointer."""
    if not SHIPPED_PACK.is_file():
        return None
    blob = SHIPPED_PACK.read_bytes()
    return blob if blob[:8] == ew.MAGIC else None


def trainer_state_dict() -> dict[str, torch.Tensor]:
    """The state_dict of the trainer's own M3 model at its default arguments."""
    import train_mlbf  # training/ is on sys.path; imported here to keep it local
    args = train_mlbf.parse_args(["--channel_dir", "unused", "--output_dir", "unused"])
    model, _ = train_mlbf.build_model(args, torch.device("cpu"))
    return model.state_dict()


class TensorMapping(unittest.TestCase):
    """Check the export mapping against oracles that do not come from ew.TENSORS."""

    def test_every_parameter_lands_in_its_runtime_slot(self) -> None:
        """Each trainer parameter is exported into the slot RUNTIME_SLOT names."""
        sd = trainer_state_dict()
        self.assertEqual(set(sd), set(RUNTIME_SLOT))
        # A distinct sentinel per parameter, exact in FP16 (k / 8 for k < 2048).
        sentinel = {key: (i + 1) / 8 for i, key in enumerate(sorted(sd))}
        for key, value in sentinel.items():
            sd[key] = torch.full_like(sd[key], value)
        packed = weight_pack.unpack(weight_pack.pack(ew.MAGIC, ew.to_fp16(sd)), ew.MAGIC)
        self.assertEqual(set(packed), set(RUNTIME_SLOT.values()))
        for key, slot in RUNTIME_SLOT.items():
            np.testing.assert_array_equal(
                packed[slot], np.full(sd[key].numel(), sentinel[key], dtype=np.float16),
                err_msg=f"{key} should be in {slot}")

    def test_gamma_and_beta_are_not_swapped(self) -> None:
        """The same-shaped FiLM gamma and beta weights keep their slots."""
        sd = trainer_state_dict()
        sd["snr_film.gamma_net.0.weight"].fill_(1)
        sd["snr_film.beta_net.0.weight"].fill_(2)
        packed = weight_pack.unpack(weight_pack.pack(ew.MAGIC, ew.to_fp16(sd)), ew.MAGIC)
        np.testing.assert_array_equal(packed["g0_w"], np.ones(8, dtype=np.float16))
        np.testing.assert_array_equal(packed["b0_w"], np.full(8, 2, dtype=np.float16))

    @unittest.skipUnless(RUNTIME_HEADER.is_file(), "runtime sources not present")
    def test_manifest_order_matches_the_runtime_loader(self) -> None:
        """Manifest order and names match the put() calls of the runtime loader."""
        loader = RUNTIME_HEADER.read_text()
        bound = list(dict.fromkeys(re.findall(r'put\("([a-z0-9_]+)"', loader)))
        self.assertEqual(sorted(bound), sorted(RUNTIME_SLOT.values()))
        packed = weight_pack.unpack(
            weight_pack.pack(ew.MAGIC, ew.to_fp16(trainer_state_dict())), ew.MAGIC)
        self.assertEqual(list(packed), bound)


class ExportWeightsTest(unittest.TestCase):
    """Loading, checking, warning and writing in export_weights.py."""

    def test_round_trip_is_fp16_cast(self) -> None:
        """The exported pack holds each parameter cast to FP16."""
        sd = synthetic_state_dict()
        blob = weight_pack.pack(ew.MAGIC, ew.to_fp16(sd))
        self.assertEqual(blob[:8], b"MLBFWPK1")
        back = weight_pack.unpack(blob, ew.MAGIC)
        self.assertEqual(list(back), [n for n, _, _ in ew.TENSORS])
        for name, key, _ in ew.TENSORS:
            np.testing.assert_array_equal(
                back[name], sd[key].numpy().astype(np.float16).ravel())

    def test_raw_and_ema_from_checkpoint(self) -> None:
        """--weights raw and ema read the matching state_dict."""
        raw, ema = synthetic_state_dict(0), synthetic_state_dict(1)
        ck = {"model_state_dict": raw, "ema_state_dict": {"shadow": ema, "decay": 0.999},
              "args": {"rzf_lambda_c": None}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ck.pt"
            torch.save(ck, path)
            for which, src in (("raw", raw), ("ema", ema)):
                sd, args = ew.load_state_dict(path, which)
                self.assertTrue(torch.equal(sd["h_conv.weight"], src["h_conv.weight"]))
                self.assertEqual(args, {"rzf_lambda_c": None})

    def test_nested_wrapper_prefixes_are_stripped(self) -> None:
        """Nested DataParallel/torch.compile prefixes are removed."""
        nested = {"_orig_mod.module." + k: v for k, v in synthetic_state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sd.pt"
            torch.save(nested, path)
            sd, _ = ew.load_state_dict(path, "raw")
        self.assertEqual(set(sd), {key for _, key, _ in ew.TENSORS})

    def test_names_colliding_after_prefix_removal_are_rejected(self) -> None:
        """Two names that collide after prefix removal are refused."""
        sd = synthetic_state_dict()
        sd["module.h_conv.weight"] = torch.ones(8, 8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sd.pt"
            torch.save(sd, path)
            with self.assertRaisesRegex(ew.ExportError, "h_conv.weight under two"):
                ew.load_state_dict(path, "raw")

    def test_failed_write_keeps_the_existing_pack(self) -> None:
        """A failed write leaves the old pack and no temporary file."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "w.bin"
            out.write_bytes(b"old pack")
            with mock.patch.object(ew.os, "replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    ew.write_atomically(out, b"new pack")
            self.assertEqual(out.read_bytes(), b"old pack")
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["w.bin"])
            ew.write_atomically(out, b"new pack")
            self.assertEqual(out.read_bytes(), b"new pack")

    def test_cli_reports_a_write_error(self) -> None:
        """An unwritable --out exits 1 with an error message."""
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ck.pt"
            torch.save(synthetic_state_dict(), ckpt)
            blocker = Path(tmp) / "file"
            blocker.write_bytes(b"")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = ew.main(["--ckpt", str(ckpt), "--out", str(blocker / "w.bin")])
            self.assertEqual(code, 1)
            self.assertIn("cannot write", err.getvalue())

    def test_ema_of_a_bare_state_dict_is_rejected(self) -> None:
        """EMA weights cannot be taken from a bare state_dict."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sd.pt"
            torch.save(synthetic_state_dict(), path)
            with self.assertRaises(ew.ExportError):
                ew.load_state_dict(path, "ema")

    def test_every_bad_tensor_is_reported(self) -> None:
        """Missing, misshaped, non-finite and overflowing tensors are all listed."""
        sd = synthetic_state_dict()
        sd["ue_output_head.0.weight"] = torch.zeros(32, 64)
        sd["mu_head.2.bias"] = torch.tensor([float("nan")])
        sd["h_conv.bias"] = torch.full((8,), 1e5)
        del sd["encoder.layers.0.norm1.weight"]
        with self.assertRaises(ew.ExportError) as cm:
            ew.to_fp16(sd)
        for name in ("oh0_w", "mu2_b", "hconv_b", "n1_w"):
            self.assertIn(name, str(cm.exception))

    def test_cli_writes_blob_and_warns_about_lambda(self) -> None:
        """The CLI writes the pack and prints the rZF and GELU warnings."""
        with tempfile.TemporaryDirectory() as tmp:
            ckpt, out = Path(tmp) / "ck.pt", Path(tmp) / "w.bin"
            sd = {"module." + k: v for k, v in synthetic_state_dict().items()}
            torch.save({"model_state_dict": sd,
                        "args": {"rzf_lambda_c": 0.5, "gelu": "erf"}}, ckpt)
            run = subprocess.run([sys.executable, str(ROOT / "training" / "export_weights.py"),
                                  "--ckpt", str(ckpt), "--out", str(out)],
                                 check=True, capture_output=True, text=True)
            # An explicit 0.5 is not the runtime's 0.5 K / ||H||_F^2 either.
            self.assertIn("warning: trained with --rzf_lambda_c 0.5", run.stdout)
            self.assertIn("warning: trained with --gelu erf", run.stdout)
            self.assertEqual(len(weight_pack.unpack(out.read_bytes(), ew.MAGIC)), len(ew.TENSORS))

    def test_cli_error_exits_nonzero(self) -> None:
        """An unusable checkpoint exits 1 and writes nothing."""
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ck.pt"
            torch.save({"h_conv.weight": torch.zeros(8, 8)}, ckpt)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = ew.main(["--ckpt", str(ckpt), "--out", str(Path(tmp) / "w.bin")])
            self.assertEqual(code, 1)
            self.assertIn("missing", err.getvalue())
            self.assertFalse((Path(tmp) / "w.bin").exists())

    def test_extra_layer_is_rejected(self) -> None:
        """A second transformer layer is refused instead of dropped."""
        sd = synthetic_state_dict()
        for key in [k for k in sd if k.startswith("encoder.layers.0.")]:
            sd[key.replace("layers.0.", "layers.1.")] = sd[key].clone()
        with self.assertRaisesRegex(ew.ExportError, "encoder.layers.1.linear1.weight"):
            ew.to_fp16(sd)

    def test_other_architecture_is_rejected(self) -> None:
        """Recorded architecture arguments must match the deployed model."""
        ew.check_architecture(None)
        ew.check_architecture({"n_stages": 2, "gelu": "tanh", "loss": "alpha"})
        with self.assertRaises(ew.ExportError) as cm:
            ew.check_architecture({"n_stages": 3, "n_tx_layers": 2, "d_ue": 32})
        self.assertIn("--n_stages 3", str(cm.exception))
        self.assertIn("--n_tx_layers 2", str(cm.exception))

    def test_every_explicit_rzf_lambda_warns(self) -> None:
        """Any explicit --rzf_lambda_c warns, including 0.5; None does not."""
        self.assertEqual(ew.runtime_warnings({"rzf_lambda_c": None}), [])
        self.assertEqual(ew.runtime_warnings(None), [])
        for lam in (0.5, 0.3):
            (warning,) = ew.runtime_warnings({"rzf_lambda_c": lam})
            self.assertIn(f"--rzf_lambda_c {lam}", warning)
            self.assertIn("0.5 K / ||H||_F^2", warning)

    def test_other_mu_range_is_rejected(self) -> None:
        """mu_min and mu_max are each checked against the runtime."""
        ew.check_architecture({"mu_min": 0.01, "mu_max": 1.0})
        for args, flag in (({"mu_min": 0.2}, "--mu_min 0.2"), ({"mu_max": 2.0}, "--mu_max 2.0")):
            with self.assertRaisesRegex(ew.ExportError, flag):
                ew.check_architecture(args)

    def test_shipped_pack_reexports_byte_for_byte(self) -> None:
        """Unpacking the shipped pack into a checkpoint and exporting it again is lossless."""
        blob = shipped_pack()
        if blob is None:
            self.skipTest(f"shipped weight pack not present: {SHIPPED_PACK}")
        packed = weight_pack.unpack(blob, ew.MAGIC)
        self.assertEqual(list(packed), [n for n, _, _ in ew.TENSORS])
        sd = {key: torch.from_numpy(packed[name].astype(np.float32).reshape(shape))
              for name, key, shape in ew.TENSORS}
        self.assertEqual(weight_pack.pack(ew.MAGIC, ew.to_fp16(sd)), blob)


if __name__ == "__main__":
    unittest.main()
