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

"""CPU tests of the trainer's contracts: rank layouts, batch preparation, MI,
gradients, matched evaluation, the CLI and an end-to-end run with resume.

    python -m unittest discover -s tests      # from ml_bf_training_framework/
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # these tests are CPU-only by design

import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

import train_mlbf as T  # noqa: E402

CPU = torch.device("cpu")


def random_channels(n: int, seed: int = 0) -> torch.Tensor:
    """``[n, 64, 32]`` complex64 i.i.d. Rayleigh channels."""
    g = torch.Generator().manual_seed(seed)
    re = torch.randn(n, T.N_ANT, 32, generator=g)
    im = torch.randn(n, T.N_ANT, 32, generator=g)
    return torch.complex(re, im) / math.sqrt(2)


def write_dataset(out_dir: Path, n_shards: int = 10, per_shard: int = 8) -> None:
    """Shards in the generator's layout, filled with random channels."""
    H = random_channels(n_shards * per_shard).numpy()
    for s in range(n_shards):
        seeds = np.arange(s * per_shard + 1, (s + 1) * per_shard + 1)
        name = f"channels_{seeds[0]:06d}_{seeds[-1]:06d}.h5"
        with h5py.File(out_dir / name, "w") as f:
            grp = f.create_group("H")
            for i in range(per_shard):
                grp.create_dataset(f"sample_{i:04d}", data=H[s * per_shard + i])
            f.create_dataset("seeds", data=seeds.astype(np.int64))


class ChannelList(Dataset):
    """In-memory stand-in for ``RawChannelDataset``: item ``i`` is ``H[i]``."""

    def __init__(self, H: torch.Tensor) -> None:
        """Wrap ``H``, ``[N, N_ant, K_max]`` complex."""
        self.channels = H

    def __len__(self) -> int:
        """Number of channels."""
        return self.channels.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Channel ``idx``."""
        return self.channels[idx]


def reference_per_ue_mi(H: np.ndarray, V: np.ndarray, noise_var: float,
                        bcfg: "T.BatchConfig") -> np.ndarray:
    """Per-UE MI from the SINR form ``log2 det(I + R_k^-1 S_k S_k^H)``, float64."""
    K = bcfg.K
    out = np.zeros((H.shape[0], bcfg.n_ue))
    for b in range(H.shape[0]):
        G = H[b, :, :K].T @ V[b, :, :K]          # y = H^T x, as in the trainer
        for k in range(bcfg.n_ue):
            sl = slice(bcfg.offsets[k], bcfg.offsets[k] + bcfg.ranks[k])
            A = G[sl, :]
            S = A[:, sl]
            R = A @ A.conj().T - S @ S.conj().T + noise_var * np.eye(bcfg.ranks[k])
            M = np.eye(bcfg.ranks[k]) + np.linalg.solve(R, S @ S.conj().T)
            out[b, k] = np.log2(np.linalg.det(M).real)
    return out


class RankLayouts(unittest.TestCase):
    """Rank layouts of the evaluation configs and the sampler."""

    def check_layout(self, bcfg: "T.BatchConfig", max_k: int = 32) -> None:
        """Assert that ``bcfg`` packs ranks 1..4 contiguously within ``max_k`` columns."""
        self.assertEqual(len(bcfg.ranks), bcfg.n_ue)
        self.assertEqual(len(bcfg.offsets), bcfg.n_ue + 1)
        self.assertEqual(bcfg.offsets[0], 0)
        for k, r in enumerate(bcfg.ranks):
            self.assertIn(r, (1, 2, 3, 4))
            self.assertEqual(bcfg.offsets[k + 1] - bcfg.offsets[k], r)
        self.assertEqual(bcfg.K, sum(bcfg.ranks))
        self.assertLessEqual(bcfg.K, max_k)

    def test_eval_configs_fit_the_canvas(self) -> None:
        """Every evaluation layout is valid and fits the 16-UE canvas."""
        for ecfg in T.EVAL_CONFIGS:
            self.check_layout(ecfg)
            self.assertLessEqual(ecfg.n_ue, T.M3Config.n_ue_max)

    def test_sampled_layouts_stay_in_bounds(self) -> None:
        """Sampled training layouts stay within the UE and column bounds."""
        random.seed(0)
        for _ in range(3000):
            bcfg = T.sample_config_mixed(2, 16, 32, 0.5, [1, 4, 2, 5])
            self.check_layout(bcfg)
            self.assertTrue(2 <= bcfg.n_ue <= 16)

    def test_from_ranks_offsets(self) -> None:
        """``from_ranks`` computes offsets, K and the label."""
        bcfg = T.BatchConfig.from_ranks(3, [1, 4, 2])
        self.assertEqual(bcfg.offsets, [0, 1, 5, 7])
        self.assertEqual(bcfg.K, 7)
        self.assertEqual(bcfg.label, "3ue_1r4+1r2+1r1")


class BatchPreparation(unittest.TestCase):
    """Channel loading and per-UE SNR scaling."""

    def test_source_tensor_is_not_mutated(self) -> None:
        """Preparing a batch leaves the dataset tensor untouched."""
        H_raw = random_channels(4)
        before = H_raw.clone()
        bcfg = T.BatchConfig.from_ranks(4, [2, 4, 1, 3])
        T.prepare_batch(H_raw, bcfg, 20.0, 5.0, CPU, None)
        H_c = T.load_channels(H_raw, bcfg, CPU)
        T.apply_per_ue_snr(H_c, torch.full((4, 4), 30.0), bcfg)
        self.assertTrue(torch.equal(H_raw, before))

    def test_per_ue_snr_scales_only_its_block(self) -> None:
        """Each UE's SNR scales only that UE's columns."""
        H_raw = random_channels(2)
        bcfg = T.BatchConfig.from_ranks(3, [1, 2, 1])
        H_c = T.load_channels(H_raw, bcfg, CPU)
        T.apply_per_ue_snr(H_c, torch.tensor([[0.0, 20.0, 10.0]] * 2), bcfg)
        ratio = (H_c / H_raw[:, :, :bcfg.K]).abs().mean(dim=1)
        expected = torch.tensor([1.0, 10.0, 10.0, math.sqrt(10.0)])
        torch.testing.assert_close(ratio, expected.expand(2, 4), rtol=1e-5, atol=1e-5)


class MutualInformation(unittest.TestCase):
    """The MI used for loss and scoring."""

    def test_matches_independent_sinr_form(self) -> None:
        """Per-UE and total MI match a float64 SINR-form reference."""
        for ranks in ([2] * 8, [4, 4, 2, 1], [1] * 16, [3, 1, 3, 1]):
            bcfg = T.BatchConfig.from_ranks(len(ranks), ranks)
            H = T.load_channels(random_channels(3, seed=len(ranks)), bcfg, CPU)
            T.apply_per_ue_snr(H, torch.full((3, bcfg.n_ue), 15.0), bcfg)
            V = T.compute_rzf_torch(H, bcfg.K)
            got = T.compute_per_ue_mi(H, V, T.NOISE_VAR, bcfg).double().numpy()
            want = reference_per_ue_mi(H.numpy().astype(np.complex128),
                                       V.numpy().astype(np.complex128), T.NOISE_VAR, bcfg)
            np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-3)
            torch.testing.assert_close(T.compute_mimo_mi(H, V, T.NOISE_VAR, bcfg),
                                       torch.from_numpy(want.sum(1)).float(),
                                       rtol=2e-3, atol=2e-2)

    def test_rzf_meets_the_power_budget(self) -> None:
        """rZF precoders have unit total power."""
        bcfg = T.BatchConfig.uniform(16, 2)
        H = T.load_channels(random_channels(3), bcfg, CPU)
        V = T.compute_rzf_torch(H, bcfg.K)
        power = (V.abs() ** 2).sum(dim=(-2, -1))
        torch.testing.assert_close(power, torch.ones(3), rtol=1e-4, atol=1e-4)


class Gradients(unittest.TestCase):
    """Backpropagation through the unfolded stages."""

    def test_all_stages_give_finite_gradients(self) -> None:
        """Both physics modes give finite, non-zero gradients."""
        for mode in ("fast", "cuda_parity_fastchol"):
            with self.subTest(physics_mode=mode):
                torch.manual_seed(0)
                args = T.parse_args(["--channel_dir", "x", "--output_dir", "x",
                                     "--physics_mode", mode])
                model, _ = T.build_model(args, CPU)
                bcfg = T.BatchConfig.from_ranks(5, [2, 4, 1, 3, 2])
                H_c, V0, snr, S0, T0 = T.prepare_batch(random_channels(4), bcfg, 15.0,
                                                       5.0, CPU, None)
                loss = sum(-T.compute_mimo_mi(H_c, out.V, T.NOISE_VAR, bcfg).mean()
                           for out in T.unfold_stages(model, H_c, snr, bcfg, V0, S0, T0,
                                                      args.n_stages))
                loss.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(grads)
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertTrue(any(g.abs().sum() > 0 for g in grads))


class MatchedEvaluation(unittest.TestCase):
    """Model and references are scored on the same samples and SNRs."""

    def setUp(self) -> None:
        """Eleven random channels and an 8x2 layout."""
        self.ds = ChannelList(random_channels(11))
        self.bcfg = T.BatchConfig.uniform(8, 2)

    def collect(self, batch_size: int, snr_var: float, n: int):
        """All ``(H, snr)`` of the first ``n`` samples, concatenated."""
        loader = DataLoader(self.ds, batch_size=batch_size, shuffle=False)
        pairs = list(T.eval_batches(loader, self.bcfg, 10.0, snr_var, n, CPU))
        return torch.cat([h for h, _ in pairs]), torch.cat([s for _, s in pairs])

    def test_bins_do_not_depend_on_batch_size(self) -> None:
        """Samples and SNRs are the same at any batch size."""
        H3, s3 = self.collect(3, 5.0, 7)
        H5, s5 = self.collect(5, 5.0, 7)
        self.assertEqual(H3.shape[0], 7)
        self.assertTrue(torch.equal(s3, s5))
        self.assertTrue(torch.equal(H3, H5))
        self.assertLessEqual((s3 - 10.0).abs().max().item(), 5.0)

    def test_zero_spread_is_the_bin_snr(self) -> None:
        """With no spread every UE sits at the bin SNR."""
        _, s = self.collect(4, 0.0, 100)
        self.assertEqual(s.shape[0], 11)
        self.assertTrue(torch.all(s == 10.0))

    def test_references_use_the_model_bins(self) -> None:
        """The rZF reference equals rZF on the model's own bins."""
        with contextlib.redirect_stdout(io.StringIO()):
            refs = T.compute_references(self.ds, [10.0], 5.0, 1, 7, CPU)
        H, _ = self.collect(2, 5.0, 7)
        rzf = T.compute_mimo_mi(H, T.compute_rzf_torch(H, self.bcfg.K),
                                T.NOISE_VAR, self.bcfg).mean().item()
        self.assertAlmostEqual(refs["rzf"]["8x2@10"], rzf, places=3)


class CommandLine(unittest.TestCase):
    """CLI validation and shard-count checks."""

    BASE = ["--channel_dir", "x", "--output_dir", "x"]

    def test_d_max_boundaries(self) -> None:
        """Only ``--d_max 4`` is accepted."""
        self.assertEqual(T.parse_args(self.BASE + ["--d_max", "4"]).d_max, 4)
        for bad in ("2", "8"):
            with self.assertRaises(SystemExit) as ctx:
                T.parse_args(self.BASE + ["--d_max", bad])
            self.assertIn("--d_max must be 4", str(ctx.exception))

    def test_inconsistent_flags_are_rejected(self) -> None:
        """Inconsistent flag combinations stop before any work."""
        for extra in (["--stage_weights", "1.0"], ["--rank_weights", "1,1,1"],
                      ["--snr_base", "7"], ["--eval_samples", "0"],
                      ["--min_ue", "5", "--max_ue", "4"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                T.parse_args(self.BASE + extra)

    def test_fractional_or_repeated_snrs_are_rejected(self) -> None:
        """Evaluation SNRs must be distinct whole dB values."""
        for extra, msg in ((["--eval_snrs", "0,7.5,25"], "whole dB"),
                           (["--eval_snrs", "7,7.5,25"], "whole dB"),
                           (["--snr_base", "25.5", "--eval_snrs", "25.5"], "whole dB"),
                           (["--eval_snrs", "5,25,25"], "repeated")):
            with self.subTest(extra=extra), self.assertRaises(SystemExit) as ctx:
                T.parse_args(self.BASE + extra)
            self.assertIn(msg, str(ctx.exception))
        args = T.parse_args(self.BASE + ["--eval_snrs=-5.0,10,25"])
        self.assertEqual(args.eval_snrs, "-5.0,10,25")

    def test_eval_only_does_not_need_snr_base(self) -> None:
        """``--snr_base`` must be an eval SNR for training, not for ``--eval_only``."""
        with self.assertRaises(SystemExit):
            T.parse_args(self.BASE + ["--eval_snrs", "10"])
        args = T.parse_args(self.BASE + ["--eval_snrs", "10", "--eval_only", "x.pt"])
        self.assertEqual(args.eval_snrs, "10")

    def test_every_split_must_have_the_channel_shape(self) -> None:
        """A train split of another shape stops the run before training."""
        with tempfile.TemporaryDirectory() as tmp:
            write_dataset(Path(tmp))
            train, _, _ = T.split_shards(tmp)
            for fpath in train:
                with h5py.File(fpath, "r+") as f:
                    for key in list(f["H"]):
                        data = f["H"][key][:, :16]
                        del f["H"][key]
                        f["H"].create_dataset(key, data=data)
            with self.assertRaises(SystemExit) as ctx, \
                    contextlib.redirect_stdout(io.StringIO()):
                T.main(["--channel_dir", tmp, "--output_dir", str(Path(tmp) / "out"),
                        "--epochs", "1"])
            self.assertIn("in the train split", str(ctx.exception))

    def test_too_few_shards_is_rejected(self) -> None:
        """Splitting needs at least 10 shards."""
        with tempfile.TemporaryDirectory() as tmp:
            write_dataset(Path(tmp), n_shards=5)
            with self.assertRaises(SystemExit) as ctx:
                T.split_shards(tmp)
            self.assertIn("at least 10", str(ctx.exception))


class ReferenceProtocol(unittest.TestCase):
    """When a cached reference file may be reused."""

    def protocol(self, channel_dir: Path) -> dict:
        """Reference protocol of the dataset in ``channel_dir`` at 25 dB."""
        args = T.parse_args(["--channel_dir", str(channel_dir), "--output_dir", "x"])
        _, val, test = T.split_shards(str(channel_dir))
        return T.reference_protocol(args, [25.0], val, test)

    def test_same_names_other_contents_do_not_match(self) -> None:
        """Shards with the same names but other contents give another protocol."""
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.mkdir()
            b.mkdir()
            write_dataset(a)
            write_dataset(b)
            self.assertEqual(self.protocol(a), self.protocol(b))

            _, val, _ = T.split_shards(str(b))
            with h5py.File(val[0], "r+") as f:
                f["H/sample_0003"][0, 0] += 1.0
            pa, pb = self.protocol(a), self.protocol(b)
            self.assertEqual([n for n, _ in pa["val_shards"]],
                             [n for n, _ in pb["val_shards"]])
            self.assertNotEqual(pa, pb)
            self.assertEqual(pa["test_shards"], pb["test_shards"])

    def test_snrs_are_recorded_exactly(self) -> None:
        """Fractional SNRs are not truncated in the protocol."""
        with tempfile.TemporaryDirectory() as tmp:
            write_dataset(Path(tmp))
            args = T.parse_args(["--channel_dir", tmp, "--output_dir", "x"])
            _, val, test = T.split_shards(tmp)
            self.assertNotEqual(T.reference_protocol(args, [7.0], val, test),
                                T.reference_protocol(args, [7.5], val, test))


class EndToEnd(unittest.TestCase):
    """A tiny CPU training run through ``main``, then warm start and scoring."""

    COMMON = ["--epochs", "2", "--batches_per_epoch", "1", "--batch_size", "4",
              "--eval_every", "1", "--full_eval_every", "2", "--ckpt_every", "1",
              "--eval_snrs", "25", "--snr_base", "25", "--eval_samples", "4",
              "--wmmse_ref_iters", "1", "--seed", "0"]

    @classmethod
    def setUpClass(cls) -> None:
        """Train run ``a`` once on a 10-shard random dataset."""
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        (cls.tmp / "ch").mkdir()
        write_dataset(cls.tmp / "ch")
        cls.run_a = cls.tmp / "a"
        cls.main(["--output_dir", str(cls.run_a)])

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove the temp dir."""
        cls._tmp.cleanup()

    @classmethod
    def main(cls, extra: list[str]) -> str:
        """Run ``train_mlbf.main`` on the shared dataset; return its stdout."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.main(["--channel_dir", str(cls.tmp / "ch")] + cls.COMMON + extra)
        return out.getvalue()

    def test_train_writes_checkpoints_and_results(self) -> None:
        """Training leaves checkpoints, references and a finite final table."""
        for name in ("best_model.pt", "checkpoint_ep2.pt", "wmmse_references.json",
                     "final_results.json", "results.txt"):
            self.assertTrue((self.run_a / name).is_file(), name)
        ck = torch.load(self.run_a / "best_model.pt", weights_only=True)
        self.assertEqual(ck["config"]["d_max"], 4)
        refs = json.loads((self.run_a / "wmmse_references.json").read_text())
        self.assertEqual(ck["references"], refs)
        self.assertEqual(set(refs), {"protocol", "val", "test"})
        final = json.loads((self.run_a / "final_results.json").read_text())
        self.assertEqual(len(final), len(T.EVAL_CONFIGS))
        self.assertTrue(all(math.isfinite(v["mi"]) for v in final.values()))

    def test_resume_reuses_the_cached_references(self) -> None:
        """Warm start from the raw weights, reusing the cached references."""
        out = self.main(["--output_dir", str(self.tmp / "b"),
                         "--resume", str(self.run_a / "checkpoint_ep2.pt"),
                         "--ref_file", str(self.run_a / "wmmse_references.json")])
        self.assertIn("Loading references", out)
        self.assertNotIn("Computing rZF", out)
        self.assertTrue((self.tmp / "b" / "final_results.json").is_file())

    def test_eval_only_reproduces_the_final_test(self) -> None:
        """``--eval_only`` with EMA weights repeats the training's own final test."""
        out_dir = self.tmp / "eval_ema"
        out = self.main(["--output_dir", str(out_dir),
                         "--eval_only", str(self.run_a / "best_model.pt"),
                         "--ref_file", str(self.run_a / "wmmse_references.json"),
                         "--physics_mode", "cuda_parity_fastchol"])
        self.assertIn("--physics_mode: cuda_parity_fastchol -> fast", out)
        self.assertIn("[ema weights]", out)
        self.assertNotIn("Computing rZF", out)
        self.assertFalse((out_dir / "best_model.pt").exists())
        got = json.loads((out_dir / "eval_results.json").read_text())
        want = json.loads((self.run_a / "final_results.json").read_text())
        self.assertEqual(got.keys(), want.keys())
        for key in want:
            self.assertAlmostEqual(got[key]["mi"], want[key]["mi"], places=4, msg=key)

    def test_eval_only_raw_weights_differ_from_ema(self) -> None:
        """``--eval_weights raw`` scores the raw weights, which differ from EMA."""
        out_dir = self.tmp / "eval_raw"
        out = self.main(["--output_dir", str(out_dir),
                         "--eval_only", str(self.run_a / "best_model.pt"),
                         "--eval_weights", "raw"])
        self.assertIn("[raw weights]", out)
        self.assertIn("Computing rZF / WMMSE references on the test split", out)
        self.assertNotIn("on the val split", out)
        refs = json.loads((out_dir / "wmmse_references.json").read_text())
        self.assertEqual(set(refs), {"protocol", "test"})
        got = json.loads((out_dir / "eval_results.json").read_text())
        ema = json.loads((self.run_a / "final_results.json").read_text())
        self.assertTrue(any(abs(got[k]["mi"] - ema[k]["mi"]) > 1e-4 for k in ema))

        # A test-only reference file is not reused for training.
        out = self.main(["--output_dir", str(self.tmp / "c"), "--epochs", "1",
                         "--ref_file", str(out_dir / "wmmse_references.json")])
        self.assertIn("lacks a split; recomputing", out)

    def test_eval_only_errors(self) -> None:
        """Missing EMA weights, a missing file and ``--resume`` are refused."""
        ck = torch.load(self.run_a / "best_model.pt", weights_only=True)
        del ck["ema_state_dict"]
        no_ema = self.tmp / "no_ema.pt"
        torch.save(ck, no_ema)
        cases = ((["--eval_only", str(no_ema)], "--eval_weights raw"),
                 (["--eval_only", str(self.tmp / "missing.pt")], "no such file"),
                 (["--eval_only", str(no_ema), "--resume", str(no_ema)], "drop --resume"))
        for extra, msg in cases:
            with self.subTest(extra=extra), self.assertRaises(SystemExit) as ctx:
                self.main(["--output_dir", str(self.tmp / "err")] + extra)
            self.assertIn(msg, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
