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

"""Tests of the band-edge padding modes (models/pad.py): crop, evaluation, dataset flag, configuration, QAT calibration.

The default (``replicate``) must stay bit-identical to the crop code that predates the pad modes; the
``LegacyCrop`` helpers below are a verbatim copy of that code and serve as the reference.
"""
import json
import math
import os
import sys
import tempfile
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, Callable, Optional, Sequence, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import ModelConfig, TrainConfig, save_all_configs, update_dataclass_from_dict  # noqa: E402
from dataset.offline_dataset import OfflineDmrsDataset  # noqa: E402
from eval_prb import pad_band  # noqa: E402
from models.lightning_module import ChestLightningModule, reliability_ramp  # noqa: E402
from models.pad import (PAD_MODES, cdm_mask_from_flag, check_pad_config, edge_pair_src_index,  # noqa: E402
                        normalize_pad_mode, pad_row)

F_DMRS, RATIO, ALIGN = 1638, 2, 6


def _module(pad_mode: str, mode: str = "strat4_exact", batch_pad: bool = True, **extra: Any) -> SimpleNamespace:
    """Stand-in for the module with the attributes the crop methods read."""
    cfg = SimpleNamespace(
        random_freq_crop_align=ALIGN, random_freq_crop_min_prb=1, random_freq_crop_max_prb=273,
        random_freq_crop_full_prob=0.0, random_freq_crop_dist="uniform", edge_ramp_tau=8.0,
        random_freq_crop_pad_mode=pad_mode, random_freq_crop_batch_pad=batch_pad,
        random_freq_crop_batch_pad_mode=mode, random_freq_crop_strat4_exact_k=None)
    for k, v in extra.items():
        setattr(cfg, k, v)
    ns = SimpleNamespace(train_cfg=cfg, _strat_ctr=0, _freq_align=lambda: 64)
    ns._sample_width = lambda lo, hi: ChestLightningModule._sample_width(ns, lo, hi)
    return ns


def _batch(n: int = 12, coded: bool = False, flag: Optional[torch.Tensor] = None) -> dict:
    """Batch; with ``coded`` the LS value of DMRS row f is f (so a crop shows which source row it copied)."""
    if coded:
        ls = torch.arange(F_DMRS, dtype=torch.float32).view(1, F_DMRS, 1, 1).expand(n, F_DMRS, 4, 2).contiguous()
    else:
        ls = torch.randn(n, F_DMRS, 4, 2, generator=torch.Generator().manual_seed(1))
    gt = torch.randn(n, 4, 2, F_DMRS * RATIO, generator=torch.Generator().manual_seed(2))
    b = {"clean_input": ls, "H_gt": gt}
    if flag is not None:
        b["cdm_flag"] = flag
    return b


def _run(crop: Callable[..., Any], pad_mode: str, seed: int, flag: Optional[torch.Tensor] = None,
         coded: bool = False, n: int = 12, **kw: Any) -> Tuple[SimpleNamespace, Any]:
    torch.manual_seed(seed)
    mod = _module(pad_mode, **kw)
    b = _batch(n, coded, flag)
    out = crop(mod, b["clean_input"], b)
    return mod, out


def _legacy_fixed(self: Any, ls_input: torch.Tensor, batch: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """The full-grid crop before the pad modes existed (replicate only)."""
    cfg = self.train_cfg
    dev = ls_input.device
    B, F_dmrs = ls_input.shape[0], ls_input.shape[1]
    align = int(cfg.random_freq_crop_align)
    n_prb_total = F_dmrs // align
    gt = batch["H_gt"]
    ratio = gt.shape[3] // F_dmrs
    prb_lo = max(1, int(cfg.random_freq_crop_min_prb or 1))
    prb_hi = min(n_prb_total, int(cfg.random_freq_crop_max_prb or n_prb_total))
    tau = float(cfg.edge_ramp_tau)
    ls_new = torch.empty_like(ls_input)
    gt_new = torch.zeros_like(gt)
    pos = torch.arange(F_dmrs, device=dev, dtype=torch.float32)
    mask = torch.zeros(B, F_dmrs)
    for i in range(B):
        prb = max(prb_lo, min(prb_hi, int(torch.randint(prb_lo, prb_hi + 1, (1,)).item())))
        Fc = prb * align
        max_start = n_prb_total - prb
        sp = int(torch.randint(0, max_start + 1, (1,)).item()) if max_start > 0 else 0
        sd = sp * align; sf = sd * ratio; Fcf = Fc * ratio
        band = ls_input[i, sd:sd + Fc]
        ls_new[i, sd:sd + Fc] = band
        ls_new[i, :sd] = band[0:1]
        ls_new[i, sd + Fc:] = band[-1:]
        gt_new[i, :, :, sf:sf + Fcf] = gt[i, :, :, sf:sf + Fcf]
        mask[i, sd:sd + Fc] = 1.0
        reliability_ramp(pos, float(sd), float(sd + Fc - 1), tau)
    return ls_new, gt_new, mask


def _legacy_batchpad(ls_input: torch.Tensor, widths: Sequence[int], align: int, Fb: int, ratio: int,
                     pad_mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """The per-batch-grid placement before the pad modes existed (replicate / reflect)."""
    B, F_dmrs = ls_input.shape[0], ls_input.shape[1]
    n_prb_total, n_prb_grid = F_dmrs // align, Fb // align
    ls_new = torch.empty(B, Fb, *ls_input.shape[2:], dtype=ls_input.dtype)
    mask = torch.zeros(B, Fb)
    for i in range(B):
        prb = widths[i]; Fc = prb * align
        mso = n_prb_total - prb
        sdo = (int(torch.randint(0, mso + 1, ()).item()) if mso > 0 else 0) * align
        band = ls_input[i, sdo:sdo + Fc]
        msn = n_prb_grid - prb
        sdn = (int(torch.randint(0, msn + 1, ()).item()) if msn > 0 else 0) * align
        ls_new[i, sdn:sdn + Fc] = band
        Lb = int(Fc)
        if pad_mode == "reflect" and Lb > 1:
            period = 2 * (Lb - 1)
            if sdn > 0:
                r = torch.arange(sdn, 0, -1) % period
                ls_new[i, :sdn] = band[torch.where(r <= Lb - 1, r, period - r)]
            rp = Fb - (sdn + Lb)
            if rp > 0:
                r = torch.arange(1, rp + 1) % period
                ls_new[i, sdn + Lb:] = band[(Lb - 1) - torch.where(r <= Lb - 1, r, period - r)]
        else:
            ls_new[i, :sdn] = band[0:1]; ls_new[i, sdn + Fc:] = band[-1:]
        mask[i, sdn:sdn + Fc] = 1.0
    return ls_new, mask


class PadPrimitivesTest(unittest.TestCase):
    def test_edge_pair_index(self) -> None:
        idx = edge_pair_src_index(6, 4, 16)
        self.assertEqual(idx.tolist(), [0, 1, 0, 1, 0, 1, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5])
        with self.assertRaises(ValueError):
            edge_pair_src_index(6, 3, 16)          # odd start
        with self.assertRaises(ValueError):
            edge_pair_src_index(5, 4, 16)          # odd width

    def test_edge_pair_index_cached(self) -> None:
        # the index is built once per (width, start, grid, device) and reused on the per-batch path
        self.assertIs(edge_pair_src_index(6, 4, 16), edge_pair_src_index(6, 4, 16))
        self.assertIsNot(edge_pair_src_index(6, 4, 16), edge_pair_src_index(6, 6, 16))

    def test_cdm_mask(self) -> None:
        self.assertEqual(cdm_mask_from_flag(None, 3).tolist(), [False] * 3)
        self.assertEqual(cdm_mask_from_flag(torch.tensor([0.0, 1.0]), 2).tolist(), [False, True])
        self.assertEqual(cdm_mask_from_flag(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), 2).tolist(), [False, True])

    def test_pad_row_modes(self) -> None:
        band = torch.arange(1.0, 7.0).view(6, 1)
        rep = torch.empty(18, 1); pad_row(rep, band, 6, "replicate")
        self.assertEqual(rep[:6].flatten().tolist(), [1.0] * 6)
        self.assertEqual(rep[12:].flatten().tolist(), [6.0] * 6)
        ep = torch.empty(18, 1); pad_row(ep, band, 6, "edge_pair")
        self.assertEqual(ep[:6].flatten().tolist(), [1.0, 2.0] * 3)
        self.assertEqual(ep[12:].flatten().tolist(), [5.0, 6.0] * 3)
        ta = torch.empty(18, 1); pad_row(ta, band, 6, "type_aware", is_cdm=False)
        self.assertTrue(torch.equal(ta, rep))
        pad_row(ta, band, 6, "type_aware", is_cdm=True)
        self.assertTrue(torch.equal(ta, ep))

    def test_old_name_is_type_aware(self) -> None:
        self.assertEqual(normalize_pad_mode("edge_pair_cdm"), "type_aware")
        band = torch.randn(6, 1)
        a, b = torch.zeros(18, 1), torch.zeros(18, 1)
        pad_row(a, band, 6, "edge_pair_cdm", is_cdm=True)
        pad_row(b, band, 6, "type_aware", is_cdm=True)
        self.assertTrue(torch.equal(a, b))

    def test_check_pad_config(self) -> None:
        for mode in PAD_MODES:
            self.assertEqual(check_pad_config(mode, 6), mode)
        self.assertEqual(check_pad_config("edge_pair_cdm", 6), "type_aware")
        self.assertEqual(check_pad_config("replicate", 3), "replicate")     # replicate / reflect do not care
        for mode in ("edge_pair", "type_aware", "edge_pair_cdm"):
            with self.assertRaisesRegex(ValueError, "even"):
                check_pad_config(mode, 3)
        with self.assertRaisesRegex(ValueError, "must be one of"):
            check_pad_config("bogus", 6)


class EvalPadBandTest(unittest.TestCase):
    def test_pad_band_matches_pad_row(self) -> None:
        band = torch.randn(4, 12, 1, 2, 1)
        rows = torch.tensor([True, False, True, False])
        for mode in ("replicate", "reflect", "edge_pair", "type_aware"):
            out = pad_band(band, 6, 30, mode, rows)
            for i in range(4):
                ref = torch.empty(30, 1, 2, 1)
                pad_row(ref, band[i], 6, mode, bool(rows[i]))
                self.assertTrue(torch.equal(out[i], ref), mode)

    def test_type_aware_without_flag_is_replicate(self) -> None:
        band = torch.randn(3, 12, 1, 2, 1)
        self.assertTrue(torch.equal(pad_band(band, 6, 30, "type_aware"), pad_band(band, 6, 30, "replicate")))

    def test_alias_and_odd_start(self) -> None:
        band = torch.randn(2, 12, 1, 2, 1)
        self.assertTrue(torch.equal(pad_band(band, 6, 30, "edge_pair_cdm", torch.tensor([True, True])),
                                    pad_band(band, 6, 30, "edge_pair")))
        with self.assertRaises(ValueError):
            pad_band(band, 5, 30, "edge_pair")


class CropTest(unittest.TestCase):
    """The training / validation crops (both the per-batch-grid and the full-grid one)."""

    def test_default_is_bit_identical_to_the_old_crop(self) -> None:
        for pad in ("replicate", "reflect"):
            torch.manual_seed(5)
            mod = _module(pad)
            b = _batch()
            ls, _, fb = ChestLightningModule._persample_batchpad_crop(mod, b["clean_input"], b)
            # replay: the sampler draws the 12 widths of bucket 0 (k = 0.4, widths 1..32), then the placements
            torch.manual_seed(5)
            widths = [(32 if float(torch.rand(()).item()) < 0.4 else int(torch.randint(1, 33, ()).item()))
                      for _ in range(12)]
            self.assertEqual(widths, [int(v) for v in mod._prb_width])
            ref, ref_mask = _legacy_batchpad(b["clean_input"], widths, ALIGN, 192, RATIO, pad)
            self.assertEqual(fb, 192)
            self.assertTrue(torch.equal(ls, ref), pad)
            self.assertTrue(torch.equal(mod._prb_freq_mask, ref_mask), pad)

    def test_default_fixed_crop_is_bit_identical_to_the_old_crop(self) -> None:
        torch.manual_seed(9)
        mod = _module("replicate", batch_pad=False)
        b = _batch()
        ls, bt = ChestLightningModule._persample_fixed_pad_crop(mod, b["clean_input"], b)
        torch.manual_seed(9)
        ref_ls, ref_gt, ref_mask = _legacy_fixed(mod, b["clean_input"], b)
        self.assertTrue(torch.equal(ls, ref_ls))
        self.assertTrue(torch.equal(bt["H_gt"], ref_gt))
        self.assertTrue(torch.equal(mod._prb_freq_mask, ref_mask))

    def test_padding_follows_the_edge_pair_index_formula(self) -> None:
        """Every output row equals the source row the formula names, in all four buckets and in the full-grid crop."""
        flag = (torch.arange(12) % 2).float()
        for pad in ("edge_pair", "type_aware"):
            for batch_pad in (True, False):
                mod = _module(pad, batch_pad=batch_pad)
                for bucket in range(4):
                    mod._strat_ctr = bucket
                    torch.manual_seed(100 + bucket)
                    b = _batch(12, coded=True, flag=flag)
                    if batch_pad:
                        ls, _, fb = ChestLightningModule._persample_batchpad_crop(mod, b["clean_input"], b)
                    else:
                        ls, _ = ChestLightningModule._persample_fixed_pad_crop(mod, b["clean_input"], b)
                        fb = F_DMRS
                    mask = mod._prb_freq_mask
                    for i in range(12):
                        inband = mask[i].nonzero().flatten()
                        start, L = int(inband[0]), len(inband)
                        self.assertEqual(start % 2, 0)
                        self.assertEqual(L % 2, 0)
                        src_off = int(ls[i, start, 0, 0])                    # coded value = source row of the band start
                        idx = edge_pair_src_index(L, start, fb)
                        is_edge_pair = pad == "edge_pair" or bool(flag[i])
                        if is_edge_pair:
                            expect = (src_off + idx).float()
                        else:
                            expect = (src_off + (torch.arange(fb) - start).clamp(0, L - 1)).float()
                        self.assertTrue(torch.equal(ls[i, :, 0, 0], expect), (pad, batch_pad, bucket, i))
                        # the +1/-1 phase: a padded row copies a band row of the same parity (edge-pair only)
                        if is_edge_pair:
                            pad_rows = torch.cat([torch.arange(0, start), torch.arange(start + L, fb)])
                            src = ls[i, pad_rows, 0, 0].long() - src_off + start
                            self.assertTrue(torch.equal((src % 2), (pad_rows % 2)))

    def test_type_aware_is_edge_pair_on_cdm_and_replicate_elsewhere(self) -> None:
        """Same random draws: the band is identical for every mode, only the padding differs."""
        flag = (torch.arange(16) % 2).float()
        outs = {}
        for pm in ("replicate", "edge_pair", "type_aware"):
            mod, (ls, _, fb) = _run(ChestLightningModule._persample_batchpad_crop, pm, 7, flag=flag, n=16)
            outs[pm] = (ls, mod._prb_freq_mask.bool())
        mask = outs["replicate"][1]
        for pm in ("edge_pair", "type_aware"):
            self.assertTrue(torch.equal(outs[pm][1], mask))
            self.assertTrue(torch.equal(outs[pm][0][mask], outs["replicate"][0][mask]))
        self.assertFalse(torch.equal(outs["edge_pair"][0], outs["replicate"][0]))
        self.assertTrue(torch.equal(outs["type_aware"][0][1::2], outs["edge_pair"][0][1::2]))
        self.assertTrue(torch.equal(outs["type_aware"][0][0::2], outs["replicate"][0][0::2]))

    def test_type_aware_without_flag_is_replicate(self) -> None:
        _, (a, _, _) = _run(ChestLightningModule._persample_batchpad_crop, "type_aware", 3)
        _, (b, _, _) = _run(ChestLightningModule._persample_batchpad_crop, "replicate", 3)
        self.assertTrue(torch.equal(a, b))

    def test_strat4_cycle_and_b0_dist(self) -> None:
        # default cycle 0, 1, 2, 3; a custom cycle visits the grids in its own order
        grids = []
        mod = _module("replicate", random_freq_crop_strat4_cycle=(0, 3, 0, 1))
        for _ in range(4):
            b = _batch(4)
            _, _, fb = ChestLightningModule._persample_batchpad_crop(mod, b["clean_input"], b)
            grids.append(fb)
        self.assertEqual(grids, [192, 1664, 192, 384])
        # plain strat4 ignores the cycle and the b0 law
        mod = _module("replicate", mode="strat4", random_freq_crop_strat4_cycle=(3, 3))
        b = _batch(4)
        _, _, fb = ChestLightningModule._persample_batchpad_crop(mod, b["clean_input"], b)
        self.assertEqual(fb, 192)
        # log-uniform widths of bucket 0 are in range and favour narrow bands
        mod = _module("replicate", random_freq_crop_strat4_b0_dist="log_uniform",
                      random_freq_crop_strat4_exact_k=(0.0, 0.0, 0.0, 0.0))
        torch.manual_seed(0)
        ws = []
        for _ in range(8):
            mod._strat_ctr = 0
            b = _batch(64)
            ChestLightningModule._persample_batchpad_crop(mod, b["clean_input"], b)
            ws += [int(v) for v in mod._prb_width]
        self.assertTrue(1 <= min(ws) and max(ws) <= 32)
        self.assertLess(sum(w <= 8 for w in ws) / len(ws), 0.9)
        self.assertGreater(sum(w <= 8 for w in ws) / len(ws), 0.55)       # log-uniform: ln(9)/ln(33) = 0.63

    def test_strat4_b0_dist_rejects_unknown_names(self) -> None:
        mod = _module("replicate", random_freq_crop_strat4_b0_dist="loguniform")
        b = _batch(4)
        with self.assertRaisesRegex(ValueError, "random_freq_crop_strat4_b0_dist"):
            ChestLightningModule._persample_batchpad_crop(mod, b["clean_input"], b)

    def test_strat4_cycle_rejects_unknown_buckets(self) -> None:
        for cyc in ((0, 4), (-1, 0)):
            mod = _module("replicate", random_freq_crop_strat4_cycle=cyc)
            b = _batch(4)
            with self.assertRaisesRegex(ValueError, "random_freq_crop_strat4_cycle"):
                ChestLightningModule._persample_batchpad_crop(mod, b["clean_input"], b)


class ConfigTest(unittest.TestCase):
    def _module(self, **fields: Any) -> ChestLightningModule:
        tc = TrainConfig()
        for k, v in fields.items():
            setattr(tc, k, v)
        return ChestLightningModule(asdict(ModelConfig()), asdict(tc), {}, {}, logger=None)

    def test_alias_is_normalised(self) -> None:
        self.assertEqual(self._module(random_freq_crop_pad_mode="edge_pair_cdm").train_cfg.random_freq_crop_pad_mode,
                         "type_aware")

    def test_invalid_rejected_with_a_clear_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "random_freq_crop_pad_mode"):
            self._module(random_freq_crop_pad_mode="bogus")
        with self.assertRaisesRegex(ValueError, "even DMRS row"):
            self._module(random_freq_crop_pad_mode="type_aware", random_freq_crop_align=3)

    def test_default_is_replicate(self) -> None:
        self.assertEqual(TrainConfig().random_freq_crop_pad_mode, "replicate")
        self.assertEqual(self._module().train_cfg.random_freq_crop_pad_mode, "replicate")

    def test_json_round_trip(self) -> None:
        tc = TrainConfig()
        with tempfile.TemporaryDirectory() as d:
            update_dataclass_from_dict(tc, {"random_freq_crop_pad_mode": "type_aware",
                                            "random_freq_crop_strat4_cycle": [0, 3, 0, 1, 3, 0, 3, 2]}, "train")
            save_all_configs(d, train=tc)
            saved = json.load(open(os.path.join(d, "config_full.json")))["train"]
            tc2 = TrainConfig()
            update_dataclass_from_dict(tc2, saved, "train")
        self.assertEqual(tc2.random_freq_crop_pad_mode, "type_aware")
        self.assertEqual(list(tc2.random_freq_crop_strat4_cycle), [0, 3, 0, 1, 3, 0, 3, 2])
        self.assertEqual(asdict(tc2).keys(), asdict(tc).keys())

    def test_example_configs_parse(self) -> None:
        root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "examples")
        for name in sorted(os.listdir(root)):
            if not name.endswith(".json") or name.startswith("data_registry"):
                continue
            cfg = json.load(open(os.path.join(root, name)))
            tc = TrainConfig()
            unknown = update_dataclass_from_dict(tc, cfg.get("train", {}), "train")
            self.assertEqual(unknown, [], name)
            check_pad_config(tc.random_freq_crop_pad_mode, tc.random_freq_crop_align)


class DatasetFlagTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import subprocess
        cls.tmp = tempfile.TemporaryDirectory()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        subprocess.run([sys.executable, os.path.join(root, "tools", "make_example_dataset.py"), "--out", cls.tmp.name,
                        "--n", "4"], check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_cdm_flag_follows_the_entry_mode(self) -> None:
        for mode, expect in (("simo", 0.0), ("fdm", 0.0), ("cdm", 1.0)):
            ds = OfflineDmrsDataset(self.tmp.name, mode, seed=1, shuffle=False)
            batch = OfflineDmrsDataset.collate_fn([ds[i] for i in range(min(4, len(ds)))])
            self.assertEqual(batch["cdm_flag"].dtype, torch.float32)
            self.assertEqual(batch["cdm_flag"].tolist(), [expect] * batch["cdm_flag"].numel(), mode)
            self.assertEqual(cdm_mask_from_flag(batch["cdm_flag"], batch["cdm_flag"].numel()).tolist(),
                             [expect == 1.0] * batch["cdm_flag"].numel())

    def test_shard_flag_is_not_used(self) -> None:
        """The flag comes from the mode even if the shard's own optional cdm_flag array says otherwise."""
        import numpy as np
        d = tempfile.mkdtemp()
        man = json.load(open(os.path.join(self.tmp.name, "manifest.json")))
        for name in man["completed_shards"]:
            z = dict(np.load(os.path.join(self.tmp.name, name)))
            if "cdm_flag" in z:
                z["cdm_flag"] = 1 - z["cdm_flag"]
            np.savez(os.path.join(d, name), **z)
        json.dump(man, open(os.path.join(d, "manifest.json"), "w"))
        for mode, expect in (("simo", 0.0), ("cdm", 1.0)):
            ds = OfflineDmrsDataset(d, mode, seed=1, shuffle=False)
            self.assertEqual(float(ds[0]["cdm_flag"]), expect)


class CalibrationPadTest(unittest.TestCase):
    def test_pad_mode_override_is_applied_and_restored(self) -> None:
        from quant import qat as Q
        seen = []

        class Fake:
            device = "cpu"

            def __init__(self) -> None:
                self.train_cfg = SimpleNamespace(random_freq_crop_pad_mode="type_aware", random_freq_crop_align=6)
                self._prb_freq_mask = None

            def eval(self) -> None:
                pass

            def _common_step(self, batch: dict, index: int) -> Tuple[torch.Tensor, None, None, int]:
                seen.append(self.train_cfg.random_freq_crop_pad_mode)
                return torch.zeros(2, 8, 64, 1), None, None, 2

        fake = Fake()
        Q.build_calibration_batches(fake, [{"x": torch.zeros(1)}] * 2, 2, "replicate")
        self.assertEqual(seen, ["replicate", "replicate"])
        self.assertEqual(fake.train_cfg.random_freq_crop_pad_mode, "type_aware")
        seen.clear()
        Q.build_calibration_batches(fake, [{"x": torch.zeros(1)}], 1)                    # None: follow the training mode
        self.assertEqual(seen, ["type_aware"])
        with self.assertRaises(ValueError):
            Q.build_calibration_batches(fake, [{"x": torch.zeros(1)}], 1, "bogus")
        self.assertEqual(fake.train_cfg.random_freq_crop_pad_mode, "type_aware")


if __name__ == "__main__":
    unittest.main()
