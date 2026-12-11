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

"""Tests that training and evaluation place a band on whole-PRB boundaries.

The CDM pilot phase repeats every PRB, so a band that starts inside a PRB sees a different phase
than the runtime does. Training draws the start in PRBs; ``eval_prb.band_start`` rounds down to a
PRB. Both must give a start that is a multiple of the DMRS sub-carriers per PRB.
"""
import os
import sys
import unittest
from types import SimpleNamespace
from typing import Dict, List

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval_prb import DMRS_SC_PER_PRB, band_start  # noqa: E402
from models.lightning_module import ChestLightningModule  # noqa: E402

F_DMRS = 1638        # DMRS sub-carriers of the full 273 PRB band
RATIO = 2            # full-grid sub-carriers per DMRS sub-carrier


def _fake_module(mode: str, batch_pad: bool = True, pad_mode: str = "replicate") -> SimpleNamespace:
    """The attributes the crop functions read, without building the network."""
    cfg = SimpleNamespace(
        random_freq_crop_align=DMRS_SC_PER_PRB, random_freq_crop_min_prb=1, random_freq_crop_max_prb=273,
        random_freq_crop_full_prob=0.0, random_freq_crop_dist="uniform", edge_ramp_tau=8.0,
        random_freq_crop_pad_mode=pad_mode, random_freq_crop_batch_pad=batch_pad,
        random_freq_crop_batch_pad_mode=mode, random_freq_crop_strat4_exact_k=None)
    mod = SimpleNamespace(train_cfg=cfg, _strat_ctr=0, _freq_align=lambda: 64)
    mod._sample_width = lambda lo, hi: ChestLightningModule._sample_width(mod, lo, hi)
    return mod


def _batch(batch_size: int) -> Dict[str, torch.Tensor]:
    """Random input and target of the full band."""
    return {"clean_input": torch.randn(batch_size, F_DMRS, 4, 2),
            "H_gt": torch.randn(batch_size, 4, 2, F_DMRS * RATIO)}


def _starts_and_widths(mask: torch.Tensor) -> List[tuple]:
    """(first allocated DMRS sub-carrier, number of allocated sub-carriers) of every sample."""
    out = []
    for row in mask:
        idx = torch.nonzero(row > 0.5).flatten()
        # the allocated sub-carriers are one contiguous run
        assert int(idx[-1] - idx[0]) + 1 == idx.numel()
        out.append((int(idx[0]), int(idx.numel())))
    return out


class TrainingPlacementTest(unittest.TestCase):
    """The band start of a training sample is a multiple of the DMRS sub-carriers per PRB."""

    def _check(self, mod: SimpleNamespace, calls: int, fn: str) -> None:
        torch.manual_seed(0)
        starts = set()
        for _ in range(calls):
            batch = _batch(16)
            func = getattr(ChestLightningModule, fn)
            out = func(mod, batch["clean_input"], batch)
            ls_new, new_batch = out[0], out[1]
            for start, width in _starts_and_widths(mod._prb_freq_mask):
                self.assertEqual(start % DMRS_SC_PER_PRB, 0, f"start {start} is inside a PRB")
                self.assertEqual(width % DMRS_SC_PER_PRB, 0, f"width {width} is not a whole number of PRB")
                starts.add(start)
            # the target is zero outside the band
            outside = (mod._prb_freq_mask < 0.5).repeat_interleave(RATIO, dim=1)
            self.assertEqual(float(new_batch["H_gt"].abs().permute(0, 3, 1, 2)[outside].sum()), 0.0)
            self.assertEqual(ls_new.shape[1], mod._prb_freq_mask.shape[1])
        # the start moves (it is a draw, not the centred position)
        self.assertGreater(len(starts), 1)

    def test_batch_pad_modes(self) -> None:
        """strat4, strat4_exact, deployh_re and batchmax place bands on whole PRBs."""
        for mode in ("strat4", "strat4_exact", "deployh_re", "batchmax"):
            for pad_mode in ("replicate", "reflect"):
                with self.subTest(mode=mode, pad_mode=pad_mode):
                    self._check(_fake_module(mode, True, pad_mode), 8, "_persample_batchpad_crop")

    def test_fixed_pad_mode(self) -> None:
        """The full-band fixed-pad mode places bands on whole PRBs."""
        self._check(_fake_module("batchmax", batch_pad=False), 4, "_persample_fixed_pad_crop")


class EvaluationPlacementTest(unittest.TestCase):
    """``eval_prb.band_start`` agrees with the training placement for every width and grid."""

    def test_start_is_whole_prb(self) -> None:
        """The start is a multiple of one PRB for every allocation of every deployed grid."""
        for grid in (192, 256, 384, 768, 1664):
            for prb in range(1, grid // DMRS_SC_PER_PRB + 1):
                start = band_start(grid, prb * DMRS_SC_PER_PRB)
                self.assertEqual(start % DMRS_SC_PER_PRB, 0, (grid, prb, start))
                self.assertGreaterEqual(start, 0)
                self.assertLessEqual(start + prb * DMRS_SC_PER_PRB, grid)

    def test_centred_start_would_break_the_rule(self) -> None:
        """An exactly centred start is inside a PRB for an odd number of PRBs (what the rule avoids)."""
        grid, prb = 192, 5
        self.assertNotEqual(((grid - prb * DMRS_SC_PER_PRB) // 2) % DMRS_SC_PER_PRB, 0)
        self.assertEqual(band_start(grid, prb * DMRS_SC_PER_PRB) % DMRS_SC_PER_PRB, 0)


if __name__ == "__main__":
    unittest.main()
