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

"""Tests of ``tools/run_two_stage.sh`` with a fake training script: stages, stage markers, dry runs, QAT."""
import json
import os
import stat
import subprocess
import tempfile
import unittest
from typing import List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE = """#!/usr/bin/env bash
name=""; out=""
while [[ $# -gt 0 ]]; do case "$1" in --train.log_name) name="$2";; --train.output_dir) out="$2";; esac; shift; done
mkdir -p "$out/$name/checkpoints"; touch "$out/$name/checkpoints/latest_epoch.ckpt"; echo "TRAINED $name"
"""


class RunTwoStageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.py = os.path.join(self.dir, "fakepy")
        with open(self.py, "w") as fh:
            fh.write(FAKE)
        os.chmod(self.py, os.stat(self.py).st_mode | stat.S_IXUSR)
        self.out = os.path.join(self.dir, "out")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_script(self, *extra: str, data_root: str = "/x", check: bool = True) -> str:
        cmd: List[str] = ["bash", os.path.join(ROOT, "tools", "run_two_stage.sh"), "--data_root", data_root,
                          "--output_dir", self.out, "--python", self.py, *extra]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if check:
            self.assertEqual(res.returncode, 0, res.stderr)
        return res.stdout + res.stderr

    def test_two_stages_in_order_with_their_configs(self) -> None:
        out = self.run_script("--dry_run", "--stage1_epochs", "12", "--stage2_epochs", "30")
        lines = [ln for ln in out.splitlines() if ln.startswith("+ ")]
        self.assertEqual(len(lines), 2)
        self.assertIn("two_stage_stage1.json --train.log_name stage1", lines[0])
        self.assertIn("--train.epochs 12", lines[0])
        self.assertNotIn("pretrain_path", lines[0])
        self.assertIn("two_stage_stage2.json --train.log_name stage2", lines[1])
        self.assertIn(f"--model.pretrain_path {self.out}/stage1/checkpoints/latest_epoch.ckpt", lines[1])
        self.assertIn("--train.epochs 30", lines[1])

    def test_the_configs_hold_the_recipe(self) -> None:
        for name, epochs, lr in (("two_stage_stage1", 25, 3e-3), ("two_stage_stage2", 20, 8e-4)):
            with open(os.path.join(ROOT, "configs", "examples", name + ".json")) as fh:
                cfg = json.load(fh)
            self.assertEqual(cfg["train"]["random_freq_crop_pad_mode"], "type_aware")
            self.assertEqual(cfg["train"]["epochs"], epochs)
            self.assertAlmostEqual(cfg["sched"]["lr"], lr)
            self.assertEqual(cfg["train"]["data_version"], "uma_reduced")
            self.assertTrue(os.path.exists(os.path.join(ROOT, cfg["train"]["data_registry"])))

    def test_stage_2_only_needs_a_stage_1_checkpoint(self) -> None:
        res = self.run_script("--stages", "2", check=False)
        self.assertIn("--stage1_ckpt", res)
        out = self.run_script("--stages", "2", "--stage1_ckpt", "/p/s1.ckpt", "--dry_run")
        self.assertIn("--model.pretrain_path /p/s1.ckpt", out)
        self.assertNotIn("stage1_full_allocation", out)

    def test_finished_stage_is_skipped_and_smoke_run_is_not_a_finished_stage(self) -> None:
        self.assertIn("TRAINED stage1", self.run_script("--stages", "1", "--", "--train.epochs", "1"))
        self.assertIn("TRAINED stage1", self.run_script("--stages", "1"))    # full run after a smoke run: trained again
        self.assertNotIn("TRAINED", self.run_script("--stages", "1"))        # same call again: skipped

    def test_missing_checkpoint_trains_again(self) -> None:
        self.run_script("--stages", "1")
        os.remove(os.path.join(self.out, "stage1", "checkpoints", "latest_epoch.ckpt"))
        self.assertIn("TRAINED stage1", self.run_script("--stages", "1"))

    def test_other_data_root_trains_again(self) -> None:
        self.run_script("--stages", "1")
        self.assertIn("TRAINED stage1", self.run_script("--stages", "1", data_root="/y"))

    def test_dry_run_keeps_the_marker(self) -> None:
        self.run_script("--stages", "1")
        marker = os.path.join(self.out, "stage1", ".stage_done")
        before = open(marker).read()
        self.run_script("--stages", "1", "--dry_run", "--", "--train.epochs", "1")
        self.assertEqual(open(marker).read(), before)
        self.assertNotIn("TRAINED", self.run_script("--stages", "1"))

    def test_edited_registry_trains_again(self) -> None:
        reg = os.path.join(self.dir, "registry.json")
        with open(reg, "w") as fh:
            fh.write('{"v": {"train": []}}')
        self.run_script("--stages", "1", "--data_registry", reg)
        self.assertNotIn("TRAINED", self.run_script("--stages", "1", "--data_registry", reg))   # unchanged: skipped
        with open(reg, "w") as fh:
            fh.write('{"v": {"train": [{"path": "x"}]}}')
        self.assertIn("TRAINED stage1", self.run_script("--stages", "1", "--data_registry", reg))

    def test_registry_override_in_extra_arguments_is_hashed(self) -> None:
        reg = os.path.join(self.dir, "custom.json")
        with open(reg, "w") as fh:
            fh.write('{"v": {"train": []}}')
        self.run_script("--stages", "1", "--", "--train.data_registry", reg)
        self.assertNotIn("TRAINED", self.run_script("--stages", "1", "--", "--train.data_registry", reg))
        with open(reg, "w") as fh:
            fh.write('{"v": {"train": [{"path": "x"}]}}')
        self.assertIn("TRAINED stage1", self.run_script("--stages", "1", "--", "--train.data_registry", reg))

    def test_replaced_warm_start_checkpoint_trains_again(self) -> None:
        ckpt = os.path.join(self.dir, "s1.ckpt")
        with open(ckpt, "w") as fh:
            fh.write("weights a")
        stamp = os.stat(ckpt).st_mtime_ns
        self.run_script("--stages", "2", "--stage1_ckpt", ckpt)
        self.assertNotIn("TRAINED", self.run_script("--stages", "2", "--stage1_ckpt", ckpt))
        with open(ckpt, "w") as fh:
            fh.write("weights b")                       # same size, same time stamp: only the bytes differ
        os.utime(ckpt, ns=(stamp, stamp))
        self.assertIn("TRAINED stage2", self.run_script("--stages", "2", "--stage1_ckpt", ckpt))

    def test_pretrain_path_in_extra_arguments_is_rejected(self) -> None:
        res = self.run_script("--dry_run", "--", "--model.pretrain_path", "/other.ckpt", check=False)
        self.assertIn("--model.pretrain_path", res)
        self.assertNotIn("+ ", res)

    def test_qat_needs_stage_2(self) -> None:
        res = self.run_script("--stages", "1", "--qat", "--dry_run", check=False)
        self.assertIn("stage 2", res)
        self.assertNotIn("+ python", res)

    def test_qat_and_eval_use_type_aware(self) -> None:
        out = self.run_script("--qat", "--eval", "4,10,50,273", "--dry_run")
        self.assertIn("--train.log_name qat_type_aware", out)
        self.assertIn("--quant.calibration_pad_mode replicate", out)
        self.assertIn("REGISTRY=configs/examples/data_registry_uma_reduced.json PREFIX=synth_eval_a_", out)
        self.assertIn("tools/eval_modes.sh", out)
        self.assertEqual(out.count("--pad_mode type_aware"), 3)        # one per mode for the QAT bundle


if __name__ == "__main__":
    unittest.main()
