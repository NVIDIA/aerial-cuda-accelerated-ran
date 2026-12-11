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

"""Regression tests: a drop seed must never be stored in two shards.

Regenerating seeds 1..10000 at 2000 samples per shard into a directory that
already holds the 1000-per-shard run used to leave both sets behind, and the
by-shard split then put the same drops in train and in val/test.

    python -m unittest discover -s tests      # from ml_bf_training_framework/
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # these tests are CPU-only by design

import sys  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dataset_gen"))
sys.path.insert(0, str(ROOT / "training"))

from shard_names import conflicting_shards, planned_shards, shard_name  # noqa: E402
import train_mlbf  # noqa: E402


def write_shards(out_dir: Path, seed_start: int, num_seeds: int,
                 samples_per_file: int) -> None:
    """Tiny stand-in shards: the layout of generate_channels.py, 1x1 channels."""
    seed_end = seed_start + num_seeds - 1
    for lo in range(seed_start, seed_end + 1, samples_per_file):
        seeds = np.arange(lo, min(lo + samples_per_file - 1, seed_end) + 1)
        with h5py.File(out_dir / shard_name(int(seeds[0]), int(seeds[-1])), "w") as f:
            grp = f.create_group("H")
            for i in range(len(seeds)):
                grp.create_dataset(f"sample_{i:04d}", data=np.zeros((1, 1), np.complex64))
            f.create_dataset("seeds", data=seeds.astype(np.int64))


class GenerationConflicts(unittest.TestCase):
    """Generation refuses to leave a seed in two shards."""

    def test_rerun_with_other_shard_size_is_refused(self) -> None:
        """Regenerating with another shard size conflicts with every old shard."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_shards(out, 1, 10000, 1000)
            conflicts = conflicting_shards(out, 1, 10000, 2000)
            self.assertEqual(conflicts, sorted(p.name for p in out.glob("*.h5")))

    def test_identical_rerun_and_disjoint_range_are_allowed(self) -> None:
        """Rerunning the same plan or a disjoint seed range is allowed."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_shards(out, 1, 10000, 1000)
            self.assertEqual(conflicting_shards(out, 1, 10000, 1000), [])
            self.assertEqual(conflicting_shards(out, 10001, 5000, 2000), [])

    def test_partial_overlap_is_refused(self) -> None:
        """A shard overlapping the new range under another name conflicts."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_shards(out, 1, 3000, 1000)
            self.assertEqual(conflicting_shards(out, 2500, 1000, 1000),
                             ["channels_002001_003000.h5"])

    def test_planned_shards_cover_the_range_once(self) -> None:
        """Planned shard names cover each seed once."""
        self.assertEqual(planned_shards(1, 2500, 1000),
                         ["channels_000001_001000.h5", "channels_001001_002000.h5",
                          "channels_002001_002500.h5"])


class SplitIdentity(unittest.TestCase):
    """The train/val/test split refuses duplicated seeds."""

    def test_duplicate_seeds_are_refused(self) -> None:
        """Two shard sets with the same seeds stop the split."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_shards(out, 1, 10000, 1000)
            write_shards(out, 1, 10000, 2000)
            with self.assertRaises(SystemExit) as ctx:
                train_mlbf.split_shards(str(out))
            self.assertIn("more than one shard", str(ctx.exception))

    def test_clean_dataset_splits_disjointly(self) -> None:
        """A clean dataset splits 8/1/1 with disjoint seeds."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_shards(out, 1, 10000, 1000)
            splits = train_mlbf.split_shards(str(out))
            self.assertEqual([len(s) for s in splits], [8, 1, 1])
            seen: set[int] = set()
            for files in splits:
                for fpath in files:
                    with h5py.File(fpath, "r") as f:
                        seeds = set(f["seeds"][()].tolist())
                    self.assertFalse(seen & seeds)
                    seen |= seeds


if __name__ == "__main__":
    unittest.main()
