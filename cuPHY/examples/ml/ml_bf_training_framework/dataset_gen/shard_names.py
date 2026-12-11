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

"""Shard naming for the channel dataset, kept free of Sionna so it can be tested.

A shard ``channels_<first>_<last>.h5`` holds the drops of seeds ``first..last``.
"""

import re
from pathlib import Path
from typing import Optional

SHARD_RE = re.compile(r"^channels_(\d+)_(\d+)\.h5$")


def shard_name(first_seed: int, last_seed: int) -> str:
    """File name of the shard holding seeds ``first_seed..last_seed``.

    Args:
        first_seed: First drop seed stored in the shard.
        last_seed: Last drop seed stored in the shard.

    Returns:
        The file name, ``channels_<first>_<last>.h5`` with 6-digit seeds.
    """
    return f"channels_{first_seed:06d}_{last_seed:06d}.h5"


def shard_seed_range(name: str) -> Optional[tuple[int, int]]:
    """Seed range encoded in a shard file name.

    Args:
        name: A file name (not a path), e.g. ``channels_000001_001000.h5``.

    Returns:
        ``(first, last)`` seed of the shard, or None if ``name`` is not a
        shard file name.
    """
    m = SHARD_RE.match(name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def planned_shards(seed_start: int, num_seeds: int, samples_per_file: int) -> list[str]:
    """Shard names a generation run writes, in order.

    Args:
        seed_start: First drop seed of the run.
        num_seeds: Number of consecutive seeds the run generates.
        samples_per_file: Drops per shard; the last shard may hold fewer.

    Returns:
        The file names of the run's shards, covering each seed exactly once.
    """
    seed_end = seed_start + num_seeds - 1
    return [shard_name(lo, min(lo + samples_per_file - 1, seed_end))
            for lo in range(seed_start, seed_end + 1, samples_per_file)]


def conflicting_shards(output_dir: Path, seed_start: int, num_seeds: int,
                       samples_per_file: int) -> list[str]:
    """Existing shards that hold some of the planned seeds under another name.

    A run overwrites only the shards whose names it plans. Any other shard
    covering one of its seeds would survive next to the new one, so the same
    drop would sit in two files, and possibly in two splits.

    Args:
        output_dir: Directory the run writes into.
        seed_start: First drop seed of the run.
        num_seeds: Number of consecutive seeds the run generates.
        samples_per_file: Drops per shard of the run.

    Returns:
        Sorted names of the conflicting ``channels_*.h5`` files in
        ``output_dir``; ones whose names encode no seed range count as
        conflicts. Empty if the run can proceed.
    """
    planned = set(planned_shards(seed_start, num_seeds, samples_per_file))
    seed_end = seed_start + num_seeds - 1
    conflicts = []
    for path in sorted(Path(output_dir).glob("channels_*.h5")):
        rng = shard_seed_range(path.name)
        if path.name in planned:
            continue
        if rng is None or (rng[0] <= seed_end and rng[1] >= seed_start):
            conflicts.append(path.name)
    return conflicts
