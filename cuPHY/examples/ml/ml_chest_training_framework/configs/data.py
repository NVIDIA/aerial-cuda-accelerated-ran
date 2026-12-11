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

"""Data registry.

Every data version maps the train / val / test splits to one or more dataset entries
(``dataset/offline_dataset.py``). An entry holds the keyword arguments of ``OfflineDmrsDataset``:
the clean-channel source ``path`` (relative to the data root), the DMRS ``mode``
(``simo`` / ``fdm`` / ``cdm``), the ``seed`` of its noise / SNR / order draws, and options such
as ``sample_range`` (which samples of the source this split uses) and ``snr_db``. A list of
entries is mixed with an equal share of every batch per entry; listing an entry twice doubles its
share. See docs/DATA.md.

The root is ``train.data_root`` if set, else ``$ML_CHEST_DATA_ROOT``, else ``./data``.

Your own data versions go in a JSON file (``--data_registry`` / ``train.data_registry`` /
``$ML_CHEST_DATA_REGISTRY``) with the same structure, so the framework source never needs editing;
see ``load_registry_file`` and ``configs/examples/data_registry_example.json``.
"""
import copy
import json
import os
from typing import Any, Dict, Optional


def entry(path: str, mode: str, seed: int, **kw: Any) -> Dict[str, Any]:
    """One dataset instance: LS built at load time from the clean channels in ``path``.

    Use ``**FIXED`` for val / test (fixed order and noise every run).

    Args:
        path: clean-channel directory written by ``tools/generate_dataset.py``.
        mode: ``"simo"``, ``"fdm"`` or ``"cdm"``.
        seed: seed of every SNR / noise / order draw of this instance.
        **kw: other ``OfflineDmrsDataset`` arguments (``sample_range``, ``snr_db``, ``layers``,
            ``shuffle``, ``resample``, ...).

    Returns:
        Registry entry: the keyword arguments of ``OfflineDmrsDataset`` (``path``, ``mode``,
        ``seed`` as int, plus ``kw``).
    """
    return dict(path=path, mode=mode, seed=int(seed), **kw)


FIXED = dict(shuffle=False, resample=False)
MODES3 = ("simo", "cdm", "fdm")

# tools/generate_dataset.py writes 1,280,000 samples by default
_TRAIN, _VAL, _TEST = (0, 1_250_000), (1_250_000, 1_265_000), (1_265_000, 1_280_000)

DATA_VERSIONS = {
    # <root>/uma: default generator output (TR 38.901 UMa). Train SIMO + CDM + FDM (1:1:1 per batch),
    # validate on SIMO, test all three modes; disjoint sample ranges.
    "uma": {
        "train": [entry("uma", m, 101 + j, sample_range=_TRAIN) for j, m in enumerate(MODES3)],
        "val": [entry("uma", "simo", 201, sample_range=_VAL, **FIXED)],
        "test": [entry("uma", m, 301 + j, sample_range=_TEST, **FIXED) for j, m in enumerate(MODES3)],
    },
    # <root>/example: tools/make_example_dataset.py (64 synthetic channels; pipeline demo only)
    "example": {
        "train": [entry("example", m, 111 + j, sample_range=(0, 48)) for j, m in enumerate(MODES3)],
        "val": [entry("example", "simo", 211, sample_range=(48, 56), **FIXED)],
        "test": [entry("example", m, 311 + j, sample_range=(56, 64), **FIXED) for j, m in enumerate(MODES3)],
    },
}


def data_root(root: Optional[str] = None) -> str:
    return root or os.environ.get("ML_CHEST_DATA_ROOT") or "data"


SPLITS = ("train", "val", "test")


def load_registry_file(path: str) -> Dict[str, Dict[str, Any]]:
    """Read and validate a JSON file of data versions.

    The file maps a version name to its splits, each split being one entry or a list of entries, and
    an entry holds the keyword arguments of ``OfflineDmrsDataset`` (``path``, ``mode``, ``seed`` and
    optionally ``sample_range``, ``snr_db``, ...)::

        {"my_data": {"train": [{"path": "mine", "mode": "simo", "seed": 1, "sample_range": [0, 9000]}],
                     "val":   [{"path": "mine", "mode": "simo", "seed": 2, "sample_range": [9000, 9500],
                                "shuffle": false, "resample": false}]}}

    Args:
        path: JSON file.

    Returns:
        ``{version: {split: entry or list of entries}}``, in the layout of ``DATA_VERSIONS``.

    Raises:
        ValueError: if the structure is wrong (unknown split, entry without ``path`` / ``mode`` /
            ``seed``, unknown ``mode``).
    """
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: expected a non-empty JSON object {{version: {{split: entries}}}}")
    for version, splits in raw.items():
        if not isinstance(splits, dict) or not splits:
            raise ValueError(f"{path}: version '{version}' must map splits to entries")
        for split, entries in splits.items():
            if split not in SPLITS:
                raise ValueError(f"{path}: version '{version}': unknown split '{split}' (use {SPLITS})")
            if isinstance(entries, list) and not entries:
                raise ValueError(f"{path}: version '{version}': split '{split}' has an empty entry list")
            for item in entries if isinstance(entries, list) else [entries]:
                where = f"{path}: version '{version}', split '{split}'"
                if not isinstance(item, dict):
                    raise ValueError(f"{where}: an entry must be a JSON object")
                missing = [key for key in ("path", "mode", "seed") if key not in item]
                if missing:
                    raise ValueError(f"{where}: entry misses {missing}")
                if item["mode"] not in MODES3:
                    raise ValueError(f"{where}: unknown mode '{item['mode']}' (use {MODES3})")
                int(item["seed"])
    return raw


def get_data_registration(version: str, root: Optional[str] = None, registry: Optional[str] = None) -> Dict[str, Any]:
    """Return the registry entry for ``version`` with the source paths resolved under the data root.

    Args:
        version: data version name.
        root: data root (default: ``$ML_CHEST_DATA_ROOT``, else ``./data``).
        registry: JSON file of additional data versions (default: ``$ML_CHEST_DATA_REGISTRY``); its
            versions are merged over the built-in ones, a same-named version replaces the built-in.

    Returns:
        ``{split: entry or list of entries}`` with absolute / root-joined ``path`` values.
    """
    versions = dict(DATA_VERSIONS)
    registry = registry or os.environ.get("ML_CHEST_DATA_REGISTRY")
    if registry:
        versions.update(load_registry_file(registry))
    if version not in versions:
        raise ValueError(f"Unknown data version '{version}'. Available: {list(versions)}")
    base = data_root(root)

    def resolve(x: Any) -> Any:
        if isinstance(x, list):
            return [resolve(e) for e in x]
        e = copy.deepcopy(x)
        e["path"] = os.path.join(base, e["path"])
        return e

    return {split: resolve(v) for split, v in versions[version].items()}
