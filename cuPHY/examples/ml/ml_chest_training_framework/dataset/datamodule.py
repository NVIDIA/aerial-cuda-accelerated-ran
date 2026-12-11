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

"""Lightning data module for the offline DMRS channel datasets."""
from typing import Any, Dict, Iterator, List, Optional, Union

import pytorch_lightning as pl
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler

from dataset.offline_dataset import OfflineDmrsDataset


class InterleavedBatchSampler(Sampler):
    """Balanced mixing of the sub-datasets of a ConcatDataset.

    Every batch takes ``batch_size // k`` consecutive rows from each of the k sources (the first
    ``batch_size % k`` sources get one extra). Within a source the rows are emitted in that
    dataset's own (shard-grouped) order, which keeps its one-shard cache warm. The epoch ends
    when the shortest source is exhausted. Listing a source twice in the data registry doubles
    its share of every batch.

    Yields per-row indices, so it is used as ``DataLoader(sampler=...)``.
    """

    def __init__(self, concat_dataset: ConcatDataset, batch_size: int) -> None:
        """Per-source share of every batch and the number of batches per epoch."""
        self.k = len(concat_dataset.datasets)
        if self.k < 2:
            raise ValueError("InterleavedBatchSampler needs >= 2 sub-datasets")
        if batch_size < self.k:
            raise ValueError(f"batch_size ({batch_size}) must be >= the number of interleaved sources ({self.k})")
        self.batch_size = batch_size
        floor, rem = divmod(batch_size, self.k)
        self._per_source = [floor + (1 if i < rem else 0) for i in range(self.k)]
        self._offsets = [0] + list(concat_dataset.cumulative_sizes[:-1])
        sub_lens = [len(d) for d in concat_dataset.datasets]
        self._n_batches = min(sub_lens[i] // self._per_source[i] for i in range(self.k))

    def __len__(self) -> int:
        """Number of rows."""
        return self._n_batches * self.batch_size

    def __iter__(self) -> Iterator[int]:
        cursors = [0] * self.k
        for _ in range(self._n_batches):
            for src in range(self.k):
                start = cursors[src]
                stop = start + self._per_source[src]
                for local in range(start, stop):
                    yield self._offsets[src] + local
                cursors[src] = stop


class EpochReshuffleLoader(DataLoader):
    """DataLoader that advances the epoch of its dataset(s) (new order and noise) after every epoch."""

    def __iter__(self) -> Iterator[Any]:  # type: ignore[override]
        yield from super().__iter__()
        datasets = getattr(self.dataset, "datasets", [self.dataset])
        for ds in datasets:
            if hasattr(ds, "on_epoch_end"):
                ds.on_epoch_end()


def build_dataset(entries: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]],
                  shuffle: bool = True) -> Optional[Dataset]:
    """Build one dataset from registry entries (a dict or a list of dicts).

    Each entry holds the keyword arguments of :class:`~dataset.offline_dataset.OfflineDmrsDataset`
    (``path``, ``mode``, ``seed``, ...); ``shuffle`` applies unless the entry sets it. Several
    entries are concatenated.
    """
    if not entries:
        return None
    if isinstance(entries, dict):
        entries = [entries]
    datasets = [OfflineDmrsDataset(**dict({"shuffle": shuffle}, **e)) for e in entries]
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


class MLWirelessDataModule(pl.LightningDataModule):
    """Train/val/test loaders for one data-registry entry (see ``configs/data.py``).

    Multi-source train/val splits use :class:`InterleavedBatchSampler`.
    """

    def __init__(self, data_source: dict, batch_size: int = 64, num_workers: int = 8) -> None:
        """Build the module; arguments as in the class docstring."""
        super().__init__()
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.loader_kwargs = {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "pin_memory": True,
            "collate_fn": OfflineDmrsDataset.collate_fn,
        }
        if num_workers > 0:
            self.loader_kwargs["persistent_workers"] = True
            self.loader_kwargs["prefetch_factor"] = 2

    def setup(self, stage: Optional[str] = None) -> None:
        if stage in ("fit", None):
            self.train_ds = build_dataset(self.data_source.get("train"), shuffle=True)
            self.val_ds = build_dataset(self.data_source.get("val"), shuffle=False)
        if stage in ("test", None):
            self.test_ds = build_dataset(self.data_source.get("test"), shuffle=False)

    def train_dataloader(self) -> DataLoader:
        """Training loader (balanced interleaving for several sources)."""
        ds = self.train_ds
        if isinstance(ds, ConcatDataset):
            sampler = InterleavedBatchSampler(ds, self.batch_size)
            return EpochReshuffleLoader(ds, shuffle=False, sampler=sampler, **self.loader_kwargs)
        return EpochReshuffleLoader(ds, shuffle=False, **self.loader_kwargs)

    def val_dataloader(self) -> DataLoader:
        """Validation loader (fixed order)."""
        kw = dict(self.loader_kwargs, num_workers=min(self.num_workers, 8))
        if isinstance(self.val_ds, ConcatDataset):
            return DataLoader(self.val_ds, shuffle=False,
                              sampler=InterleavedBatchSampler(self.val_ds, self.batch_size), **kw)
        return DataLoader(self.val_ds, shuffle=False, **kw)

    def test_dataloader(self) -> DataLoader:
        """Test loader (fixed order)."""
        return DataLoader(self.test_ds, shuffle=False, **self.loader_kwargs)
