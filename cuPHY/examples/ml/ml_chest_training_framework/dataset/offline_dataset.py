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

"""Offline DMRS channel dataset with load-time LS preprocessing.

The source is a directory written by ``tools/generate_dataset.py`` (or
``tools/make_example_dataset.py``): clean 2-layer channels on the even DMRS comb of one DMRS
symbol, no noise. One dataset instance = one (source, mode, seed). Each row builds the
least-squares (LS) estimate the receiver front end produces at the DMRS sub-carriers and adds
AWGN, so one channel set serves SIMO, FDM and CDM training with fresh noise every epoch.

Modes (DMRS configuration type 1, one comb = every other sub-carrier; ``g`` = ``ls_gain``):

* ``simo``: LS = g * H0 + n on comb 0. Target H0, comb 0.
* ``fdm``:  layer l on its own comb, the layers do not overlap on the DMRS:
  LS_l = g * H_l + n on comb l. Target H_l, comb l. One row per layer.
* ``cdm``:  both layers on comb 0 with the frequency-domain OCC [+1, +1] / [+1, -1] over
  adjacent pilots, so port p sees LS_p = g * (H_p + w_k * H_other) + n with w_k = +1 on even and
  -1 on odd pilot index k. Target H_p, comb 0. One row per port.

LS = Y / X with unit-modulus DMRS symbols X, so the DMRS sequence and scrambling do not matter
(N / X has the distribution of N). The SNR of every row is drawn uniformly from ``snr_db`` and
refers to that row's own LS signal power, so every row gets exactly the drawn SNR. ``ls_gain``
(default sqrt(2), the DMRS power boost with two CDM groups without data) is the gain of the LS
relative to the target channel.

Source format (``path``): ``manifest.json`` (``completed_shards``: shard file names,
``antennas.tx``) + ``shard_*.npz`` with ``channel_ri`` [n, R, Tx, F, 2] (real / imag of the
channel on the even comb, may be RMS-normalised per sample) and ``scale`` [n]
(channel = complex(channel_ri) * scale).

Limitations: only the even comb of one DMRS symbol is stored. For ``fdm`` layer 1 the even-comb
channel of port 1 stands in for its odd-comb channel (one sub-carrier apart) and is labelled
comb 1. In the full-grid target ``H_gt`` the other comb is a copy of the pilot comb: training
and ``eval_prb.py`` score the pilot comb only.

Reproducibility: the SNR and noise of row ``k`` come from
``numpy.random.Generator(PCG64([seed, epoch, k]))`` and the visiting order from
``PCG64([seed, epoch])``. Equal (source, mode, seed, epoch) give bit-identical rows for any
DataLoader worker layout. ``resample=False`` pins epoch 0 (use it for val / test);
``fingerprint()`` hashes the first rows, ``recipe()`` lists the arguments.

Rows: ``clean_input`` [F, 1, R, 1] complex64 (LS), ``H_gt`` [1, R, 2F, 1] complex64 (target on
the full sub-carrier grid), ``snr`` float32 (dB), ``pilot_sc_parity`` long (DMRS comb), ``cdm_flag`` float32 (1 for a ``cdm`` entry, else 0).
The flag is derived from the entry ``mode`` (never read from the shard files); it only selects the
band-edge padding of the ``type_aware`` crop (``models/pad.py``) and is not a model input.
"""
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

MODES = ("simo", "fdm", "cdm")
DMRS_LS_GAIN = float(np.sqrt(2.0))

# One dataset row: clean_input [F, 1, R, 1] complex64, H_gt [1, R, 2F, 1] complex64,
# snr [] float32 (dB), pilot_sc_parity [] long (see the module docstring).
Row = Dict[str, torch.Tensor]


class CleanChannelSource:
    """Clean channels of a generator output directory (even comb, one DMRS symbol)."""

    def __init__(self, path: Union[str, Path]) -> None:
        """Read the manifest and shard sizes of a clean-channel directory."""
        self.dir = Path(path)
        man = json.loads((self.dir / "manifest.json").read_text())
        self.files = sorted(man["completed_shards"])
        if not self.files:
            raise FileNotFoundError(f"no completed shards in {self.dir}")
        self.counts = []
        for name in self.files:
            with np.load(self.dir / name) as z:
                self.counts.append(int(z["scale"].shape[0]))
        self.n_tx = int(man.get("antennas", {}).get("tx", 2))
        self._cache = (None, None)

    def channels(self, shard: int, i: int) -> np.ndarray:
        """complex64 [Tx, R, F] of sample ``i`` of shard ``shard``."""
        name = self.files[shard]
        if self._cache[0] != name:
            with np.load(self.dir / name) as z:
                self._cache = (name, (z["channel_ri"], z["scale"]))
        ri, scale = self._cache[1]
        x = ri[i].astype(np.float32)                                              # [R, Tx, F, 2]
        return np.transpose((x[..., 0] + 1j * x[..., 1]) * np.float32(scale[i]), (1, 0, 2)).astype(np.complex64)


def occ_sign(n_pilots: int) -> np.ndarray:
    """Frequency-domain OCC of the second CDM port: +1 on even, -1 on odd pilot index."""
    w = np.ones(n_pilots, dtype=np.float32)
    w[1::2] = -1.0
    return w


class OfflineDmrsDataset(Dataset):
    """LS rows built at load time from one clean-channel source (see the module docstring).

    Args:
        path: generator output directory (``manifest.json`` + ``shard_*.npz``).
        mode: ``"simo"``, ``"fdm"`` or ``"cdm"``.
        seed: seed of every SNR / noise / order draw of this instance.
        snr_db: ``(min, max)`` of the uniform SNR draw in dB (relative to the row's LS signal power).
        sample_range: ``(start, stop)`` sample slice of the source (train / val / test split).
        row_stride: keep every ``row_stride``-th sample of that slice.
        layers: layers (``fdm``) / ports (``cdm``) to emit; default ``[0]`` for ``simo``, else ``[0, 1]``.
        shuffle: shard-grouped random order, re-drawn every epoch.
        resample: draw new SNR / noise every epoch; ``False`` = fixed data (val / test).
        noise: add AWGN (``False`` = noiseless LS, for checks).
        ls_gain: gain of the LS relative to the target channel (default sqrt(2)).
    """

    def __init__(self, path: Union[str, Path], mode: str, seed: int,
                 snr_db: Tuple[float, float] = (-10.0, 30.0),
                 sample_range: Optional[Sequence[int]] = None, row_stride: int = 1,
                 layers: Optional[Sequence[int]] = None, shuffle: bool = True, resample: bool = True,
                 noise: bool = True, ls_gain: float = DMRS_LS_GAIN) -> None:
        """Open the source and plan the first epoch (see the class docstring)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.path = str(path)
        self.src = CleanChannelSource(self.path)
        if mode != "simo" and self.src.n_tx < 2:
            raise ValueError(f"mode {mode!r} needs 2 Tx channels, the source has {self.src.n_tx}")
        self.mode, self.seed = mode, int(seed)
        self.snr_db = (float(snr_db[0]), float(snr_db[1]))
        self.shuffle, self.resample, self.noise = bool(shuffle), bool(resample), bool(noise)
        self.ls_gain = float(ls_gain)
        self.layers = [int(v) for v in (layers if layers is not None else ([0] if mode == "simo" else [0, 1]))]

        rows = [(s, i) for s, n in enumerate(self.src.counts) for i in range(n)]
        if sample_range is not None:
            rows = rows[int(sample_range[0]):int(sample_range[1])]
        self.rows = rows[::max(1, int(row_stride))]
        self.sample_range = None if sample_range is None else [int(v) for v in sample_range]
        self.row_stride = max(1, int(row_stride))
        # The epoch lives in shared memory so that persistent DataLoader workers (which hold
        # their own copy of the dataset) see on_epoch_end() of the main process: each worker
        # re-plans its visiting order lazily when the shared epoch changes.
        self._epoch = torch.zeros(1, dtype=torch.int64).share_memory_()
        self._planned_ep = None
        self._plan()

    @property
    def epoch(self) -> int:
        """Current epoch (shared with the DataLoader workers)."""
        return int(self._epoch[0])

    def __len__(self) -> int:
        """Number of rows."""
        return len(self.rows) * len(self.layers)

    def _ep(self) -> int:
        """Epoch used for the random draws (0 when resample is off)."""
        return self.epoch if self.resample else 0

    def _plan(self) -> None:
        """Shards in random order, rows shuffled within a shard (one shard cached per worker)."""
        n = len(self)
        self._planned_ep = self._ep()
        if not self.shuffle:
            self.order = np.arange(n)
            return
        rng = np.random.Generator(np.random.PCG64([self.seed, self._ep(), 0x5EED]))
        by_shard = {}
        for k in range(n):
            by_shard.setdefault(self.rows[k // len(self.layers)][0], []).append(k)
        order = []
        for s in rng.permutation(sorted(by_shard)):
            idx = np.asarray(by_shard[int(s)])
            order.extend(idx[rng.permutation(len(idx))].tolist())
        self.order = np.asarray(order)

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch (new noise when ``resample``, new order when ``shuffle``)."""
        self._epoch[0] = int(epoch)
        self._plan()

    def on_epoch_end(self) -> None:
        """Advance to the next epoch (called by the training loader after every epoch)."""
        self.set_epoch(self.epoch + 1)

    def row(self, k: int) -> Row:
        """Row ``k`` in canonical order (independent of the visiting order).

        Args:
            k: canonical row index in ``[0, len(self))``.

        Returns:
            Mapping with ``clean_input`` [F, 1, R, 1] complex64 (LS), ``H_gt`` [1, R, 2F, 1]
            complex64 (target on the full sub-carrier grid), ``snr`` float32 scalar (dB) and
            ``pilot_sc_parity`` long scalar (DMRS comb) and ``cdm_flag`` float32 scalar (1 for a ``cdm`` entry).
        """
        r, li = divmod(int(k), len(self.layers))
        layer = self.layers[li]
        shard, i = self.rows[r]
        hc = self.src.channels(shard, i)                                          # [Tx, R, F]
        rng = np.random.Generator(np.random.PCG64([self.seed, self._ep(), int(k)]))
        snr = float(rng.uniform(*self.snr_db))
        if self.mode == "simo":
            parity, h, x = 0, hc[0], hc[0]
        elif self.mode == "fdm":
            parity, h = layer, hc[layer]
            x = h
        else:
            parity, h = 0, hc[layer]
            x = h + occ_sign(h.shape[-1])[None, :] * hc[1 - layer]
        x = self.ls_gain * x
        if self.noise:
            p_ref = float(np.mean(np.abs(self.ls_gain * h) ** 2))                # LS signal power of the row
            sigma = np.sqrt(p_ref / 10.0 ** (snr / 10.0) / 2.0)
            x = x + (sigma * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))).astype(np.complex64)
        R, F = h.shape
        full = np.empty((R, 2 * F), dtype=np.complex64)
        full[:, parity::2] = h                                                    # pilot comb (target)
        full[:, 1 - parity::2] = h                                                # copy, never scored
        return {
            "clean_input": torch.from_numpy(np.ascontiguousarray(x.T, dtype=np.complex64)).view(F, 1, R, 1),
            "H_gt": torch.from_numpy(full).view(1, R, 2 * F, 1),
            "snr": torch.tensor(snr, dtype=torch.float32),
            "pilot_sc_parity": torch.tensor(parity, dtype=torch.long),
            "cdm_flag": torch.tensor(1.0 if self.mode == "cdm" else 0.0, dtype=torch.float32),
        }

    def __getitem__(self, idx: int) -> Row:
        """Row at visiting position ``idx`` (re-plans first if the shared epoch changed).

        Args:
            idx: visiting position in ``[0, len(self))``.

        Returns:
            The row mapping of ``row()``.
        """
        if self._planned_ep != self._ep():          # epoch advanced in the main process
            self._plan()
        return self.row(int(self.order[idx]))

    def recipe(self) -> Dict[str, Any]:
        """Arguments and epoch that determine this dataset's rows."""
        return dict(path=self.path, mode=self.mode, seed=self.seed, snr_db=list(self.snr_db),
                    sample_range=self.sample_range, row_stride=self.row_stride, layers=self.layers,
                    noise=self.noise, ls_gain=self.ls_gain, epoch=self._ep(), n_rows=len(self))

    def fingerprint(self, n: int = 64) -> str:
        """sha256 of the first ``n`` canonical rows (input, target, SNR) at the current epoch."""
        h = hashlib.sha256()
        for k in range(min(n, len(self))):
            r = self.row(k)
            for key in ("clean_input", "H_gt", "snr"):
                h.update(r[key].numpy().tobytes())
        return h.hexdigest()

    @staticmethod
    def collate_fn(batch: List[Row]) -> Row:
        """Stack the rows of a batch key by key."""
        return {k: torch.stack([item[k] for item in batch]) for k in batch[0]}
