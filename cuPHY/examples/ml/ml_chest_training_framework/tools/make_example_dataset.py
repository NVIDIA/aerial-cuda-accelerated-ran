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

"""Write a small synthetic clean-channel source for the quickstart (no Sionna, no GPU).

    python tools/make_example_dataset.py [--out data/example] [--seed 0] [--n 64]

The output has the format of tools/generate_dataset.py, read by dataset/offline_dataset.py:
``manifest.json`` + ``shard_*.npz`` with ``channel_ri`` [n, R=4, Tx=2, 1638, 2] (float16,
RMS-normalised per sample), ``scale`` [n] and ``cdm_flag`` [n]: clean 2-layer channels on the
even DMRS comb of one DMRS symbol, 273 PRB. Noise and the SIMO / FDM / CDM LS are added by the
offline dataset.

Channel: tapped-delay-line multipath (3-6 taps, exponential power-delay profile, random delays
up to 1.5 us, independent Rayleigh gains per Rx antenna and Tx port), 30 kHz sub-carrier
spacing. The data only demonstrates the pipeline; it is NOT representative of real deployments.
"""
import argparse
import json
import os

import numpy as np

N_SC = 3276          # sub-carriers of 273 PRB
N_DMRS = N_SC // 2   # DMRS sub-carriers per comb
SCS = 30e3           # sub-carrier spacing (Hz)
R, TX = 4, 2         # Rx antennas, Tx ports


def channel(rng: np.random.Generator, n: int) -> np.ndarray:
    """Even-comb frequency response [n, R, TX, N_DMRS] (complex128)."""
    f = ((np.arange(N_SC) - N_SC / 2) * SCS)[0::2]
    H = np.zeros((n, R, TX, N_DMRS), np.complex128)
    for i in range(n):
        for p in range(TX):
            L = rng.integers(3, 7)
            tau = np.sort(np.concatenate([[0.0], rng.uniform(0, 1.5e-6, L - 1)]))
            pdp = np.exp(-tau / rng.uniform(0.2e-6, 0.8e-6))
            pdp /= pdp.sum()
            g = (rng.normal(size=(R, L)) + 1j * rng.normal(size=(R, L))) * np.sqrt(pdp / 2)
            H[i, :, p] = g @ np.exp(-2j * np.pi * np.outer(tau, f))
    return H


def main() -> None:
    """Write the synthetic example source."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/example")
    p.add_argument("--seed", type=int, default=0, help="random seed (the output is deterministic)")
    p.add_argument("--n", type=int, default=64, help="number of channel samples")
    p.add_argument("--shard_size", type=int, default=32)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    names = []
    for s0 in range(0, a.n, a.shard_size):
        m = min(a.shard_size, a.n - s0)
        H = channel(rng, m)
        scale = np.sqrt(np.mean(np.abs(H) ** 2, axis=(1, 2, 3)))
        ri = np.stack([H.real, H.imag], axis=-1) / scale[:, None, None, None, None]
        name = f"shard_{len(names):05d}.npz"
        np.savez(os.path.join(a.out, name), channel_ri=ri.astype(np.float16), scale=scale.astype(np.float32),
                 cdm_flag=(np.arange(s0, s0 + m) & 1).astype(np.uint8))
        names.append(name)
    manifest = {"format": "clean_dmrs_cfr", "format_version": 1, "complete": True, "num_samples": a.n,
                "shard_size": a.shard_size, "num_shards": len(names), "completed_shards": names,
                "array_contract": {"channel_ri": "[sample,rx,tx,dmrs_re,real_imag]", "scale": "[sample]",
                                   "cdm_flag": "[sample]", "normalization": "per-sample RMS over rx,tx,dmrs_re"},
                "antennas": {"rx": R, "tx": TX}, "seed": a.seed,
                "note": "synthetic example channels (tools/make_example_dataset.py)"}
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    size = sum(os.path.getsize(os.path.join(a.out, n)) for n in names)
    print(f"{a.out}: {a.n} clean 2-layer channels in {len(names)} shards, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
