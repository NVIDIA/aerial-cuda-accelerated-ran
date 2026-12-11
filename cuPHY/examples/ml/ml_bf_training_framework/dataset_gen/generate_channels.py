#!/usr/bin/env python3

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

"""Generate the TR 38.901 UMa training channels for the ML beamformer.

Draws single-sector UMa drops with Sionna's PyTorch backend and stores, for each
drop, the narrowband channel of every co-scheduled UE as one matrix.

Pathloss and shadow fading are disabled on purpose, so ``H`` carries only the
spatial structure of the drop -- cluster and ray geometry, LOS condition,
K-factor, array response and element patterns -- and no absolute level. The
training loop supplies the level itself by drawing a per-UE receive SNR, which
is why ``--snr_min/--snr_max`` in ``train_mlbf.py`` set the operating range and
this stage does not. See README.md, "The channel dataset".

Output: one HDF5 per shard, with ``H/sample_NNNN`` of shape ``[N_tx, K]``
complex64 where ``K = N_ue * N_layers``, plus the ``seeds`` vector. Each block
of ``N_layers`` consecutive columns is one UE's channel.

    # The 16-UE x 2-layer dataset of the M3 models (see generate_uma_dataset.sh).
    python generate_channels.py --num_seeds 10000 --N_ue 16 \\
        --ue_ant_rows 1 --ue_ant_cols 1 --ue_polarization dual \\
        --gnb_ant_rows 4 --gnb_ant_cols 8 --gnb_polarization dual \\
        --output_dir ./bf_channels_uma_32l

    # Quick check that the environment works.
    python generate_channels.py --num_seeds 10 --N_ue 16 --output_dir /tmp/ch
"""

import argparse
import h5py
import json
import numpy as np
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from shard_names import conflicting_shards, shard_name

try:
    import sionna as sionna_mod
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "Sionna 2 is required to generate channels. Install it with\n"
        "    pip install 'sionna>=2.0'\n"
        "Training itself does not need Sionna; it only reads the HDF5 output "
        "of this script."
    ) from exc


# =============================================================================
# SIONNA 2 CHANNEL SETUP (PyTorch, matches sionna_chan.py)
# =============================================================================

def create_uma_channel_pytorch(cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Create UMa channel model and OFDM channel (PyTorch).
    Antenna layout: gNB 64 (4×8×2), UE 2 per UE (1×1×2).
    """
    carrier_freq_hz = cfg["carrier_freq_ghz"] * 1e9

    ue_array = sionna_mod.phy.channel.tr38901.PanelArray(
        num_rows_per_panel=cfg["ue_ant_rows"],
        num_cols_per_panel=cfg["ue_ant_cols"],
        polarization=cfg["ue_polarization"],
        polarization_type=cfg["ue_polarization_type"],
        antenna_pattern=cfg["ue_ant_pattern"],
        carrier_frequency=carrier_freq_hz,
        num_rows=1,
        num_cols=1,
        element_vertical_spacing=0.5,
        element_horizontal_spacing=0.5,
    )

    gnb_array = sionna_mod.phy.channel.tr38901.PanelArray(
        num_rows_per_panel=cfg["gnb_ant_rows"],
        num_cols_per_panel=cfg["gnb_ant_cols"],
        polarization=cfg["gnb_polarization"],
        polarization_type=cfg["gnb_polarization_type"],
        antenna_pattern=cfg["gnb_ant_pattern"],
        carrier_frequency=carrier_freq_hz,
        num_rows=1,
        num_cols=1,
        element_vertical_spacing=0.5,
        element_horizontal_spacing=0.5,
    )

    channel_model = sionna_mod.phy.channel.tr38901.UMa(
        carrier_frequency=carrier_freq_hz,
        o2i_model="low",
        ut_array=ue_array,
        bs_array=gnb_array,
        direction="downlink",
        enable_pathloss=cfg.get("enable_pathloss", False),
        enable_shadow_fading=cfg.get("enable_shadow_fading", False),
    )

    fft_size = cfg.get("fft_size", 12)
    scs = cfg.get("subcarrier_spacing", 30000)

    sionna_rg = sionna_mod.phy.ofdm.ResourceGrid(
        num_ofdm_symbols=1,
        fft_size=fft_size,
        subcarrier_spacing=scs,
        num_tx=1,
        num_streams_per_tx=cfg["N_tx"],
        dc_null=False,
    )

    ofdm_channel = sionna_mod.phy.channel.OFDMChannel(
        channel_model=channel_model,
        resource_grid=sionna_rg,
        normalize_channel=False,
        return_channel=True,
    )

    return {
        "channel_model": channel_model,
        "ofdm_channel": ofdm_channel,
    }


def generate_topology(channel_model: Any, cfg: dict[str, Any]
                      ) -> tuple[torch.Tensor, ...]:
    """Generate random UE topology and set on channel model (PyTorch)."""
    topology = sionna_mod.phy.channel.gen_single_sector_topology(
        batch_size=1,
        num_ut=cfg["N_ue"],
        scenario="uma",
        min_bs_ut_dist=None,
        isd=None,
        bs_height=None,
        min_ut_height=None,
        max_ut_height=None,
        min_ut_velocity=0.0,
        max_ut_velocity=cfg.get("max_speed", 0.0),
    )
    channel_model.set_topology(*topology)
    return topology


def generate_h_freq(ofdm_channel: Any, batch_size: int = 1) -> np.ndarray:
    """Generate frequency-domain H via Sionna 2 (PyTorch). Returns numpy."""
    gen = ofdm_channel.generate
    h_freq = gen(batch_size)
    return h_freq.detach().cpu().numpy()


def extract_H_matrix(h_freq: np.ndarray, N_ue: int, N_layers: int,
                     N_tx: int) -> np.ndarray:
    """
    Extract H [N_tx, K] from h_freq.
    h_freq: [batch, num_rx=N_ue, num_rx_ant=N_layers, num_tx=1, num_tx_ant=N_tx, num_ofdm, num_sc]
    """
    h = h_freq[0, :, :, 0, :, 0, :]   # [N_ue, N_layers, N_tx, num_sc]
    h_avg = np.mean(h, axis=-1)       # [N_ue, N_layers, N_tx]
    K = N_ue * N_layers
    H = h_avg.reshape(K, N_tx)
    return H.T.astype(np.complex64)   # [N_tx, K]


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    """Parse the CLI, refuse conflicting shards, then generate and write every shard."""
    parser = argparse.ArgumentParser(
        description="Generate TR 38.901 UMa training channels for the ML beamformer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--num_seeds", type=int, default=50000)
    parser.add_argument("--seed_start", type=int, default=1)
    parser.add_argument("--N_ue", type=int, default=16,
                        help="Number of co-scheduled UEs per drop")
    parser.add_argument("--carrier_freq_ghz", type=float, default=3.5)
    parser.add_argument("--max_doppler_hz", type=float, default=50.0)

    parser.add_argument("--gnb_ant_rows", type=int, default=4)
    parser.add_argument("--gnb_ant_cols", type=int, default=8)
    parser.add_argument("--gnb_polarization", type=str, default="dual")
    parser.add_argument("--gnb_polarization_type", type=str, default="cross")
    parser.add_argument("--gnb_ant_pattern", type=str, default="38.901")

    parser.add_argument("--ue_ant_rows", type=int, default=1)
    parser.add_argument("--ue_ant_cols", type=int, default=1)
    parser.add_argument("--ue_polarization", type=str, default="dual")
    parser.add_argument("--ue_polarization_type", type=str, default="cross")
    parser.add_argument("--ue_ant_pattern", type=str, default="omni")

    parser.add_argument("--enable_pathloss", action="store_true", default=False)
    parser.add_argument("--enable_shadow_fading", action="store_true", default=False)

    parser.add_argument("--output_dir", type=str, default="./bf_channels_uma_32l")
    parser.add_argument("--samples_per_file", type=int, default=1000)

    args = parser.parse_args()

    N_tx = args.gnb_ant_rows * args.gnb_ant_cols * (2 if args.gnb_polarization == "dual" else 1)
    N_layers = args.ue_ant_rows * args.ue_ant_cols * (2 if args.ue_polarization == "dual" else 1)
    K = args.N_ue * N_layers

    cfg = vars(args)
    cfg["N_tx"] = N_tx
    cfg["N_layers"] = N_layers
    cfg["K"] = K
    cfg["fft_size"] = 12
    cfg["subcarrier_spacing"] = 30000
    cfg["max_speed"] = args.max_doppler_hz / (args.carrier_freq_ghz * 1e9) * 3e8

    if args.num_seeds < 1 or args.samples_per_file < 1:
        raise SystemExit("--num_seeds and --samples_per_file must be >= 1")

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # A rerun overwrites only the shards it names itself. Refuse to start if an
    # existing shard holds some of these seeds under another name (e.g. an
    # earlier run with another --samples_per_file): it would survive, and the
    # trainer would load those drops twice, possibly into two splits.
    conflicts = conflicting_shards(output_path, args.seed_start, args.num_seeds,
                                   args.samples_per_file)
    if conflicts:
        shown = "\n    ".join(conflicts[:10])
        more = f"\n    ... and {len(conflicts) - 10} more" if len(conflicts) > 10 else ""
        raise SystemExit(
            f"{output_path} already holds {len(conflicts)} shard(s) that overlap seeds "
            f"{args.seed_start}..{args.seed_start + args.num_seeds - 1} under other "
            f"names:\n    {shown}{more}\n"
            "Move them away or pick another --output_dir; nothing was deleted.")

    print("=" * 70)
    print("UMa channel generation (TR 38.901, Sionna 2, PyTorch)")
    print("=" * 70)
    print(f"  System:      {N_tx} gNB ant, {args.N_ue} UEs × {N_layers} layers = {K} streams")
    print(f"  Seeds:       {args.seed_start}..{args.seed_start + args.num_seeds - 1}")
    print(f"  Output:      {args.output_dir}")
    print("=" * 70)

    print("[Init] Creating UMa channel (PyTorch)...", flush=True)
    t0 = time.time()
    ctx = create_uma_channel_pytorch(cfg)
    channel_model = ctx["channel_model"]
    ofdm_channel = ctx["ofdm_channel"]
    print(f"[Init] Done in {time.time() - t0:.1f}s", flush=True)

    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    total = len(seeds)
    num_files = (total + args.samples_per_file - 1) // args.samples_per_file
    completed = 0
    t_start = time.time()

    for file_idx in range(num_files):
        chunk_start = file_idx * args.samples_per_file
        chunk_end = min(chunk_start + args.samples_per_file, total)
        chunk_seeds = seeds[chunk_start:chunk_end]

        filename = shard_name(chunk_seeds[0], chunk_seeds[-1])
        filepath = output_path / filename

        H_list = []
        seed_list = []

        for seed in chunk_seeds:
            # Sionna 2 draws from its own generators (sionna.phy.config), not
            # torch's or numpy's global ones; seed all of them so the stored
            # seed reproduces the drop.
            sionna_mod.phy.config.seed = seed
            torch.manual_seed(seed)
            np.random.seed(seed)

            generate_topology(channel_model, cfg)
            h_freq = generate_h_freq(ofdm_channel, batch_size=1)
            H = extract_H_matrix(h_freq, args.N_ue, N_layers, N_tx)
            H_list.append(H)
            seed_list.append(seed)

        with h5py.File(filepath, "w") as f:
            grp_H = f.create_group("H")
            for i, (H, seed) in enumerate(zip(H_list, seed_list)):
                grp_H.create_dataset(f"sample_{i:04d}", data=H, dtype="complex64")
            f.create_dataset("seeds", data=np.array(seed_list, dtype=np.int64))
            f.attrs["N_tx"] = N_tx
            f.attrs["N_ue"] = args.N_ue
            f.attrs["N_layers"] = N_layers
            f.attrs["K"] = K
            f.attrs["channel_type"] = "uma_sionna2"
            f.attrs["carrier_freq_ghz"] = args.carrier_freq_ghz
            f.attrs["max_doppler_hz"] = args.max_doppler_hz
            f.attrs["enable_pathloss"] = args.enable_pathloss
            f.attrs["enable_shadow_fading"] = args.enable_shadow_fading
            f.attrs["creation_date"] = datetime.now().isoformat()

        completed += len(chunk_seeds)
        elapsed = time.time() - t_start
        rate = completed / elapsed if elapsed > 0 else 0
        eta = (total - completed) / rate if rate > 0 else 0
        H_norms = [np.linalg.norm(H, "fro") for H in H_list]
        print(f"  [{completed:6d}/{total}] {filename}  "
              f"||H||_F: mean={np.mean(H_norms):.2f}  {rate:.1f} ch/s  ETA {eta/60:.1f}m", flush=True)

    elapsed_total = time.time() - t_start
    metadata = {
        "stage": "1_channel_generation",
        "channel_type": "uma_sionna2",
        "total_samples": completed,
        "num_files": num_files,
        "seed_range": [args.seed_start, args.seed_start + args.num_seeds - 1],
        "system": {"N_tx": N_tx, "N_ue": args.N_ue, "N_layers": N_layers, "K": K},
        "generation_time_sec": elapsed_total,
        "channels_per_sec": completed / elapsed_total if elapsed_total > 0 else 0,
        "creation_date": datetime.now().isoformat(),
        "note": "Spatial structure only: pathloss and shadow fading disabled. "
                "train_mlbf.py applies the per-UE receive SNR.",
    }
    with open(output_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"DONE: {completed} channels in {elapsed_total/60:.1f} min")
    print(f"  Next: train_mlbf.py --channel_dir {args.output_dir} ...")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
