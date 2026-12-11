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

"""Generate clean DMRS channel data (CFR) for the offline channel dataset (dataset/offline_dataset.py).

Standalone version that depends only on the public Sionna package
(``pip install sionna-no-rt``, PyTorch-based Sionna >= 2.2), NumPy and PyTorch.

The default recipe:

* 3GPP TR 38.901 UMa (UMi / RMa selectable), TR 38.901 V16.1 parameter tables
* 30 kHz SCS, 273 PRBs, one DMRS symbol (symbol 2), 1,638 DMRS REs
* four gNB Rx antennas (1x2 dual-polarized panel) and two UE Tx ports
  (1x1 dual-polarized), uplink direction
* independent small-scale fading draws, new single-sector topology every batch,
  pathloss and shadow fading disabled
* 1.28M samples in 16,384-sample, uncompressed NPZ shards

Only clean CFR is stored. Noise, SNR, PRB cropping and the SIMO / FDM / CDM
construction are sampled at load time during training (dataset/offline_dataset.py). A balanced
``cdm_flag`` is included as optional metadata (not used by the framework).

Output layout (``--output_dir``):

* ``manifest.json``: recipe, array contract, and the list of completed shards.
  ``complete`` becomes true only after every shard is written.
* ``shard_00000.npz`` ...: ``channel_ri`` ``[sample, rx, tx, dmrs_re, 2]``
  (real/imag, RMS-normalized per sample over rx, tx, dmrs_re), ``scale``
  ``[sample]`` (the removed RMS, so ``H = complex(channel_ri) * scale``), and
  ``cdm_flag`` ``[sample]``.

Examples::

    # Print the layout and storage estimate only
    python tools/generate_dataset.py --output_dir data/uma --dry_run

    # Full 1.28M-sample dataset on GPU 0 (about 67 GB as float16)
    CUDA_VISIBLE_DEVICES=0 python tools/generate_dataset.py --output_dir data/uma

    # Continue an interrupted run
    CUDA_VISIBLE_DEVICES=0 python tools/generate_dataset.py --output_dir data/uma --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Tuple

import numpy as np
import torch

FORMAT_VERSION = 1
NUM_RX = 4
NUM_TX = 2
DMRS_RE_PER_PRB = 6


def storage_shape(num_samples: int, num_rx: int, num_tx: int, num_dmrs_re: int) -> Tuple[int, int, int, int, int]:
    """Return the stored real/imag tensor shape."""
    return (
        int(num_samples),
        int(num_rx),
        int(num_tx),
        int(num_dmrs_re),
        2,
    )


def estimate_storage_bytes(
    num_samples: int,
    num_rx: int,
    num_tx: int,
    num_dmrs_re: int,
    storage_dtype: str,
) -> int:
    """Estimate payload bytes, including scale and CDM metadata."""
    itemsize = np.dtype(storage_dtype).itemsize
    channel_bytes = math.prod(
        storage_shape(num_samples, num_rx, num_tx, num_dmrs_re)
    ) * itemsize
    return channel_bytes + int(num_samples) * (
        np.dtype(np.float32).itemsize + np.dtype(np.uint8).itemsize
    )


def encode_normalized_cfr(
    cfr: torch.Tensor, storage_dtype: str
) -> tuple[np.ndarray, np.ndarray]:
    """RMS-normalize complex ``[B,R,T,F]`` CFR and encode real/imag."""
    if not torch.is_complex(cfr) or cfr.ndim != 4:
        raise ValueError(
            f"Expected complex CFR [B,R,T,F], got {tuple(cfr.shape)} {cfr.dtype}"
        )
    scale = torch.sqrt(torch.mean(torch.abs(cfr) ** 2, dim=(1, 2, 3)))
    scale = scale.clamp_min(torch.finfo(torch.float32).tiny)
    normalized = cfr / scale[:, None, None, None]
    real_dtype = torch.float16 if storage_dtype == "float16" else torch.float32
    channel_ri = torch.view_as_real(normalized).to(real_dtype).cpu().numpy()
    return channel_ri, scale.to(torch.float32).cpu().numpy()


def decode_normalized_cfr(
    channel_ri: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """Decode a stored shard to complex64 for parity checks or replay."""
    values = np.asarray(channel_ri, dtype=np.float32)
    if values.ndim != 5 or values.shape[-1] != 2:
        raise ValueError(f"Expected [B,R,T,F,2], got {values.shape}")
    complex_values = values[..., 0] + 1j * values[..., 1]
    return (
        complex_values * np.asarray(scale, dtype=np.float32)[:, None, None, None]
    ).astype(np.complex64, copy=False)


def balanced_cdm_flags(start: int, count: int, seed: int) -> np.ndarray:
    """Create deterministic 50/50 CDM metadata and randomize local ordering."""
    flags = ((np.arange(start, start + count, dtype=np.int64) + seed) & 1).astype(
        np.uint8
    )
    np.random.default_rng(seed + start).shuffle(flags)
    return flags


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON via a temporary file and an atomic rename."""
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_write_shard(
    path: Path,
    channel_ri: np.ndarray,
    scale: np.ndarray,
    cdm_flag: np.ndarray,
) -> None:
    """Write one npz shard via a temporary file and an atomic rename."""
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        np.savez(
            handle,
            channel_ri=channel_ri,
            scale=scale,
            cdm_flag=cdm_flag,
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _package_version(name: str) -> str | None:
    """Installed version of a package, or None."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def software_versions() -> dict[str, Any]:
    """Generator hash and package versions recorded in the manifest."""
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {
        "generator": Path(__file__).name,
        "generator_sha256": script_sha256,
        "sionna": _package_version("sionna-no-rt") or _package_version("sionna"),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    """Manifest of the dataset recipe (channel, OFDM, antennas, array contract)."""
    num_dmrs_re = int(args.num_prbs) * DMRS_RE_PER_PRB
    num_shards = math.ceil(int(args.num_samples) / int(args.shard_size))
    return {
        "format": "clean_dmrs_cfr",
        "format_version": FORMAT_VERSION,
        "complete": False,
        "num_samples": int(args.num_samples),
        "shard_size": int(args.shard_size),
        "num_shards": num_shards,
        "completed_shards": [],
        "array_contract": {
            "channel_ri": "[sample,rx,tx,dmrs_re,real_imag]",
            "scale": "[sample]",
            "cdm_flag": "[sample], optional 50/50 replay metadata",
            "storage_dtype": args.storage_dtype,
            "decoded_dtype": "complex64",
            "normalization": "per-sample RMS over rx,tx,dmrs_re",
        },
        "channel": {
            "backend": "sionna",
            "type": args.channel_type,
            "tr38901_spec_version": str(args.spec_version),
            "independent_fading": True,
            "channel_reuse": 1,
            "topology_refresh_every_batches": int(args.topology_refresh_every),
            "carrier_frequency_hz": float(args.carrier_frequency_hz),
            "delay_spread_s": float(args.delay_spread_s),
            "min_speed_mps": float(args.min_speed_mps),
            "max_speed_mps": float(args.max_speed_mps),
            "pathloss": False,
            "shadow_fading": False,
        },
        "ofdm": {
            "scs_hz": float(args.scs_hz),
            "fft_size": int(args.fft_size),
            "num_symbols": int(args.num_symbols),
            "dmrs_symbol": int(args.dmrs_symbol),
            "num_prbs": int(args.num_prbs),
            "dmrs_re_per_prb": DMRS_RE_PER_PRB,
            "num_dmrs_re": num_dmrs_re,
        },
        "antennas": {
            "rx": NUM_RX,
            "tx": NUM_TX,
            "gnb_panel": "1x2 dual-polarized VH",
            "ue_panel": "1x1 dual-polarized VH",
            "gnb_antenna_pattern": str(args.gnb_antenna_pattern),
            "ue_antenna_pattern": str(args.ue_antenna_pattern),
            "canonical_order": "Sionna polarization-major",
        },
        "augmentation": {
            "stored_cdm_probability": 0.5,
            "recommended_online": [
                "SNR",
                "AWGN",
                "CDM/FDM mode",
                "CDM port",
                "PRB width and crop",
            ],
        },
        "seed": int(args.seed),
        "software": software_versions(),
    }


def validate_args(args: argparse.Namespace) -> None:
    """Reject arguments outside the dataset contract."""
    if args.num_samples <= 0 or args.shard_size <= 0 or args.batch_size <= 0:
        raise ValueError("num_samples, shard_size, and batch_size must be positive")
    if args.storage_dtype not in ("float16", "float32"):
        raise ValueError("storage_dtype must be float16 or float32")
    if args.scs_hz != 30e3:
        raise ValueError("This dataset contract requires 30 kHz SCS")
    if args.num_prbs != 273:
        raise ValueError("This dataset contract requires 273 PRBs (1,638 DMRS REs)")
    if args.num_prbs * 12 > args.fft_size:
        raise ValueError("num_prbs * 12 must not exceed fft_size")
    if not 0 <= args.dmrs_symbol < args.num_symbols:
        raise ValueError("dmrs_symbol must be within the OFDM grid")


def make_parser() -> argparse.ArgumentParser:
    """Command-line parser of the generator."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--num_samples", type=int, default=1_280_000)
    parser.add_argument("--shard_size", type=int, default=16_384)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--storage_dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--channel_type", choices=("UMi", "UMa", "RMa"), default="UMa")
    parser.add_argument(
        "--spec_version",
        choices=("16.1", "19.2"),
        default="16.1",
        help="TR 38.901 parameter tables (Sionna's own default is 19.2)",
    )
    parser.add_argument("--topology_refresh_every", type=int, default=1)
    parser.add_argument("--scs_hz", type=float, default=30e3)
    parser.add_argument("--fft_size", type=int, default=4096)
    parser.add_argument("--num_symbols", type=int, default=14)
    parser.add_argument("--dmrs_symbol", type=int, default=2)
    parser.add_argument("--num_prbs", type=int, default=273)
    parser.add_argument("--carrier_frequency_hz", type=float, default=3.5e9)
    parser.add_argument(
        "--delay_spread_s",
        type=float,
        default=300e-9,
        help="Recorded in the manifest only; UMa/UMi/RMa draw delay spreads "
        "from the TR 38.901 tables",
    )
    parser.add_argument("--min_speed_mps", type=float, default=0.0)
    parser.add_argument("--max_speed_mps", type=float, default=34.0)
    parser.add_argument(
        "--gnb_antenna_pattern",
        choices=("omni", "38.901"),
        default="38.901",
    )
    parser.add_argument(
        "--ue_antenna_pattern",
        choices=("omni", "38.901"),
        default="omni",
    )
    parser.add_argument("--seed", type=int, default=6599)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the resolved layout and storage estimate without using Sionna",
    )
    return parser


def build_sionna_generator(args: argparse.Namespace) -> Tuple[Any, Callable[[], None]]:
    """Build the Sionna UMi/UMa/RMa OFDM channel generator."""
    from sionna.phy.channel import GenerateOFDMChannel, gen_single_sector_topology
    from sionna.phy.channel.tr38901 import PanelArray, RMa, UMa, UMi
    from sionna.phy.ofdm import ResourceGrid

    device = str(args.device)
    if device == "cuda":
        device = "cuda:0"
    cp_seconds = 4.76e-6 / (float(args.scs_hz) / 15e3)
    sample_rate = int(args.fft_size) * float(args.scs_hz)
    resource_grid = ResourceGrid(
        num_ofdm_symbols=int(args.num_symbols),
        fft_size=int(args.fft_size),
        subcarrier_spacing=float(args.scs_hz),
        cyclic_prefix_length=int(round(cp_seconds * sample_rate)),
        num_guard_carriers=(0, 0),
        dc_null=False,
        pilot_pattern="empty",
        pilot_ofdm_symbol_indices=None,
        device=device,
    )
    ue_panel = PanelArray(
        num_rows_per_panel=1,
        num_cols_per_panel=1,
        polarization="dual",
        polarization_type="VH",
        antenna_pattern=str(args.ue_antenna_pattern),
        carrier_frequency=float(args.carrier_frequency_hz),
        num_rows=1,
        num_cols=1,
        element_vertical_spacing=0.5,
        element_horizontal_spacing=0.5,
        device=device,
    )
    gnb_panel = PanelArray(
        num_rows_per_panel=1,
        num_cols_per_panel=2,
        polarization="dual",
        polarization_type="VH",
        antenna_pattern=str(args.gnb_antenna_pattern),
        carrier_frequency=float(args.carrier_frequency_hz),
        num_rows=1,
        num_cols=1,
        element_vertical_spacing=0.5,
        element_horizontal_spacing=0.5,
        device=device,
    )
    common = dict(
        carrier_frequency=float(args.carrier_frequency_hz),
        ut_array=ue_panel,
        bs_array=gnb_panel,
        direction="uplink",
        enable_pathloss=False,
        enable_shadow_fading=False,
        spec_version=str(args.spec_version),
        device=device,
    )
    if args.channel_type == "UMi":
        channel_model = UMi(o2i_model="low", **common)
    elif args.channel_type == "UMa":
        channel_model = UMa(o2i_model="low", **common)
    else:
        channel_model = RMa(**common)

    def refresh_topology() -> None:
        """Draw a new single-sector topology for the next batch."""
        topology = gen_single_sector_topology(
            batch_size=int(args.batch_size),
            num_ut=1,
            scenario=args.channel_type.lower(),
            min_ut_velocity=float(args.min_speed_mps),
            max_ut_velocity=float(args.max_speed_mps),
            device=device,
        )
        channel_model.set_topology(*topology)

    refresh_topology()
    generator = GenerateOFDMChannel(
        channel_model=channel_model,
        resource_grid=resource_grid,
        normalize_channel=False,
        device=device,
    )
    return generator, refresh_topology


def extract_dmrs_cfr(
    h_freq: torch.Tensor,
    *,
    fft_size: int,
    num_symbols: int,
    num_prbs: int,
    dmrs_symbol: int,
) -> torch.Tensor:
    """Extract even-comb DMRS CFR as complex ``[B,R,T,6*num_prbs]``."""
    if h_freq.ndim != 7:
        raise ValueError(f"Expected canonical 7-D CFR, got {tuple(h_freq.shape)}")
    occupied = int(num_prbs) * 12
    n_freq = int(h_freq.shape[-1])
    if n_freq == occupied:
        start = 0
    elif n_freq == int(fft_size):
        start = n_freq // 2 - occupied // 2
    else:
        raise ValueError(
            f"Expected {occupied} occupied or {fft_size} FFT bins, got {n_freq}"
        )
    h = h_freq[:, 0, :, 0, :, :, start : start + occupied]
    batch, num_rx, num_tx, symbols, _ = h.shape
    if symbols != int(num_symbols):
        raise ValueError(f"Expected {num_symbols} symbols, got {symbols}")
    h = h.reshape(batch, num_rx, num_tx, symbols, int(num_prbs), 12)
    even = torch.arange(0, 12, 2, dtype=torch.long, device=h.device)
    h = h[:, :, :, int(dmrs_symbol), :, :].index_select(-1, even)
    return h.reshape(batch, num_rx, num_tx, int(num_prbs) * DMRS_RE_PER_PRB)


def generate(args: argparse.Namespace) -> None:
    """Generate (or resume) the sharded clean-channel dataset."""
    validate_args(args)
    output_dir = args.output_dir.expanduser().resolve()
    num_dmrs_re = int(args.num_prbs) * DMRS_RE_PER_PRB
    estimate = estimate_storage_bytes(
        args.num_samples, NUM_RX, NUM_TX, num_dmrs_re, args.storage_dtype
    )
    print(
        f"Dataset: {args.num_samples:,} samples, "
        f"[{NUM_RX},{NUM_TX},{num_dmrs_re}] complex CFR, "
        f"{args.channel_type}, TR 38.901 V{args.spec_version}"
    )
    print(
        f"Storage payload: {estimate / 1e9:.2f} GB "
        f"({estimate / 2**30:.2f} GiB), dtype={args.storage_dtype}"
    )
    print(
        f"Shards: {math.ceil(args.num_samples / args.shard_size):,} x "
        f"up to {args.shard_size:,} samples"
    )
    if args.dry_run:
        return
    if not str(args.device).startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Sionna dataset generation requires an available CUDA GPU")

    output_dir.mkdir(parents=True, exist_ok=True)
    existing = [entry for entry in output_dir.iterdir() if entry.name != "manifest.json"]
    if existing and not args.resume:
        raise FileExistsError(
            f"{output_dir} is not empty; pass --resume or choose another directory"
        )
    manifest_path = output_dir / "manifest.json"
    manifest = build_manifest(args)
    shard_names = [f"shard_{i:05d}.npz" for i in range(manifest["num_shards"])]
    if args.resume and any((output_dir / n).exists() for n in shard_names) and not manifest_path.exists():
        raise ValueError(
            "Cannot resume: shards exist but manifest.json is missing, so their recipe is unknown"
        )
    if args.resume and manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            old_manifest = json.load(handle)
        # every setting that changes the stored arrays must match, or old and new shards would mix
        immutable = ("format", "format_version", "num_samples", "shard_size", "seed",
                     "channel", "antennas", "ofdm", "array_contract")
        changed = [key for key in immutable if old_manifest.get(key) != manifest.get(key)]
        if changed:
            raise ValueError(
                f"Cannot resume: settings differ from the existing manifest ({', '.join(changed)}); "
                "use the original settings or another directory"
            )
    completed = [n for n in shard_names if args.resume and (output_dir / n).exists()]

    # free space for the shards still to write (+10% write headroom)
    missing_samples = sum(
        min(int(args.shard_size), int(args.num_samples) - i * int(args.shard_size))
        for i, n in enumerate(shard_names) if n not in completed
    )
    needed = int(
        estimate_storage_bytes(missing_samples, NUM_RX, NUM_TX, num_dmrs_re, args.storage_dtype) * 1.10
    )
    free_bytes = shutil.disk_usage(output_dir).free
    if free_bytes < needed:
        raise RuntimeError(
            f"Insufficient free space: need about {needed / 1e9:.1f} GB for "
            f"{len(shard_names) - len(completed)} remaining shards including 10% write "
            f"headroom, have {free_bytes / 1e9:.1f} GB"
        )
    manifest["completed_shards"] = completed
    atomic_write_json(manifest_path, manifest)

    for shard_index in range(manifest["num_shards"]):
        shard_path = output_dir / f"shard_{shard_index:05d}.npz"
        if shard_path.name in completed:
            print(f"[{shard_index + 1}/{manifest['num_shards']}] keep {shard_path.name}")
            continue

        sample_start = shard_index * int(args.shard_size)
        shard_samples = min(
            int(args.shard_size), int(args.num_samples) - sample_start
        )
        torch.manual_seed(int(args.seed) + shard_index)
        torch.cuda.manual_seed_all(int(args.seed) + shard_index)
        # Sionna draws channels and topologies from its own generators (sionna.phy.config)
        import sionna.phy
        sionna.phy.config.seed = int(args.seed) + shard_index
        channel_generator, refresh_topology = build_sionna_generator(args)
        channel_ri = np.empty(
            storage_shape(shard_samples, NUM_RX, NUM_TX, num_dmrs_re),
            dtype=np.dtype(args.storage_dtype),
        )
        scales = np.empty(shard_samples, dtype=np.float32)

        written = 0
        batch_index = 0
        while written < shard_samples:
            if (
                batch_index > 0
                and int(args.topology_refresh_every) > 0
                and batch_index % int(args.topology_refresh_every) == 0
            ):
                refresh_topology()

            # Each generator call is an independent small-scale fading draw.
            h_freq = channel_generator(int(args.batch_size))
            h_dmrs = extract_dmrs_cfr(
                h_freq,
                fft_size=int(args.fft_size),
                num_symbols=int(args.num_symbols),
                num_prbs=int(args.num_prbs),
                dmrs_symbol=int(args.dmrs_symbol),
            )
            if h_dmrs.shape[1:] != (NUM_RX, NUM_TX, num_dmrs_re):
                raise RuntimeError(
                    f"Unexpected DMRS CFR shape {tuple(h_dmrs.shape)}"
                )
            encoded, batch_scales = encode_normalized_cfr(
                h_dmrs, args.storage_dtype
            )
            take = min(int(args.batch_size), shard_samples - written)
            channel_ri[written : written + take] = encoded[:take]
            scales[written : written + take] = batch_scales[:take]
            written += take
            batch_index += 1
            del h_freq, h_dmrs, encoded, batch_scales

        cdm_flag = balanced_cdm_flags(sample_start, shard_samples, int(args.seed))
        atomic_write_shard(shard_path, channel_ri, scales, cdm_flag)
        completed.append(shard_path.name)
        manifest["completed_shards"] = completed
        atomic_write_json(manifest_path, manifest)
        print(
            f"[{shard_index + 1}/{manifest['num_shards']}] wrote "
            f"{shard_path.name} ({shard_path.stat().st_size / 1e9:.2f} GB)"
        )

    manifest["complete"] = True
    atomic_write_json(manifest_path, manifest)
    print(f"Complete: {output_dir}")


def main() -> None:
    """Command-line entry point."""
    generate(make_parser().parse_args())


if __name__ == "__main__":
    main()