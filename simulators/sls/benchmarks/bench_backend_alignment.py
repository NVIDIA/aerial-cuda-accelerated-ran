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

"""Manual native vs gpu3gpp comparison on matched UE drops.

Collect one seed per process, then report completed backend pairs::

    uv run python benchmarks/bench_backend_alignment.py collect --out run/ --seed 0
    uv run python benchmarks/bench_backend_alignment.py report --run run/

Both arms reuse UE positions and indoor flags generated from the same seed.
Channel generation uses a fixed seed offset to avoid restarting placement's RNG.
Their channel RNGs are independent: LOS states, shadow fading, rays, and motion
need not match. Traffic is full-buffer. Differences are paired by drop, not by
identical channel realisations, and confidence intervals do not establish
statistical equivalence.

``--stage channel`` measures serving-link coupling loss, geometry SINR and
IFFT/PDP delay spread after gen_drop. ``--stage full`` also measures greedy DL
throughput; ``--csi perfect`` and ``--csi csirs`` exercise different feedback
paths. Delay spread uses signed FFT delays and includes discretisation/leakage;
these serving-link metrics alone do not validate ray parameters or Doppler.

``--o2i outdoor`` / ``indoor`` force the corresponding flags and the GPU drop's
indoor ratio. ``match`` retains the placement's mixed indoor flags. The adapter
passes per-UE outdoor indicators; support for them during loss generation is a
property of the installed gpu3gppchan wheel, which must be recorded with results.

Run directories record configuration and package/source metadata and reject
incompatible resumptions. One seed per process bounds CUDA/CuPy allocations;
``--backends`` permits collecting each arm separately with the same settings.
``--device`` controls native compute and returned tensor placement; gpu3gpp
always computes on CUDA. Both arms use float32 and native defaults to Rel-19.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast
from urllib.parse import unquote, urlsplit

import numpy as np
import torch

import aerial_sls as sls

if TYPE_CHECKING:
    from aerial_sls.channel.gpu3gpp.channel import (
        Gpu3gppChannel,
        _ExternalConfig,
        _SimulationConfig,
        _SystemConfig,
    )
    from aerial_sls.geometry.ue import UePlacement
    from aerial_sls.channel.model import ChannelDrop


class _ChannelMetrics(TypedDict):
    coupling_loss: np.ndarray
    geometry_sinr: np.ndarray
    delay_spread_ns: np.ndarray


BACKENDS = ("native", "gpu3gpp")
_METRICS = ("coupling_loss", "geometry_sinr", "delay_spread_ns")
_O2I_FILE = "o2i.txt"
_METADATA_FILE = "metadata.json"
_CHANNEL_SEED_OFFSET = 100003


def _stamp_metadata(args: argparse.Namespace) -> None:
    """Record settings and installed packages before appending any samples."""
    root = Path(__file__).resolve().parents[1]
    config = {
        key: getattr(args, key)
        for key in (
            "stage",
            "o2i",
            "bandwidth_mhz",
            "ues_cell",
            "slots",
            "num_tiers",
            "device",
            "release",
            "csi",
            "ue_speed_kmh",
            "wrap_around",
            "carrier_frequency_ghz",
        )
    }
    config.update(
        dtype="float32",
        bs_ant=[4, 8],
        bs_subarray=[1, 1],
        ue_ant=[1, 2],
        isd_m=500.0,
        subcarrier_spacing_khz=30,
        traffic="full_buffer",
        scheduler="greedy",
    )
    packages: dict[str, dict[str, Any]] = {}
    for name in ("torch", "numpy", "cupy-cuda13x", "gpu3gppchan"):
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        packages[name] = {"version": dist.version}
        direct_url = dist.read_text("direct_url.json")
        if direct_url:
            packages[name]["direct_url"] = json.loads(direct_url)
            source = urlsplit(packages[name]["direct_url"]["url"])
            archive = Path(unquote(source.path))
            if source.scheme == "file" and archive.is_file():
                with archive.open("rb") as fh:
                    packages[name]["archive_sha256"] = hashlib.file_digest(fh, "sha256").hexdigest()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    source_diff = subprocess.check_output(["git", "diff", "HEAD", "--", "src"], cwd=root)
    metadata = {
        "schema": 2,
        "config": config,
        "seed_strategy": {
            "placement_seed": "seed",
            "channel_seed": "(seed + channel_seed_offset) % 2**64",
            "channel_seed_offset": _CHANNEL_SEED_OFFSET,
        },
        "revision": revision,
        "source_diff_sha256": hashlib.sha256(source_diff).hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    path = Path(args.out) / _METADATA_FILE
    if path.exists():
        if json.loads(path.read_text()) != metadata:
            raise SystemExit(
                f"{args.out} has different configuration or environment; use a fresh directory."
            )
    elif (Path(args.out) / "summary.csv").exists():
        raise SystemExit(f"{args.out} lacks {_METADATA_FILE}; use a fresh directory.")
    else:
        path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def _read_o2i(out_dir: str) -> str | None:
    """The O2I mode a run directory was collected under, or None if unstamped."""
    path = os.path.join(out_dir, _O2I_FILE)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return fh.read().strip()


def _stamp_o2i(out_dir: str, o2i: str) -> None:
    """Stamp the run directory with its mode, or refuse if it holds another one.

    Resumption keys on ``(seed, backend)``, which carries no mode -- so a second
    mode collected into a finished directory would skip every seed silently and
    be reported under the wrong name. Refusing is the only safe answer, and an
    unstamped directory with rows already in it is a mode we cannot know.
    """
    path = os.path.join(out_dir, _O2I_FILE)
    found = _read_o2i(out_dir)
    if found == o2i:
        return
    if found is not None:
        raise SystemExit(f"{out_dir} is an --o2i {found} run; refusing to add --o2i {o2i} rows.")
    if os.path.exists(os.path.join(out_dir, "summary.csv")):
        raise SystemExit(
            f"{out_dir} predates {_O2I_FILE} and its mode is unknown; refusing to add "
            f"--o2i {o2i} rows. Collect into a fresh directory, or write the mode into "
            f"{path} if you know it."
        )
    with open(path, "w") as fh:
        fh.write(o2i + "\n")


def _free() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    with contextlib.suppress(Exception):
        import cupy

        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()


@contextlib.contextmanager
def _pin_gpu3gpp_indoor_ratio(ratio: float) -> Generator[None]:
    """Set the GPU drop's indoor ratio for all-outdoor/all-indoor runs."""
    from aerial_sls.channel.gpu3gpp.channel import Gpu3gppChannel

    original = Gpu3gppChannel._build_configs

    def patched(
        self: Gpu3gppChannel,
        ue_placement: UePlacement,
        bs_position: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[_SimulationConfig, _SystemConfig, object, _ExternalConfig, int, int, int, list[int]]:
        out = original(self, ue_placement, bs_position, generator=generator)
        setattr(out[1], "force_indoor_ratio", ratio)
        return out

    Gpu3gppChannel._build_configs = patched
    try:
        yield
    finally:
        Gpu3gppChannel._build_configs = original


def _rms_delay_spread_ns(h_cell: torch.Tensor, ts: float) -> float:
    """RMS delay spread [ns] of one link's CFR, via the power delay profile.

    Bins at or beyond N/2 are negative delays, so leakage just below zero does
    not look like a late echo. Long absolute delays can wrap under this
    convention; finite-band sampling and leakage also affect the estimate.
    """
    pdp = torch.fft.ifft(h_cell, dim=0).abs().pow(2).sum(dim=(1, 2)).double()
    n = pdp.numel()
    k = torch.arange(n, dtype=torch.float64, device=pdp.device)
    tau = torch.where(k < n / 2, k, k - n) * ts
    p = pdp / pdp.sum()
    mean = (p * tau).sum()
    var = (p * tau.pow(2)).sum() - mean.pow(2)
    return float(var.clamp(min=0).sqrt() * 1e9)


def _build(backend: str, args: argparse.Namespace) -> sls.Simulation:
    scene = sls.Scene(
        num_tiers=args.num_tiers,
        num_ues_cell=args.ues_cell,
        ue_speed_kmh=args.ue_speed_kmh,
        wrap_around=args.wrap_around,
        carrier_frequency_ghz=args.carrier_frequency_ghz,
        bs_ant=(4, 8),
        bs_subarray=(1, 1),
    )
    scene.drop_ues(seed=args.seed, runtime=sls.RuntimeContext(device="cpu", dtype=torch.float32))
    if args.o2i == "outdoor":
        cast("UePlacement", scene.ues).is_ue_outdoor[:] = True
    elif args.o2i == "indoor":
        cast("UePlacement", scene.ues).is_ue_outdoor[:] = False
    return sls.Simulation(
        scene,
        channel=sls.Channel(backend=backend, model="UMa", release=args.release),
        runtime=sls.RuntimeContext(device=args.device, dtype=torch.float32),
        csi=sls.Csi(type=args.csi),
        phy=sls.Phy(bandwidth_mhz=args.bandwidth_mhz),
    )


def _channel_metrics(sim: sls.Simulation) -> _ChannelMetrics:
    drop = cast("ChannelDrop", sim.drop)
    params = sim.build_params()
    ts = 1.0 / (params.size_fft * params.scs_khz * 1e3)
    serving = drop.serving_cell

    h = drop.H  # collect() asks gen_drop to keep it

    coupling = cast("torch.Tensor", drop.coupling_loss)[serving, torch.arange(serving.numel())]
    spread = np.array(
        [_rms_delay_spread_ns(h[u][int(serving[u])], ts) for u in range(serving.numel())]
    )
    return {
        "coupling_loss": coupling.cpu().numpy().astype(np.float64),
        "geometry_sinr": drop.geometry_sinr.cpu().numpy().astype(np.float64),
        "delay_spread_ns": spread,
    }


def _throughput(sim: sls.Simulation, slots: int) -> dict[str, float]:
    res = sim.run(num_slots=slots)
    window = slots * sim.build_params().slot_duration
    ue = res.user_tbs.squeeze(0) / window / 1e6
    return {
        "cell_mbps": float(res.cell_tbs.sum(-1).squeeze(0).mean() / window / 1e6),
        "ue_p5": float(ue.quantile(0.05)),
        "ue_p50": float(ue.quantile(0.50)),
        "ue_p95": float(ue.quantile(0.95)),
    }


def collect(args: argparse.Namespace) -> None:
    """Append one seed's requested backend samples to a compatible run directory.

    Args:
        args: Parsed collect options, including output directory and seed.
    """
    os.makedirs(args.out, exist_ok=True)
    _stamp_metadata(args)
    _stamp_o2i(args.out, args.o2i)
    csv_path = os.path.join(args.out, "summary.csv")
    fields = [
        "seed",
        "placement_seed",
        "channel_seed",
        "backend",
        *(f"{m}_p50" for m in _METRICS),
        "cell_mbps",
        "ue_p5",
        "ue_p50",
        "ue_p95",
    ]

    done: set[tuple[str, str]] = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as fh:
            done = {(r["seed"], r["backend"]) for r in csv.DictReader(fh)}

    channel_seed = (args.seed + _CHANNEL_SEED_OFFSET) % (1 << 64)
    with open(csv_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if fh.tell() == 0:
            writer.writeheader()
        for backend in dict.fromkeys(args.backends):
            if (str(args.seed), backend) in done:
                continue
            ratio = {"outdoor": 0.0, "indoor": 1.0}.get(args.o2i)
            ctx = (
                _pin_gpu3gpp_indoor_ratio(ratio)
                if backend == "gpu3gpp" and ratio is not None
                else contextlib.nullcontext()
            )
            with ctx:
                sim = _build(backend, args)
                sim.gen_drop(seed=channel_seed, keep_channel=True)
                chan = _channel_metrics(sim)
                row = {
                    "seed": args.seed,
                    "placement_seed": args.seed,
                    "channel_seed": channel_seed,
                    "backend": backend,
                }
                row |= {f"{m}_p50": float(np.median(chan[m])) for m in _METRICS}
                if args.stage == "full":
                    row |= _throughput(sim, args.slots)
                np.savez_compressed(
                    os.path.join(args.out, f"raw_s{args.seed}_{backend}.npz"),
                    coupling_loss=chan["coupling_loss"],
                    geometry_sinr=chan["geometry_sinr"],
                    delay_spread_ns=chan["delay_spread_ns"],
                    placement_seed=args.seed,
                    channel_seed=np.uint64(channel_seed),
                    serving_cell=cast("ChannelDrop", sim.drop).serving_cell.cpu().numpy(),
                    ue_position=cast("UePlacement", sim.scene.ues).ue_position.cpu().numpy(),
                    is_ue_outdoor=cast("UePlacement", sim.scene.ues).is_ue_outdoor[0].cpu().numpy(),
                )
                writer.writerow(row)
                fh.flush()
                del sim
                _free()
            print(f"seed {args.seed} {backend}: " + " ".join(f"{k}={v}" for k, v in row.items()))


def _paired_stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Mean paired difference (b - a) with a 95% CI from the paired standard error."""
    d = b - a
    n = d.size
    mean = float(d.mean())
    if n < 2:
        return mean, math.nan, math.nan
    se = float(d.std(ddof=1) / math.sqrt(n))
    return mean, mean - 1.96 * se, mean + 1.96 * se


def _median_ci(d: np.ndarray, iters: int = 20000, seed: int = 0) -> tuple[float, float, float]:
    """Median paired difference with a bootstrap 95% CI.

    The paired differences are not Gaussian -- a few seeds sit far out on either
    side -- so the mean's standard-error interval is the wrong summary for the
    typical seed. Bootstrapping the median says where the middle actually is and
    how well it is pinned down.
    """
    med = float(np.median(d))
    if d.size < 2:
        return med, math.nan, math.nan
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(d, size=(iters, d.size), replace=True), axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return med, float(lo), float(hi)


def _pooled(out_dir: str, seeds: list[str], backend: str, metric: str) -> np.ndarray:
    samples = []
    for seed in seeds:
        with np.load(os.path.join(out_dir, f"raw_s{seed}_{backend}.npz")) as raw:
            samples.append(raw[metric])
    return np.concatenate(samples)


def _relative_difference(nat: np.ndarray, cu: np.ndarray) -> np.ndarray:
    """Percentage differences for pairs with a positive native denominator."""
    valid = (nat > 0) & np.isfinite(nat) & np.isfinite(cu)
    return 100.0 * (cu[valid] - nat[valid]) / nat[valid]


def report(args: argparse.Namespace) -> None:
    """Print per-drop differences and pooled distributions for completed pairs.

    Args:
        args: Parsed report options containing run directory and plot flag.
    """
    csv_path = os.path.join(args.run, "summary.csv")
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))

    by_seed: dict[str, dict[str, dict[str, str]]] = {}
    for r in rows:
        if r["backend"] in by_seed.get(r["seed"], {}):
            raise SystemExit(f"Duplicate sample: seed={r['seed']} backend={r['backend']}")
        by_seed.setdefault(r["seed"], {})[r["backend"]] = r
    paired = sorted((s for s, v in by_seed.items() if set(v) >= set(BACKENDS)), key=int)
    if not paired:
        raise SystemExit("No completed native/gpu3gpp seed pairs to report.")
    mode = _read_o2i(args.run)
    print(f"o2i mode: {mode or f'unrecorded -- copy {_O2I_FILE} in when merging directories'}")
    print(f"paired seeds: {len(paired)} (unpaired seeds omitted: {len(by_seed) - len(paired)})")
    metadata_path = Path(args.run) / _METADATA_FILE
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        print(f"configuration: {json.dumps(metadata['config'], sort_keys=True)}")
        print(f"revision: {metadata['revision']}; environment: {metadata_path}")
    else:
        print(
            "Configuration/environment unrecorded: historical results require external provenance."
        )
    print("Differences are gpu3gpp minus native; channel rows compare per-drop medians.\n")

    hdr = f"{'metric':<20}{'nat mean':>10}{'cu mean':>10}{'d mean':>9}{'95% CI':>19}"
    print(hdr + f"{'d median':>10}{'95% CI (boot)':>20}")
    print("-" * 98)

    def emit(label: str, nat: np.ndarray, cu: np.ndarray) -> None:
        mean, lo, hi = _paired_stats(nat, cu)
        med, mlo, mhi = _median_ci(cu - nat)
        ci = f"[{lo:+.3f}, {hi:+.3f}]" if not math.isnan(lo) else "n/a"
        mci = f"[{mlo:+.3f}, {mhi:+.3f}]" if not math.isnan(mlo) else "n/a"
        star = "" if math.isnan(lo) or (lo <= 0.0 <= hi) else " *"
        print(
            f"{label:<20}{nat.mean():>10.3f}{cu.mean():>10.3f}{mean:>+9.3f}{ci:>19}"
            f"{med:>+10.3f}{mci:>20}{star}"
        )

    for metric in _METRICS:
        col = f"{metric}_p50"
        nat = np.array([float(by_seed[s]["native"][col]) for s in paired])
        cu = np.array([float(by_seed[s]["gpu3gpp"][col]) for s in paired])
        emit(metric, nat, cu)

    for metric in ("cell_mbps", "ue_p5", "ue_p50", "ue_p95"):
        vals = [by_seed[s]["native"].get(metric) for s in paired]
        if not vals or not vals[0]:
            continue
        nat = np.array([float(by_seed[s]["native"][metric]) for s in paired])
        cu = np.array([float(by_seed[s]["gpu3gpp"][metric]) for s in paired])
        emit(metric, nat, cu)
        rel = _relative_difference(nat, cu)
        if rel.size != nat.size:
            print(f"  relative difference omits {nat.size - rel.size} zero/non-finite native pairs")
        if not rel.size:
            continue
        mean, lo, hi = _paired_stats(np.zeros_like(rel), rel)
        med, mlo, mhi = _median_ci(rel)
        print(
            f"{'  -> relative %':<20}{'':>10}{'':>10}{mean:>+9.2f}{f'[{lo:+.2f}, {hi:+.2f}]':>19}"
            f"{med:>+10.2f}{f'[{mlo:+.2f}, {mhi:+.2f}]':>20}"
        )

    print("\n* = approximate 95% CI of the mean difference excludes zero.")
    print("A CI containing zero does not establish equivalence; UEs within a drop are correlated.")

    print("\nPooled per-UE distributions (all seeds, all UEs):")
    print(f"{'metric':<20}{'arm':>8}{'p5':>10}{'p25':>10}{'p50':>10}{'p75':>10}{'p95':>10}")
    print("-" * 78)
    for metric in _METRICS:
        pools = {}
        for backend in BACKENDS:
            pools[backend] = np.sort(_pooled(args.run, paired, backend, metric))
            q = np.quantile(pools[backend], [0.05, 0.25, 0.5, 0.75, 0.95])
            print(f"{metric if backend == BACKENDS[0] else '':<20}{backend:>8}", end="")
            print("".join(f"{v:>10.2f}" for v in q))
        nat, cu = pools["native"], pools["gpu3gpp"]
        support = np.concatenate([nat, cu])
        ks = np.max(
            np.abs(
                np.searchsorted(nat, support, side="right") / nat.size
                - np.searchsorted(cu, support, side="right") / cu.size
            )
        )
        print(f"  samples/arm: {nat.size}/{cu.size}; descriptive pooled KS: {ks:.4f}")

    if args.plot:
        _plot(args.run, paired, by_seed)


def _plot(out_dir: str, paired: list[str], by_seed: dict[str, dict[str, dict[str, str]]]) -> None:
    """CDF overlays per channel metric plus paired per-seed throughput deltas."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "coupling_loss": "serving coupling loss [dB]",
        "geometry_sinr": "geometry SINR [dB]",
        "delay_spread_ns": "RMS delay spread [ns]",
    }
    colours = {"native": "#1f77b4", "gpu3gpp": "#d62728"}

    fig, axes = plt.subplots(1, 4, figsize=(22, 4.6))
    for ax, metric in zip(axes[:3], _METRICS, strict=True):
        for backend in BACKENDS:
            pool = np.sort(_pooled(out_dir, paired, backend, metric))
            ax.plot(
                pool,
                np.arange(1, pool.size + 1) / pool.size,
                label=f"{backend} (p50 {np.median(pool):.2f})",
                color=colours[backend],
                lw=1.8,
                alpha=0.85,
            )
        ax.set_xlabel(labels[metric])
        ax.set_ylabel("CDF")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)
        if metric == "delay_spread_ns":
            ax.set_xscale("log")
        ax.set_title(labels[metric].split(" [")[0])

    # Paired per-seed relative throughput deltas: one point per seed, so the
    # spread here is seed-to-seed variation, not UE-to-UE.
    ax = axes[3]
    throughput_metrics = [
        m for m in ("cell_mbps", "ue_p5", "ue_p50", "ue_p95") if by_seed[paired[0]]["native"].get(m)
    ]
    data = []
    tp = []
    for metric in throughput_metrics:
        nat = np.array([float(by_seed[s]["native"][metric]) for s in paired])
        cu = np.array([float(by_seed[s]["gpu3gpp"][metric]) for s in paired])
        relative = _relative_difference(nat, cu)
        if relative.size:
            data.append(relative)
            tp.append(metric)
    if data:
        ax.axhline(0, color="k", lw=1)
        bp = ax.boxplot(
            data,
            tick_labels=[m.replace("_mbps", "").replace("ue_", "UE ") for m in tp],
            showmeans=True,
            widths=0.55,
        )
        for i, d in enumerate(data, start=1):
            ax.plot(
                np.full(d.size, i) + (np.random.default_rng(i).random(d.size) - 0.5) * 0.22,
                d,
                ".",
                ms=3,
                alpha=0.35,
                color="#555",
            )
        del bp
        ax.set_ylabel("gpu3gpp vs native [%]")
        ax.set_title("throughput, paired per seed")
        ax.grid(alpha=0.3, axis="y")

    fig.suptitle(
        f"native vs gpu3gpp — {len(paired)} paired seeds, "
        f"o2i={_read_o2i(out_dir) or 'unrecorded'}, matched 4x8 antenna",
        fontsize=13,
    )
    fig.tight_layout()
    path = os.path.join(out_dir, "alignment.png")
    fig.savefig(path, dpi=140)
    print(f"\nwrote {path}")


def main() -> None:
    """Parse manual collection or reporting options and run the selected stage."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="run both backends on one seed")
    c.add_argument("--out", required=True)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--stage", choices=("channel", "full"), default="channel")
    c.add_argument("--o2i", choices=("outdoor", "indoor", "match"), default="outdoor")
    c.add_argument("--bandwidth-mhz", type=int, default=50)
    c.add_argument("--ues-cell", type=int, default=2)
    c.add_argument("--slots", type=int, default=20)
    c.add_argument("--num-tiers", type=int, default=1)
    c.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    c.add_argument("--release", type=int, choices=(18, 19), default=19)
    c.add_argument("--csi", choices=("perfect", "csirs"), default="perfect")
    c.add_argument("--ue-speed-kmh", type=float, default=3.0)
    c.add_argument("--wrap-around", action=argparse.BooleanOptionalAction, default=False)
    c.add_argument("--carrier-frequency-ghz", type=float, default=3.5)
    c.add_argument("--backends", nargs="+", choices=BACKENDS, default=BACKENDS)
    c.set_defaults(func=collect)

    r = sub.add_parser("report", help="aggregate a finished run")
    # --out is an input here, not an output; kept as an alias so existing
    # invocations and notes still work.
    r.add_argument("--run", "--out", dest="run", required=True, help="directory collect wrote to")
    r.add_argument("--plot", action="store_true", help="also write alignment.png")
    r.set_defaults(func=report)

    args = ap.parse_args()
    if args.cmd == "collect" and (
        args.slots < 1
        or args.ues_cell < 1
        or args.num_tiers < 0
        or not math.isfinite(args.ue_speed_kmh)
        or args.ue_speed_kmh < 0
        or not math.isfinite(args.carrier_frequency_ghz)
        or args.carrier_frequency_ghz <= 0
    ):
        ap.error(
            "slots/ues-cell and carrier frequency must be positive; "
            "num-tiers and UE speed must be non-negative; all values must be finite"
        )
    args.func(args)


if __name__ == "__main__":
    main()
