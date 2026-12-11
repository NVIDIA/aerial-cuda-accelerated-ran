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

"""Channel-model runtime + memory **scaling sweep** across backends and devices.

The all-pairs channel architecture (``gen_drop`` builds H for *every* cell×UE
pair) grows as ``num_cells² × num_ues_cell × fft × rx × tx``, so it hits a memory
wall as the layout scales up. Pushing to that wall crashes the process — a host
(CPU) RAM exhaustion is a ``SIGKILL`` (exit 137) that **cannot** be caught
in-process, so an in-notebook sweep would take the whole kernel down. We
therefore run **each (backend, device, cell-count) combo in its own
subprocess**: the parent reads each child's exit code and stdout, records the
result (including OOM), and moves on regardless of how the child died.

Backends × devices swept:
  * **native**  — CPU and CUDA
  * **gpu3gpp**  — CUDA only (CUDA + cupy package)

Cell counts via ``num_tiers``: ``0`` → 3 cells, ``1`` → 21 cells, ``2`` → 57
cells, at ``num_ues_cell=10`` and ``Phy(bandwidth_mhz=10)`` (FFT 512).

Per combo we measure: ``gen_drop`` time [s], per-slot (``gen_slot``) time [ms]
(avg of 5 slots after a warm-up), peak CPU RSS [MB]
(``resource.getrusage``), and peak GPU memory [MB]
(``torch.cuda.max_memory_allocated`` for native-GPU; cupy default-pool
``total_bytes`` for gpu3gpp).

Usage
-----
    # parent: spawn all combos, collect + print + save the table
    uv run python benchmarks/bench_channel_scaling.py

    # child: run ONE combo (internal; the parent invokes this per combo)
    uv run python benchmarks/bench_channel_scaling.py --child <backend> <device> <num_tiers>

Some combos are *expected* to OOM at higher tiers — that is recorded as a row
with ``status=OOM``, not a crash of the parent.
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import resource
import subprocess
import sys
import time

# ── sweep definition ───────────────────────────────────────────────────────
NUM_UES_CELL = 10
BANDWIDTH_MHZ = 10  # FFT 512
TIERS = [0, 1, 2]  # 3, 21, 57 cells
N_BENCH_SLOTS = 5  # per-slot time averaged over this many slots (after warm-up)

# Per-child heap (data-segment) cap [GB]. Set BELOW the host RAM so a runaway
# CPU combo's heap allocation fails as a catchable ``MemoryError`` in the child
# (→ clean "OOM") rather than the kernel OOM-killer SIGKILLing it. We cap
# ``RLIMIT_DATA`` (the heap), NOT ``RLIMIT_AS`` (virtual address space): CUDA and
# torch reserve tens of GB of *virtual* AS at import, so an AS cap would kill the
# GPU paths on import. The parent additionally detects exit-137 (SIGKILL) as OOM
# for cases the soft cap doesn't catch, and persists results after every combo.
# 0 disables the cap. Only applied to CPU combos (GPU combos cap on VRAM).
CHILD_MEM_CAP_GB = 14.0

# (backend, device) combos. gpu3gpp is CUDA-only.
COMBOS = [
    ("native", "cpu"),
    ("native", "cuda"),
    ("gpu3gpp", "cuda"),
]

# Sentinels the child prints so the parent can parse one clean line.
_RESULT_PREFIX = "RESULT_JSON "
_OOM_PREFIX = "OOM_JSON "


def _cells_for_tiers(num_tiers: int) -> int:
    num_sites = 1 + num_tiers * (num_tiers + 1) // 2 * 6
    return 3 * num_sites


# ════════════════════════════════════════════════════════════════════════════
# CHILD — runs exactly one (backend, device, num_tiers) combo.
# ════════════════════════════════════════════════════════════════════════════
def _rss_mb() -> float:
    """Process peak resident set size [MB] (ru_maxrss is KB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _run_child(backend: str, device: str, num_tiers: int) -> int:
    # Cap the child's heap (RLIMIT_DATA) on CPU combos so a host-RAM blow-up
    # surfaces as a catchable MemoryError instead of a kernel SIGKILL. GPU combos
    # keep the heap uncapped (CUDA/torch host-side bookkeeping can be large and
    # they cap on VRAM instead). Only the soft limit is lowered.
    if CHILD_MEM_CAP_GB > 0 and device == "cpu":
        cap = int(CHILD_MEM_CAP_GB * 1024**3)
        _soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
        with contextlib.suppress(ValueError, OSError):
            new_soft = cap if hard == resource.RLIM_INFINITY else min(cap, hard)
            resource.setrlimit(resource.RLIMIT_DATA, (new_soft, hard))

    import torch

    from aerial_sls import (
        Channel,
        Csi,
        Harq,
        Phy,
        Scene,
        Scheduler,
        Traffic,
        RuntimeContext,
    )

    from aerial_sls.api._params_builder import build_params

    # gpu3gpp computes through CuPy while its returned tensors stay on CPU.
    torch_device = "cpu" if backend == "gpu3gpp" else device
    runtime = RuntimeContext(device=torch_device)

    # ``is_cuda`` here means "torch tensors live on cuda" (native-GPU).
    is_cuda = torch_device == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    cupy_pool = None
    if backend == "gpu3gpp":
        import cupy as cp

        cupy_pool = cp.get_default_memory_pool()
        cupy_pool.free_all_blocks()

    from aerial_sls.geometry.sites import place_base_station_sites
    from aerial_sls.geometry.ue import place_user_equipment
    from aerial_sls.shared.math import make_generator

    p = build_params(
        scene=Scene(num_tiers=num_tiers, num_ues_cell=NUM_UES_CELL),
        runtime=runtime,
        phy=Phy(bandwidth_mhz=BANDWIDTH_MHZ),
        channel=Channel(backend=backend),
        csi=Csi(),
        harq=Harq(),
        scheduler=Scheduler(),
        traffic=Traffic(),
        build_codebook=False,
        build_phy=False,
    )
    bs_pos = place_base_station_sites(p.num_tiers, p.isd, runtime=runtime)
    placement = place_user_equipment(p, bs_pos, generator=make_generator(10000, device="cpu"))

    meta = {
        "backend": backend,
        "device": device,
        "num_tiers": num_tiers,
        "cells": int(p.num_cells),
        "ues": int(p.num_ues),
    }

    # Build the model for the requested backend.
    if backend == "native":
        from aerial_sls.channel.native.uma import NativeUMaModel

        model = NativeUMaModel.from_params(p)
    elif backend == "gpu3gpp":
        from aerial_sls.channel.gpu3gpp.channel import Gpu3gppChannel

        model = Gpu3gppChannel.from_params(p)
    else:
        raise ValueError(backend)

    gen = make_generator(42, device="cpu")

    try:
        t0 = time.perf_counter()
        drop = model.gen_drop(placement, bs_pos, generator=gen)
        if is_cuda:
            torch.cuda.synchronize()
        gen_drop_s = time.perf_counter() - t0

        # Warm-up slot (first call pays JIT / alloc cost), then time N slots.
        model.gen_slot(drop.states, 1)
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for islot in range(2, 2 + N_BENCH_SLOTS):
            model.gen_slot(drop.states, islot)
        if is_cuda:
            torch.cuda.synchronize()
        per_slot_ms = (time.perf_counter() - t0) / N_BENCH_SLOTS * 1e3
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        # GPU OOM (torch) or an out-of-memory RuntimeError. Two flavours:
        #  - CUDA: "... out of memory ..." from the CUDA allocator.
        #  - CPU:  "DefaultCPUAllocator: can't allocate memory ... Cannot
        #          allocate memory" — what the RLIMIT_DATA heap cap turns a host
        #          blow-up into (torch wraps the failed malloc as RuntimeError,
        #          not Python MemoryError).
        msg = str(exc).lower()
        oom_markers = ("out of memory", "can't allocate memory", "cannot allocate memory")
        if isinstance(exc, RuntimeError) and not any(m in msg for m in oom_markers):
            raise
        reason = "cuda_oom" if is_cuda else "host_oom_caught"
        print(_OOM_PREFIX + json.dumps({**meta, "reason": reason}), flush=True)
        return 0
    except MemoryError as exc:
        # Distinguish the dense CUDA guard from host allocation failures.
        refused = "GPU memory" in str(exc)
        reason = "cuda_dense_refused" if refused else "host_oom_caught"
        print(_OOM_PREFIX + json.dumps({**meta, "reason": reason}), flush=True)
        return 0
    except Exception as exc:  # cupy OutOfMemoryError lives in its own module
        if type(exc).__name__ == "OutOfMemoryError":
            print(_OOM_PREFIX + json.dumps({**meta, "reason": "cupy_oom"}), flush=True)
            return 0
        raise

    # Peak memory.
    gpu_mb = 0.0
    if backend == "gpu3gpp" and cupy_pool is not None:
        gpu_mb = cupy_pool.total_bytes() / 1024.0**2
    elif is_cuda:
        gpu_mb = torch.cuda.max_memory_allocated() / 1024.0**2
    rss_mb = _rss_mb()

    result = {
        **meta,
        "gen_drop_s": gen_drop_s,
        "per_slot_ms": per_slot_ms,
        "cpu_rss_mb": rss_mb,
        "gpu_mb": gpu_mb,
        "status": "OK",
    }
    print(_RESULT_PREFIX + json.dumps(result), flush=True)
    # Avoid noisy interpreter-shutdown errors from gpu3gpp/cupy.
    sys.stdout.flush()
    return 0


# ════════════════════════════════════════════════════════════════════════════
# PARENT — spawn one subprocess per combo, collect results (incl. OOM).
# ════════════════════════════════════════════════════════════════════════════
def _has_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def _spawn(backend: str, device: str, num_tiers: int) -> dict:
    """Run one combo in a fresh subprocess; return its result row (incl. OOM)."""
    cells = _cells_for_tiers(num_tiers)
    ues = cells * NUM_UES_CELL
    base = {
        "backend": backend,
        "device": device,
        "num_tiers": num_tiers,
        "cells": cells,
        "ues": ues,
    }
    cmd = [sys.executable, "-u", __file__, "--child", backend, device, str(num_tiers)]
    print(
        f"  → {backend:7} {device:4} tiers={num_tiers} ({cells} cells, {ues} UEs) …",
        end="",
        flush=True,
    )
    t0 = time.perf_counter()
    # check=False: a child that OOMs is a recorded row, not a failure of the sweep.
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - t0

    result_line = None
    oom_line = None
    for line in proc.stdout.splitlines():
        if line.startswith(_RESULT_PREFIX):
            result_line = line[len(_RESULT_PREFIX) :]
        elif line.startswith(_OOM_PREFIX):
            oom_line = line[len(_OOM_PREFIX) :]

    if result_line is not None:
        row = json.loads(result_line)
        print(
            f" OK  gen_drop={row['gen_drop_s']:.2f}s  "
            f"slot={row['per_slot_ms']:.1f}ms  "
            f"rss={row['cpu_rss_mb']:.0f}MB  gpu={row['gpu_mb']:.0f}MB  "
            f"[{wall:.0f}s]",
            flush=True,
        )
        return row

    # No OK result. Either a clean OOM report, exit-137 (host SIGKILL), or error.
    if oom_line is not None:
        info = json.loads(oom_line)
        print(f" OOM ({info.get('reason', '?')})  [{wall:.0f}s]", flush=True)
        return {
            **base,
            "gen_drop_s": None,
            "per_slot_ms": None,
            "cpu_rss_mb": None,
            "gpu_mb": None,
            "status": "OOM",
        }

    if proc.returncode in (-9, 137):
        # SIGKILL — host-RAM OOM (the OOM-killer), uncatchable in-process.
        print(f" OOM (host SIGKILL, exit 137)  [{wall:.0f}s]", flush=True)
        return {
            **base,
            "gen_drop_s": None,
            "per_slot_ms": None,
            "cpu_rss_mb": None,
            "gpu_mb": None,
            "status": "OOM",
        }

    # Unexpected failure — record as ERROR and surface stderr tail for debugging.
    tail = "\n".join(proc.stderr.splitlines()[-15:])
    print(f" ERROR (exit {proc.returncode})  [{wall:.0f}s]\n{tail}", flush=True)
    return {
        **base,
        "gen_drop_s": None,
        "per_slot_ms": None,
        "cpu_rss_mb": None,
        "gpu_mb": None,
        "status": f"ERROR({proc.returncode})",
    }


def _fmt(v, spec):
    return "—" if v is None else format(v, spec)


def _print_table(rows: list[dict]) -> None:
    hdr = (
        f"{'cells':>5}  {'UEs':>4}  {'backend':7}  {'device':4}  "
        f"{'gen_drop[s]':>11}  {'per-slot[ms]':>12}  {'CPU RSS[MB]':>11}  "
        f"{'GPU[MB]':>8}  {'status':>10}"
    )
    print("\n" + "=" * len(hdr))
    print("SCALING SWEEP RESULTS")
    print("=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['cells']:>5}  {r['ues']:>4}  {r['backend']:7}  {r['device']:4}  "
            f"{_fmt(r['gen_drop_s'], '11.3f')}  {_fmt(r['per_slot_ms'], '12.2f')}  "
            f"{_fmt(r['cpu_rss_mb'], '11.0f')}  {_fmt(r['gpu_mb'], '8.0f')}  "
            f"{r['status']:>10}"
        )
    print("=" * len(hdr))


def _save(rows: list[dict]) -> pathlib.Path:
    """Persist the (possibly partial) results to scaling.json for the notebook."""
    out_dir = (
        pathlib.Path(__file__).resolve().parents[1] / "docs/tutorials/channel_gap_analysis_files"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "scaling.json"
    out_path.write_text(
        json.dumps(
            {
                "config": {
                    "num_ues_cell": NUM_UES_CELL,
                    "bandwidth_mhz": BANDWIDTH_MHZ,
                    "fft": 512,
                    "tiers": TIERS,
                    "n_bench_slots": N_BENCH_SLOTS,
                },
                "rows": rows,
            },
            indent=2,
        )
    )
    return out_path


def _run_parent() -> int:
    has_cuda = _has_cuda()
    print(f"CUDA available: {has_cuda}")
    if has_cuda:
        import torch

        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}  ({props.total_memory / 1e9:.1f} GB)")
    print(
        f"Sweep: tiers={TIERS} → "
        f"{[_cells_for_tiers(t) for t in TIERS]} cells, "
        f"num_ues_cell={NUM_UES_CELL}, fft=512 (bw {BANDWIDTH_MHZ} MHz)\n"
    )

    rows: list[dict] = []
    for backend, device in COMBOS:
        if device == "cuda" and not has_cuda:
            print(f"  → {backend:7} cuda  SKIPPED (no GPU)", flush=True)
            for t in TIERS:
                cells = _cells_for_tiers(t)
                rows.append(
                    {
                        "backend": backend,
                        "device": device,
                        "num_tiers": t,
                        "cells": cells,
                        "ues": cells * NUM_UES_CELL,
                        "gen_drop_s": None,
                        "per_slot_ms": None,
                        "cpu_rss_mb": None,
                        "gpu_mb": None,
                        "status": "SKIP(no GPU)",
                    }
                )
            _save(rows)
            continue
        for t in TIERS:
            rows.append(_spawn(backend, device, t))
            # Persist after *every* combo so a parent death (e.g. a child host-OOM
            # severe enough to perturb the whole group) never loses prior results.
            _save(rows)

    _print_table(rows)
    out_path = _save(rows)
    print(f"\nSaved → {out_path}")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "--child":
        backend, device, num_tiers = argv[2], argv[3], int(argv[4])
        return _run_child(backend, device, num_tiers)
    return _run_parent()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
