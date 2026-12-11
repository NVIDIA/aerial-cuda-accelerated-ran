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

"""Run-length projections for the CPU–GPU documentation; no measurements are run here."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, overload

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from _placement import _Sample


@overload
def _project_seconds(sample: _Sample, slots: int) -> float: ...


@overload
def _project_seconds(
    sample: _Sample, slots: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]: ...


def _project_seconds(
    sample: _Sample, slots: int | npt.NDArray[np.float64]
) -> float | npt.NDArray[np.float64]:
    fixed = sample["gen_drop_seconds"] + sample["run_seconds"] - sample["slots_seconds"]
    return fixed + slots * sample["slots_seconds"] / sample["num_slots"]


def _slots_for_duration(seconds: float, scs_khz: int) -> int:
    from aerial_sls.api._params_builder import _slot_duration_for

    return round(seconds / _slot_duration_for(scs_khz))


def _wall_time(seconds: float) -> str:
    for divisor, unit in [(86400, "d"), (3600, "h"), (60, "min")]:
        if seconds >= divisor:
            return f"{seconds / divisor:.2f} {unit}"
    return f"{seconds:.2f} s"


def _run_length_sections(selected: Mapping[tuple[str, str], _Sample], scs_khz: int) -> list[str]:
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    if ("large", "native-cpu") not in selected:
        return []
    cpu = selected["large", "native-cpu"]
    gpu = selected["large", "native-cuda"]
    cpu_slots, gpu_slots = cpu["num_slots"], gpu["num_slots"]
    measured = (
        f"{cpu_slots}-slot"
        if cpu_slots == gpu_slots
        else f"CPU: {cpu_slots}-slot; GPU: {gpu_slots}-slot"
    )
    formulas = " ".join(
        f"{label}: `T(N) = T({count}) − {count} × mean_slot_time + N × mean_slot_time`."
        for label, count in [("CPU", cpu_slots), ("GPU", gpu_slots)]
    )
    slot_ms = 1000 / _slots_for_duration(1, scs_khz)
    lines = [
        "",
        "## Run length: projected time and savings",
        "",
        "Same PyTorch channel on CPU and GPU: **21 cells, 10 UEs/cell, 20 MHz**. "
        "Channels are computed **per subcarrier**. All slots are active downlink slots. The toggle changes only the plots; the table below shows both duration and slot count.",
        "",
        f"At {scs_khz} kHz subcarrier spacing, **one slot is {slot_ms:g} ms**; "
        f"1,000 slots represent {slot_ms:g} s and 10,000 slots represent {10 * slot_ms:g} s in this benchmark. "
        "A 1 ms slot applies at 15 kHz.",
        "",
        f"These are **linear projections from the measured averages ({measured})**, including "
        f"setup once. {formulas} "
        "The model reproduces each arm's measured total; other run lengths have not been measured here. "
        "It assumes unchanged average work per slot. Longer runs change CSI frequency in the average, "
        "scheduling outcomes, retained-result memory, and potentially runtime; these are estimates, "
        "not steady-state measurements or evidence that a long run fits in memory.",
        "",
    ]
    durations = [0.01, 0.05, 0.1, 1, 10, 60]
    duration_labels = ["10 ms", "50 ms", "100 ms", "1 s", "10 s", "1 min"]
    duration_slots = [_slots_for_duration(s, scs_khz) for s in durations]
    views = [
        ("Slots", [1, 2, 3, 5, 10, 100, 1000, 10000, duration_slots[-1]], None, "slots"),
        (
            "Simulated duration",
            duration_slots,
            duration_labels,
            "duration",
        ),
    ]
    for title, counts, tick_labels, suffix in views:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        fig.patch.set_alpha(0)
        curve = np.geomspace(counts[0], counts[-1], 200)
        cpu_times = _project_seconds(cpu, curve)
        gpu_times = _project_seconds(gpu, curve)
        axes[0].plot(curve, cpu_times, color="#b97575", label="PyTorch UMa / CPU")
        axes[0].plot(curve, gpu_times, color="#55a58b", label="PyTorch UMa / GPU")
        axes[0].set_yscale("log")
        axes[0].set_ylabel("Projected complete-run wall time (s)")
        axes[0].legend(frameon=False)
        axes[1].plot(curve, cpu_times / gpu_times, color="#6b8fc4")
        axes[1].set_ylabel("Projected speedup (CPU / GPU)")
        for ax in axes:
            ax.patch.set_alpha(0)
            ax.set_xscale("log")
            ticks = [1, 2, 3, 10, 100, 1000, 10000, counts[-1]] if tick_labels is None else counts
            ax.set_xticks(ticks, tick_labels or [f"{n:,}" for n in ticks])
            ax.minorticks_off()
            ax.set_xlabel(
                "Active downlink slots" if tick_labels is None else "Simulated radio duration"
            )
            ax.tick_params(axis="x", labelsize=8, rotation=25)
            ax.grid(alpha=0.2)
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.suptitle(f"Linear projection from {measured} measurements; 21 cells, 210 UEs, 20 MHz")
        fig.tight_layout()
        path = Path(f"docs/img/cpu-gpu-run-{suffix}.svg")
        fig.savefig(path, transparent=True, bbox_inches="tight")
        plt.close(fig)
        svg = "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
        at = svg.index(">", svg.index("<svg")) + 1
        style = "<style>text{fill:#24323a!important}@media(prefers-color-scheme:dark){text{fill:#ffffff!important}}</style>"
        path.write_text(svg[:at] + style + svg[at:])
        lines += [
            f'=== "{title}"',
            "",
            f"    ![Projected CPU and GPU runtime and speedup by {title.lower()}.](../img/cpu-gpu-run-{suffix}.svg)",
            "",
        ]
    lines += [
        "| Simulated duration | Slots | CPU wall time | GPU wall time | Time saved | Speedup |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for duration, count in zip(duration_labels, duration_slots):
        c, g = _project_seconds(cpu, count), _project_seconds(gpu, count)
        lines.append(
            f"| {duration} | {count:,} | {_wall_time(c)} | {_wall_time(g)} | {_wall_time(c - g)} | {c / g:.2f}× |"
        )
    lines.append("")
    cpu_slot = cpu["slots_seconds"] / cpu["num_slots"]
    gpu_slot = gpu["slots_seconds"] / gpu["num_slots"]
    lines += [
        '!!! tip "Time saved per additional slot"',
        "",
        f"    For this 21-cell, 210-UE workload, the measured active-slot averages are "
        f"**{cpu_slot:.3f} s on CPU** and **{gpu_slot:.3f} s on GPU**: "
        f"**{cpu_slot - gpu_slot:.2f} s saved per additional slot** ({cpu_slot / gpu_slot:.2f}×). "
        "Setup is charged separately in the projections above.",
        "",
        "    Measured on **one GPU**; multiple GPUs could run independent trials in parallel. "
        "Scaling was not measured.",
        "",
    ]
    return lines


def _capacity_sections(samples: Sequence[_Sample]) -> list[str]:
    """Render the measured ten-slot large scenario, separately from projections."""
    from statistics import median

    configurations = {(s.get("channel_backend"), s.get("device")): s for s in samples}
    dimensions = {
        "cells": 21,
        "ues_per_cell": 50,
        "bandwidth_mhz": 100,
        "num_slots": 10,
        "scheduler_workers": 21,
        "frequency_granularity": "subcarrier",
        "fft": 4096,
        "bs_ports": 64,
        "ue_ports": 4,
        "dtype": "float32",
        "host_ram_gib": 503,
        "gpu_vram_gib": 95.6,
        "status": "ok",
    }
    if (
        len(samples) != 2
        or set(configurations) != {("native", "cpu"), ("gpu3gpp", "cuda")}
        or any(
            any(sample.get(key) != value for key, value in dimensions.items())
            or len(sample.get("individual_slots_seconds", [])) != 10
            for sample in samples
        )
    ):
        raise ValueError(
            "Requires completed measurements for 21 cells, 50 UEs/cell, 100 MHz, "
            "and 10 per-subcarrier slots on PyTorch CPU and GPU3GPP GPU, "
            "with 64 BS ports, 4 UE ports, float32, 503 GiB RAM and 95.6 GiB VRAM"
        )
    cpu = configurations["native", "cpu"]
    gpu = configurations["gpu3gpp", "cuda"]
    chunks = sorted(set(cpu["observed_chunk_sizes"]))
    lines = [
        "**21 cells, 50 UEs/cell, 100 MHz:** "
        "1,050 UEs; per-subcarrier channels (FFT 4,096); float32/complex64. "
        "The full channel tensor alone would occupy about **172 GiB**, before working buffers. "
        "That exceeds the **95.6 GiB** available on the GPU used here; the host has **503 GiB RAM**.",
        "",
        "Both channel backends generate and consume channels in **UE chunks**. "
        "Memory checks size chunks using available RAM on CPU or VRAM on GPU. "
        "Persistent channel state and the working buffers for at least one UE must still fit.",
        "",
        "One measured run of **10 active downlink slots** (5 ms) per configuration. "
        "Other radio settings and hardware match the comparison above.",
        "",
        "| Configuration | Median active slot | Complete simulation | Peak host RSS | Peak GPU memory |",
        "|---|---:|---:|---:|---:|",
    ]
    for sample, label in [(cpu, "PyTorch UMa / CPU"), (gpu, "GPU3GPP / GPU")]:
        complete = sample["gen_drop_seconds"] + sample["run_seconds"]
        gpu_memory = (
            f"{sample['peak_gpu_mib'] / 1024:.2f} GiB" if sample["device"] == "cuda" else "—"
        )
        lines.append(
            f"| {label} | {median(sample['individual_slots_seconds']):.3f} s | "
            f"{complete:,.3f} s | {sample['peak_rss_mib'] / 1024:.2f} GiB | {gpu_memory} |"
        )
    lines += [
        "",
        f"CPU uses **{cpu['torch_threads']} PyTorch intra-op threads**, GPU **{gpu['torch_threads']}**; "
        f"both use **{cpu['scheduler_workers']} scheduler workers**. "
        f"CPU automatically streamed **{chunks[0]}–{chunks[-1]} UEs per slot chunk** with memory checks enabled. "
        f"GPU3GPP used **one GPU** with a benchmark-only **{gpu['chunk_cap_ues']}-UE chunk cap** "
        "after automatic VRAM sizing failed. Medians cover all 10 slots; complete time includes setup. "
        "GPU peaks are sampled; backends produce different channel realizations.",
        "",
    ]
    return [
        "",
        '??? question "How about scenarios that don\'t fit in memory?"',
        "",
        *(f"    {line}" if line else "" for line in lines),
    ]
