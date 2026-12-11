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

"""Render the documented three-repeat placement matrix into Markdown and SVG.

Run from the repository root after collecting placement.json:
    uv run python benchmarks/render_placement_report.py --input placement.json
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from _placement import _Sample


def _mean_sample(samples: Sequence[_Sample]) -> _Sample:
    """Average elapsed times while retaining the fixed configuration fields."""
    from statistics import fmean

    result = cast("dict[str, Any]", samples[0].copy())
    for key in result:
        if key.endswith("_seconds"):
            result[key] = fmean(cast("dict[str, Any]", sample)[key] for sample in samples)
    detail_keys = set().union(*(sample["detail"] for sample in samples))
    result["detail"] = {
        key: fmean(sample["detail"].get(key, 0.0) for sample in samples)
        for key in sorted(detail_keys)
    }
    return cast("_Sample", result)


def _main() -> None:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--receiver-checks",
        type=Path,
        nargs=2,
        metavar=("SUBCARRIER", "PRBG"),
        help="optional JSON outputs from the two receiver-check commands",
    )
    parser.add_argument(
        "--partial", action="store_true", help="preview only fully sampled workloads"
    )
    parser.add_argument(
        "--capacity-check",
        type=Path,
        help="optional JSON samples from the ten-slot large-scenario comparison",
    )
    args = parser.parse_args()
    import json
    import sys
    import math
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator
    import numpy as np

    from _placement import _breakdown, _residual, _CASES, _ARMS

    SOURCE = args.input
    DEST = Path("docs/performance")
    report = json.loads(SOURCE.read_text())
    report["common_settings"] = {
        "dtype": "float32",
        "complex_dtype": "complex64",
        "channel_model": "UMa",
        "native_release": 19,
        "frequency_granularity": "subcarrier",
        "wrap_around": False,
        "bs_ant": [12, 8],
        "bs_subarray": [3, 1],
        "ue_ant": [1, 2],
        "subcarrier_spacing_khz": 30,
        "channel_coherence_slots": 1,
        "csi_type": "csirs",
        "csi_availability_ms": 10,
        "csi_max_rank": 2,
        "scheduler": "greedy",
        "receiver_workers_configured": 0,
        "traffic": "full_buffer",
        "harq": "off",
        "duplex": "FDD",
        "direction": "dl",
        "seed": 0,
    }

    samples = report["samples"]
    partial = args.partial
    if partial:
        completed = [
            name
            for name in _CASES
            if all(
                sum(
                    s["workload"] == name and s["arm"] == arm and s["status"] == "ok"
                    for s in samples
                )
                == 3
                for arm in _ARMS
            )
        ]
        incomplete = [name for name in _CASES if name not in completed]
        if not completed:
            raise SystemExit("No workload has three successful runs for every configuration.")
        _CASES = {name: case for name, case in _CASES.items() if name in completed}
        samples = [s for s in samples if s["workload"] in completed]
        report["samples"] = samples
    expected = len(_CASES) * len(_ARMS) * 3
    assert len(samples) == expected, (len(samples), expected)
    assert all(s["status"] == "ok" for s in samples)
    assert len({(s["workload"], s["arm"], s["repeat"]) for s in samples}) == expected
    for s in samples:
        groups = _breakdown(s)
        for field, group in [
            ("gen_drop_seconds", "drop"),
            ("setup_seconds", "setup"),
            ("slots_seconds", "slot"),
        ]:
            assert math.isclose(sum(groups[group].values()), s[field], abs_tol=1e-6)
        assert s["scheduler_workers"] == min(21, _CASES[s["workload"]].cells)
        assert s["num_slots"] == 5
        assert s["torch_threads"] == 1
        assert s["gil_enabled"] is False
        if s["arm"] == "native-cpu":
            assert s["cuda_initialized"] is False

    selected = {
        (name, arm): _mean_sample([s for s in samples if s["workload"] == name and s["arm"] == arm])
        for name in _CASES
        for arm in _ARMS
    }
    labels = {
        "native-cpu": "PyTorch UMa / CPU",
        "native-cuda": "PyTorch UMa / GPU",
        "gpu3gpp-cpu": "GPU3GPP / CPU",
        "gpu3gpp-cuda": "GPU3GPP / GPU",
    }

    def complete(sample: _Sample) -> float:
        return sample["gen_drop_seconds"] + sample["run_seconds"]

    def format_seconds(value: float, _position: int | None) -> str:
        return f"{value:g} s"

    def format_gib(value: float, _position: int | None) -> str:
        return f"{value:g} GiB"

    def chart(kind: str) -> None:
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        fig.patch.set_alpha(0)
        for unused in list(axes.flat)[len(_CASES) :]:
            unused.axis("off")
        colors = ["#6b8fc4", "#7b67a8", "#55a58b", "#a9c8a0", "#d59c55", "#b97575", "#98a4ac"]
        legends = (
            [
                "Scene / parameters",
                "Initial channel / attachment",
                "Run initialization / CSI",
                "Scheduler",
                "Channel generation",
                "Receiver / CSI",
                "Other",
            ]
            if kind == "complete"
            else [
                "Scheduler",
                "Channel generation",
                "Receiver assembly",
                "CSI feedback",
                "MMSE",
                "PHY / HARQ combine",
                "Other",
            ]
        )
        for ax, (name, case) in zip(axes.flat, _CASES.items()):
            ax.patch.set_alpha(0)
            left = np.zeros(4)
            records = [selected[name, arm] for arm in _ARMS]
            components = []
            totals = []
            for s in records:
                d = s["detail"]
                if kind == "complete":
                    v = [
                        s["gen_drop_seconds"] - d["drop.channel"],
                        d["drop.channel"],
                        s["setup_seconds"],
                        s["scheduler_seconds"],
                        s["channel_seconds"],
                        s["receive_seconds"] - s["channel_seconds"],
                    ]
                    total = complete(s)
                else:
                    assembly = d["slot.assembly"] - d.get("slot.csi", 0)
                    v = [
                        s["scheduler_seconds"],
                        s["channel_seconds"],
                        assembly,
                        d.get("slot.csi", 0),
                        d.get("slot.mmse", 0),
                        d.get("slot.phy", 0),
                    ]
                    total = s["slots_seconds"]
                    v = [x / s["num_slots"] for x in v]
                    total /= s["num_slots"]
                v.append(total - sum(v))
                components.append(v)
                totals.append(total)
            for i, legend in enumerate(legends):
                values = [v[i] for v in components]
                ax.barh(range(4), values, left=left, color=colors[i], label=legend, height=0.6)
                left += values
            for i, total in enumerate(totals):
                ax.text(
                    total + max(totals) * 0.02,
                    i,
                    f"{total:.3f} s",
                    va="center",
                    fontsize=9,
                )
            ax.set_yticks(range(4), [labels[arm] for arm in _ARMS])
            ax.invert_yaxis()
            ax.set_xlim(0, max(totals) * 1.23)
            ax.xaxis.set_major_formatter(FuncFormatter(format_seconds))
            ax.set_title(
                f"{name.title()}: {case.cells} cells, {case.cells * case.ues} UEs, {case.bandwidth} MHz",
                loc="left",
                fontsize=11,
                pad=12,
            )
            ax.set_xlabel(
                "Mean complete simulation wall time (s)"
                if kind == "complete"
                else "Mean active-slot wall time (s)"
            )
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_visible(False)
        handles, names = axes.flat[0].get_legend_handles_labels()
        fig.legend(
            handles, names, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.015)
        )
        fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2, h_pad=2)
        path = Path("docs/img") / f"cpu-gpu-{kind}.svg"
        fig.savefig(path, transparent=True, bbox_inches="tight")
        plt.close(fig)
        svg = "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
        at = svg.index(">", svg.index("<svg")) + 1
        style = "<style>text{fill:#24323a!important}@media(prefers-color-scheme:dark){text{fill:#ffffff!important}}</style>"
        svg = svg[:at] + style + svg[at:]
        path.write_text(svg)

    chart("complete")
    chart("slot")

    def _memory_chart(metric: str) -> None:
        field, title = {
            "host": ("peak_rss_mib", "Peak host RSS"),
            "gpu": ("peak_gpu_mib", "Observed peak GPU memory"),
        }[metric]
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        fig.patch.set_alpha(0)
        for unused in list(axes.flat)[len(_CASES) :]:
            unused.axis("off")
        for ax, (name, case) in zip(axes.flat, _CASES.items()):
            ax.patch.set_alpha(0)
            values = [
                max(s[field] for s in samples if s["workload"] == name and s["arm"] == arm) / 1024
                for arm in _ARMS
            ]
            ax.barh(range(4), values, color="#6b8fc4", height=0.6)
            for index, value in enumerate(values):
                ax.text(
                    value + max(values) * 0.02,
                    index,
                    f"{value:.2f} GiB",
                    va="center",
                    fontsize=9,
                )
            ax.set_yticks(range(4), [labels[arm] for arm in _ARMS])
            ax.invert_yaxis()
            ax.set_xlim(0, max(values) * 1.3)
            ax.xaxis.set_major_formatter(FuncFormatter(format_gib))
            ax.set_title(
                f"{name.title()}: {case.cells} cells, {case.cells * case.ues} UEs, {case.bandwidth} MHz",
                loc="left",
                fontsize=11,
                pad=12,
            )
            ax.set_xlabel(f"{title} (GiB)")
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.tight_layout(w_pad=2, h_pad=2)
        path = Path("docs/img") / f"cpu-gpu-{metric}-memory.svg"
        fig.savefig(path, transparent=True, bbox_inches="tight")
        plt.close(fig)
        svg = "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
        at = svg.index(">", svg.index("<svg")) + 1
        style = "<style>text{fill:#24323a!important}@media(prefers-color-scheme:dark){text{fill:#ffffff!important}}</style>"
        path.write_text(svg[:at] + style + svg[at:])

    _memory_chart("host")
    _memory_chart("gpu")

    def _summary_chart() -> None:
        fig, ax = plt.subplots(figsize=(9.2, 4.8))
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        cpu_color, cuda_color = "#b97575", "#55a58b"
        for index, (name, case) in enumerate(_CASES.items()):
            cpu = complete(selected[name, "native-cpu"])
            cuda = complete(selected[name, "native-cuda"])
            ax.plot([cuda, cpu], [index, index], color="#98a4ac", linewidth=2, zorder=2)
            ax.scatter(cpu, index, color=cpu_color, marker="o", s=55, zorder=3)
            ax.scatter(cuda, index, color=cuda_color, marker="D", s=45, zorder=4)
            ax.annotate(
                f"{cpu:.3f} s",
                (cpu, index),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=10,
            )
            ax.annotate(
                f"{cuda:.3f} s",
                (cuda, index),
                xytext=(0, -20),
                textcoords="offset points",
                ha="center",
                fontsize=10,
            )
            ax.text(
                1.06,
                index,
                f"{cpu / cuda:.2f}×",
                transform=ax.get_yaxis_transform(),
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
            )
        ax.set_xscale("log")
        times = [
            complete(selected[name, arm])
            for name in _CASES
            for arm in ("native-cpu", "native-cuda")
        ]
        lower, upper = min(times), max(times)
        padding = 10 ** max(0.1, math.log10(upper / lower) * 0.08)
        ax.set_xlim(lower / padding, upper * padding)
        ax.set_ylim(len(_CASES) - 0.45, -0.55)
        ax.set_yticks(
            range(len(_CASES)),
            [
                f"{name.title()}\n{case.cells} cells · {case.cells * case.ues} UEs · {case.bandwidth} MHz"
                for name, case in _CASES.items()
            ],
            fontsize=10,
        )
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(format_seconds))
        ax.minorticks_off()
        ax.tick_params(axis="y", length=0, pad=12)
        ax.set_xlabel("Mean complete-run wall time (logarithmic scale)", labelpad=10)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(
            1.06,
            1.0,
            "GPU\nspeedup",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10,
        )
        from matplotlib.lines import Line2D

        fig.legend(
            handles=[
                Line2D(
                    [], [], color=cpu_color, marker="o", linestyle="none", label="PyTorch UMa / CPU"
                ),
                Line2D(
                    [],
                    [],
                    color=cuda_color,
                    marker="D",
                    linestyle="none",
                    label="PyTorch UMa / GPU",
                ),
            ],
            loc="upper center",
            bbox_to_anchor=(0.57, 0.95),
            ncol=2,
            frameon=False,
        )
        fig.subplots_adjust(left=0.27, right=0.87, top=0.77, bottom=0.17)
        path = Path("docs/img/cpu-gpu-summary.svg")
        fig.savefig(path, transparent=True, bbox_inches="tight")
        plt.close(fig)
        svg = "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
        at = svg.index(">", svg.index("<svg")) + 1
        style = "<style>text{fill:#24323a!important}@media(prefers-color-scheme:dark){text{fill:#ffffff!important}}</style>"
        path.write_text(svg[:at] + style + svg[at:])

    _summary_chart()

    workload_label = "completed workload" if partial else "workload"
    if len(_CASES) != 1:
        workload_label += "s"
    lines = [
        f"""# CPU–GPU split

    **{len(_CASES)} {workload_label} × two UMa backends × CPU/GPU tensors × three runs = {len(samples)} runs.**
    Compare complete simulations, mean active slots, and individual components.

    ## Configurations compared

    **PyTorch UMa** is the built-in PyTorch UMa channel (`channel.backend="native"`);
    **GPU3GPP** is the NVIDIA GPU3GPP UMa channel (`channel.backend="gpu3gpp"`).
    Configuration labels name the channel first and the simulation tensor device second.
    GPU means PyTorch tensors on an NVIDIA GPU via CUDA, with the same simulator
    source supporting CPU tensors.

    | Configuration | Channel backend | Tensor device |
    |---|---|---|
    | **PyTorch UMa / CPU** | PyTorch UMa | CPU |
    | **PyTorch UMa / GPU** | PyTorch UMa | GPU |
    | **GPU3GPP / CPU** | GPU3GPP | CPU |
    | **GPU3GPP / GPU** | GPU3GPP | GPU |

    - **PyTorch UMa / GPU:** PyTorch channel tensor math runs on GPU; random draws and scheduling use CPU.
    - **GPU3GPP / CPU is hybrid:** GPU3GPP generates channels on GPU and transfers them to CPU tensors. Only PyTorch UMa / CPU is CPU-only.
    - **Compare placement within a backend.** Across backends, the same seed does not produce identical channels, schedules, or receiver work.

    ## Workloads and fixed settings

    <div class="placement-workloads" markdown="1">

    | Workload | Cells | UEs/cell | Total UEs |
    |---|---:|---:|---:|"""
    ]
    for name, case in _CASES.items():
        lines.append(f"| {name.title()} | {case.cells} | {case.ues} | {case.cells * case.ues} |")
    lines += [
        "",
        "Cell–UE links, radio resolution, and effective scheduler workers:",
        "",
        "| Workload | Links | Bandwidth | FFT | Workers |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, case in _CASES.items():
        s = selected[name, "native-cpu"]
        lines.append(
            f"| {name.title()} | {case.cells**2 * case.ues} | {case.bandwidth} MHz | {s['fft']} | {s['scheduler_workers']} |"
        )
    lines += ["", "</div>", ""]
    lines += [
        """
    ??? info "Fixed radio and simulation settings"

        | Setting | Value |
        |---|---|
        | Precision | `float32` / `complex64` |
        | Channel | UMa; **per-subcarrier channels**; PyTorch UMa release 19 |
        | Layout | Finite; wrap-around disabled |
        | Antenna ports | 64 BS / 4 UE |
        | Subcarrier spacing | 30 kHz |
        | Channel coherence | One slot |
        | CSI | CSI-RS; rank up to 2; 0.010 s availability |
        | Scheduling | Greedy proportional fair |
        | Traffic / HARQ | Full buffer / off |
        | Number of slots | **5** |
        | Duplexing | FDD; all slots are active downlink slots |
        | Slot duration / simulated duration | 0.5 ms / 2.5 ms per run |
        | Seed | 0 |

    ### Threading used in this benchmark

    | Component | Execution |
    |---|---|
    | Scheduler | 21 configured workers; capped at 3 or 21 cells |
    | CPU tensor operations | **1 PyTorch intra-op thread** in every configuration |
    | Receiver assembly | **Serial per-UE loop** for subcarrier channels |
    | Python | Free-threaded; GIL disabled |

    Receiver `num_threads=0` is the default, but its automatic three-worker path
    requires GPU PRB/PRBG channels. It is not selected here. These results compare
    placement with fixed settings; **they do not measure the fastest multithreaded CPU configuration**.

    ## Complete simulation comparison

    - **Channel generation:** propagation coefficients; PyTorch channel fading/Doppler updates and FFTs.
    - **Receiver/CSI:** covariance assembly, MMSE reception, CSI, and PHY abstraction.
    - **Scheduler:** UE and precoder selection, timed separately.

    Channel generation dominates with the PyTorch channel on CPU; receiver assembly dominates on GPU.

    - **Times:** arithmetic means across three runs; 15 active slots in total.
    - **Memory:** maximum observed across those runs.
    - **Accounting:** phase totals reconcile before rounding.

    !!! note "Scheduler placement"

        The greedy scheduler runs on CPU in every configuration. GPU configurations
        include state transfers to CPU and the return of scheduling decisions to GPU;
        PyTorch UMa channel generation and receiver/CSI tensor operations use the selected device.
    """,
    ]
    for metric, filename, description in [
        ("time", "complete", "Complete simulation time breakdown"),
        ("host", "host-memory", "Peak host RSS"),
        ("gpu", "gpu-memory", "Observed peak GPU memory"),
    ]:
        tab_title = {
            "time": "Simulation time",
            "host": "Peak host RSS",
            "gpu": "Peak GPU memory",
        }[metric]
        lines += [
            f'=== "{tab_title}"',
            "",
        ]
        metric_start = len(lines)
        lines += [
            f"![{description} for every workload and configuration.](../img/cpu-gpu-{filename}.svg)",
            "",
            '??? abstract "View as a table"',
            "",
        ]
        if metric == "time":
            lines += [
                "    | Workload | Configuration | Mean complete run | Mean active slot |",
                "    |---|---|---:|---:|",
            ]
        else:
            lines += [
                f"    | Workload | Configuration | {description} |",
                "    |---|---|---:|",
            ]
        for name in _CASES:
            for arm in _ARMS:
                s = selected[name, arm]
                arm_label = labels[arm]
                if metric == "time":
                    values = f"{complete(s):.3f} s | {s['slots_seconds'] / s['num_slots']:.3f} s"
                else:
                    field = "peak_rss_mib" if metric == "host" else "peak_gpu_mib"
                    peak = max(
                        x[field] for x in samples if x["workload"] == name and x["arm"] == arm
                    )
                    values = f"{peak / 1024:.2f} GiB"
                lines.append(f"    | {name.title()} | {arm_label} | {values} |")
        lines.append("")
        for index in range(metric_start, len(lines)):
            if lines[index]:
                lines[index] = "    " + lines[index]
    lines += [
        """=== "Simulation time per slot"

        ![Active-slot component breakdown for every workload and configuration, using a separate scale for each workload.](../img/cpu-gpu-slot.svg)

        Each panel has its own scale. The 15-slot average includes actual feedback
        occasions and scheduling outcomes.
        """,
        "",
        "### Placement speedup within each backend",
        "",
        "CPU-tensor time divided by GPU-tensor time; values above 1 favor GPU. Both columns include the scheduler policy and actual transfers used by that configuration.",
        "",
        "| Workload | PyTorch UMa: complete / active slot | GPU3GPP: complete / active slot |",
        "|---|---:|---:|",
    ]
    for name in _CASES:
        values = []
        for backend in ("native", "gpu3gpp"):
            cpu = selected[name, backend + "-cpu"]
            gpu = selected[name, backend + "-cuda"]
            values.append(
                f"{complete(cpu) / complete(gpu):.2f}× / {cpu['slots_seconds'] / gpu['slots_seconds']:.2f}×"
            )
        lines.append(f"| {name.title()} | {values[0]} | {values[1]} |")
    if "large" in _CASES:
        native = selected["large", "native-cuda"]
        gpu3gpp = selected["large", "gpu3gpp-cuda"]
        peaks = [
            max(s["peak_gpu_mib"] for s in samples if s["workload"] == "large" and s["arm"] == arm)
            / 1024
            for arm in ("native-cuda", "gpu3gpp-cuda")
        ]
        channel_shares = [
            100 * s["channel_seconds"] / s["slots_seconds"] for s in (native, gpu3gpp)
        ]
        lines += [
            "",
            '!!! note "GPU memory and bottlenecks"',
            "",
            f"    In the largest subcarrier workload, PyTorch channel on GPU used **{peaks[0]:.1f} GiB** peak GPU memory",
            f"    versus **{peaks[1]:.1f} GiB** for GPU3GPP with GPU tensors. Active-slot channel generation is",
            f"    currently **not the bottleneck** on either GPU path ({channel_shares[0]:.1f}% and {channel_shares[1]:.1f}% of slot",
            "    time); receiver assembly/covariance dominates. Initial channel/drop setup",
            "    remains significant for short runs.",
            "",
        ]
    if "large" in _CASES:
        large = selected["large", "gpu3gpp-cuda"]
        per_slot_receiver = (large["receive_seconds"] - large["channel_seconds"]) / 5
        per_slot_assembly = (large["detail"]["slot.assembly"] - large["detail"]["slot.csi"]) / 5
        lines += [
            "## Compared with Breakdown",
            "",
            "Both use 21 cells, 210 UEs, GPU3GPP UMa, and the reference server GPU. Their receiver workloads differ:",
            "",
            "| Setting / mean slot time | [Breakdown](profiling.md) | Large GPU3GPP / GPU here |",
            "|---|---|---|",
            "| Bandwidth / channel resolution | 100 MHz / PRBG | 20 MHz / subcarrier |",
            "| Wrap-around | Enabled | Disabled |",
            "| Scheduling allocations | 17 | 3 |",
            "| Active slots per run | 10 | 5 |",
            "| Receiver assembly | Batched; up to 3 workers | Serial per UE |",
            f"| Scheduler | 0.533 s | {large['scheduler_seconds'] / 5:.3f} s |",
            f"| Receiver / CSI | 0.147 s | {per_slot_receiver:.3f} s |",
            "",
            "Breakdown retains its published representative run; the current column uses three-run means.",
            "",
            "- **Finer channel samples:** subcarrier processing does more frequency-domain covariance and matrix work, despite the lower bandwidth.",
            "- **Different receiver path:** only GPU PRB/PRBG selects batched assembly and its worker pool. CSI-feedback occasions retain serial assembly to preserve shared RNG/output ordering.",
            "- **Shorter run:** both runs include slot 0 CSI; its cost contributes twice as much to a five-slot average as to a ten-slot average.",
            f"- **The expensive block is assembly:** {per_slot_assembly:.3f} s per slot, versus {large['detail']['slot.mmse'] / 5:.3f} s for the MMSE solve. The smaller scheduler time is consistent with fewer allocations.",
            "",
            "The higher receiver cost is consistent with these execution paths; this comparison alone does not establish or rule out a regression.",
            "",
        ]
        if args.receiver_checks:
            checks = [json.loads(path.read_text()) for path in args.receiver_checks]
            lines += [
                '??? info "Matched receiver check: 20 MHz, five slots"',
                "",
                "    One fresh-process diagnostic per resolution; all other settings match Large GPU3GPP / GPU. Changing resolution also selects the corresponding receiver path and may change scheduling outcomes.",
                "",
                "    | Resolution | Assembly workers | Receiver / CSI per slot | Complete active slot |",
                "    |---|---|---:|---:|",
            ]
            for check in checks:
                workers = (
                    "/".join(str(n) for n in sorted(set(check["receiver_map_workers"])))
                    if check["receiver_map_workers"]
                    else "1; per-UE loop"
                )
                lines.append(
                    f"    | {check['granularity']} | {workers} | {(check['receive_seconds'] - check['channel_seconds']) / check['num_slots']:.3f} s | {check['slots_seconds'] / check['num_slots']:.3f} s |"
                )
            lines += [
                "",
                f"    PRBG uses one assembly worker on feedback occasions and three otherwise. This diagnostic checks the expected path difference; it is separate from the {len(samples)}-run placement averages.",
                "",
                "    Reproduce each fresh process with:",
                "",
                "    ```bash",
                "    uv run python benchmarks/bench_slot_breakdown.py receiver-check subcarrier --output receiver-subcarrier.json",
                "    uv run python benchmarks/bench_slot_breakdown.py receiver-check prbg --output receiver-prbg.json",
                "    ```",
                "",
            ]
    lines += [
        """## Block-by-block breakdowns

    Choose a workload, then its simulation or active-slot breakdown. All four configurations use matching dimensions and thread settings.

    - **Simulation tables:** seconds and percentages of complete-run time.
    - **Slot tables:** seconds per active slot; percentages of active-slot time.
    """,
    ]
    for name, case in _CASES.items():
        records = [selected[name, arm] for arm in _ARMS]
        groups = [_breakdown(s) for s in records]
        title = f"{'Multi-cell' if name == 'multicell' else name.title()}: {case.cells} cells, {case.cells * case.ues} UEs, {case.bandwidth} MHz"
        tab_title = "Multi-cell" if name == "multicell" else name.title()
        lines += [
            f'=== "{tab_title}"',
            "",
        ]
        case_start = len(lines)
        lines += [
            f"**{title}**",
            "",
            '=== "Simulation breakdown"',
            "",
        ]
        simulation_start = len(lines)
        lines += [
            "| Block | PyTorch UMa / CPU | PyTorch UMa / GPU | GPU3GPP / CPU | GPU3GPP / GPU |",
            "|---|---:|---:|---:|---:|",
        ]

        def row(label: str, values: Sequence[float]) -> None:
            lines.append(
                "| "
                + label
                + " | "
                + " | ".join(
                    f"{v:.4f} s ({v / complete(s) * 100:.1f}%)" for v, s in zip(values, records)
                )
                + " |"
            )

        row("**Complete simulation**", [complete(s) for s in records])
        row("**`gen_drop()`**", [s["gen_drop_seconds"] for s in records])
        for key in groups[0]["drop"]:
            label = {
                "Geometry / UE placement": "Scene/UE setup, including initial parameter construction",
                "Parameters / PHY tables": "Simulation parameter rebuild / cached PHY tables",
            }.get(key, key)
            row("&nbsp;&nbsp;" + label, [g["drop"][key] for g in groups])
        row("**`run()`**", [s["run_seconds"] for s in records])
        row("&nbsp;&nbsp;**Initialization + CSI warm-up**", [s["setup_seconds"] for s in records])
        for key in groups[0]["setup"]:
            row("&nbsp;&nbsp;&nbsp;&nbsp;" + key, [g["setup"][key] for g in groups])
        row("&nbsp;&nbsp;**All 5 slots**", [s["slots_seconds"] for s in records])
        for label, key in [
            ("Scheduler", "scheduler_seconds"),
            ("Channel generation", "channel_seconds"),
        ]:
            row(
                "&nbsp;&nbsp;&nbsp;&nbsp;" + label,
                [cast("dict[str, Any]", s)[key] for s in records],
            )
        row(
            "&nbsp;&nbsp;&nbsp;&nbsp;Receiver + CSI, excluding channel",
            [s["receive_seconds"] - s["channel_seconds"] for s in records],
        )
        row(
            "&nbsp;&nbsp;&nbsp;&nbsp;Other slot work",
            [s["slots_seconds"] - s["scheduler_seconds"] - s["receive_seconds"] for s in records],
        )
        row("&nbsp;&nbsp;Finalization + results", [s["finalization_seconds"] for s in records])
        for index in range(simulation_start, len(lines)):
            if lines[index]:
                lines[index] = "    " + lines[index]
        lines += [
            "",
            '=== "Active-slot breakdown"',
            "",
        ]
        slot_start = len(lines)
        lines += [
            "| Exclusive block | PyTorch UMa / CPU | PyTorch UMa / GPU | GPU3GPP / CPU | GPU3GPP / GPU |",
            "|---|---:|---:|---:|---:|",
        ]

        def slotrow(label: str, vals: Sequence[float]) -> None:
            lines.append(
                "| "
                + label
                + " | "
                + " | ".join(
                    f"{v / s['num_slots']:.6f} s ({v / s['slots_seconds'] * 100:.1f}%)"
                    for v, s in zip(vals, records)
                )
                + " |"
            )

        slotrow("**Complete active slot**", [s["slots_seconds"] for s in records])
        for key in groups[0]["slot"]:
            if key == "Scheduler including offload":
                slotrow(
                    "Scheduler: per-cell loop",
                    [s["detail"]["slot.scheduler_cells"] for s in records],
                )
                slotrow(
                    "Scheduler: state staging / commit / other",
                    [
                        _residual(
                            s["scheduler_seconds"],
                            [s["detail"]["slot.scheduler_cells"]],
                            "scheduler",
                        )
                        for s in records
                    ],
                )
            else:
                slotrow(key, [g["slot"][key] for g in groups])
        lines.append("")
        for index in range(slot_start, len(lines)):
            if lines[index]:
                lines[index] = "    " + lines[index]
        for index in range(case_start, len(lines)):
            if lines[index]:
                lines[index] = "    " + lines[index]
    lines += [
        "",
        """??? info "Timer boundaries and accounting"

        | Block | Includes |
        |---|---|
        | Scene / UE setup | Geometry and first parameter/PHY-table construction |
        | Parameter rebuild | Subsequent simulation parameter construction |
        | Initial channel / attachment | Channel construction, samples, and attachment in `gen_drop()` |
        | Run initialization | Runtime state, initial channel/CSI feedback, and slot setup |
        | Active-slot channel | Streamed chunk production and output transfers; stops before receiver consumption |
        | Receiver assembly | Covariance and matrix assembly; nested CSI generation excluded |
        | Other receiver | Chunk bookkeeping and feedback-report merging |
        | Scheduler staging / commit | Offload boundary and surrounding bookkeeping; not transfers alone |

        - Channel time is subtracted from the inclusive receiver timer.
        - MMSE, PHY/HARQ combine, and CSI generation have separate rows.
        - Leaf rows add to their parent before rounding; do not add parents to children.
        - Times measure software phases, including host work and GPU waits; they are not utilization percentages.
        - HARQ-off and full-buffer hooks are included; OLLA and KPI updates remain enabled.

    ## Measurement method and limits

    These methods and backend layouts describe the placement matrix above.

    - **Repetitions:** three fresh processes; configuration order rotates. The same seed measures runtime variation, not radio-statistical uncertainty or a confidence interval.
    - **Warm-up:** no warm-up simulation. Initialization and initial CSI remain included; disk and driver caches are uncontrolled.
    - **Timing overhead:** GPU synchronization at component boundaries charges work to its producer but serializes execution. These are instrumented times.
    - **Excluded startup:** imports, interpreter startup, and the initial GPU synchronization. Lazy work inside `gen_drop()` or `run()` remains included.
    - **Host memory:** process peak RSS, including imported libraries.
    - **GPU memory:** process samples from `nvidia-smi` about every 0.250 s plus polling overhead, including CuPy allocations. Short peaks may be missed.
    - **Devices:** one GPU; PyTorch UMa / CPU hides GPU and leaves it uninitialized. No measured run failed or timed out.
    - **Backend layouts in the original placement matrix:** the PyTorch channel materialized an all-UE channel tensor; GPU3GPP streamed UE chunks.
    - **Scope:** topology, density, and bandwidth vary together. These are not single-axis scaling points or predictions for arbitrary configurations; see [Scaling](scaling.md) for separate sweeps.

    ## Reproduce

    On Linux, from the repository root:

    ```bash
    uv sync
    nvidia-smi
    uv run python benchmarks/bench_slot_breakdown.py placement \\
      --repeats 3 --slots 5 --scheduler-threads 21 --torch-threads 1 \\
      --output placement.json
    uv run python benchmarks/render_placement_report.py --input placement.json
    ```

    - **Resume:** `--resume`, with matching settings, simulator revision, helper source, and CPU/GPU environment; each sample is saved immediately.
    - **Subset:** `--workloads small dense` or `--arms native-cpu native-cuda`.
    - **Scheduler:** `--scheduler-threads 0` is automatic; `1` is serial. The published sweep uses 21.
    - **Failures:** recorded as errors or 900 s timeouts, never as successful timings.

    Benchmark commands save component timers, workers, dimensions, and memory in
    local JSON files. These files are inputs to the report generator; the published
    page and figures do not load them. Rerunning produces new measurements rather
    than recovering the original samples.

    To include the matched receiver diagnostic when rendering, pass its two local
    outputs with `--receiver-checks receiver-subcarrier.json receiver-prbg.json`.

    ## Machine and software

    The placement matrix was measured on **27 October 2026**, Linux, using simulator base commit
    `5983c6ce` with the proposed benchmark instrumentation and unchanged simulator
    implementation.

    | Resource | Setting |
    |---|---|
    | CPU | 2 × Intel Xeon Gold 6336Y; 48 physical cores; SMT off |
    | Host RAM | 503 GiB |
    | GPU used | One NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB; CUDA:0 |
    | Preflight | Both GPUs at 0% utilization, 3 MiB each after the parent GPU metadata query |
    | Python | 3.14.7 free-threaded; GIL disabled in every measured child |
    | PyTorch / CUDA | 2.13.0+cu132 / 13.2 |
    | NVIDIA driver | 610.43.02 |

    Hardware, host load, backend output, precision, threading and frequency
    resolution affect the result. Rerun the same matrix on the target machine.
    """,
    ]
    if all(name in _CASES for name in ("small", "dense", "multicell", "large")):
        small_cpu = selected["small", "native-cpu"]
        small_gpu = selected["small", "native-cuda"]
        dense_cpu = selected["dense", "native-cpu"]
        dense_gpu = selected["dense", "native-cuda"]
        dense_hybrid = selected["dense", "gpu3gpp-cpu"]
        dense_gpu3gpp = selected["dense", "gpu3gpp-cuda"]
        lines += [
            "",
            "## Conclusions: when to use CPU or GPU",
            "",
            "For the measured five-slot simulations, the choice is:",
            "",
            f"1. **Small: CPU is sufficient.** At 3 cells, 9 UEs, and 10 MHz, PyTorch channel on CPU and GPU both finish in about {complete(small_cpu):.1f} s. GPU gives little complete-run benefit.",
            f"2. **Dense: GPU gives a clear saving.** At 3 cells, 30 UEs, and 20 MHz, the PyTorch channel drops from {complete(dense_cpu):.3f} s to {complete(dense_gpu):.3f} s ({complete(dense_cpu) / complete(dense_gpu):.2f}× faster). GPU3GPP also benefits: {complete(dense_hybrid) / complete(dense_gpu3gpp):.2f}× faster with GPU tensors.",
            f"3. **21-cell workloads: favor GPU.** The PyTorch channel is {complete(selected['multicell', 'native-cpu']) / complete(selected['multicell', 'native-cuda']):.2f}× faster on GPU at 63 UEs and {complete(selected['large', 'native-cpu']) / complete(selected['large', 'native-cuda']):.2f}× faster at 210 UEs. GPU memory capacity becomes a practical constraint.",
            "",
            "![PyTorch UMa complete-run means for CPU and GPU across all four workloads, with GPU speedups.](../img/cpu-gpu-summary.svg)",
            "",
            "Each pair compares the same PyTorch channel workload on CPU and GPU. Times include setup and all five slots; the axis is logarithmic. Speedup is CPU time divided by GPU time.",
            "",
            '!!! tip "Which operations benefit from GPU?"',
            "",
            "    **Large tensor operations benefit most:** channel fading/Doppler updates and FFTs, receiver matrix products/covariance assembly, CSI feedback, and batched MMSE solves.",
            "",
            "    Largest PyTorch channel workload; mean wall time for the indicated scope. This benchmark runs once per drop: UE attachment happens inside `gen_drop()`, and initial CSI feedback happens when `run()` starts. Active-slot rows are per slot.",
            "",
            "    | Operation | Scope | CPU | GPU |",
            "    |---|---|---:|---:|",
        ]
        cpu_sample = selected["large", "native-cpu"]
        cuda_sample = selected["large", "native-cuda"]
        for label, scope, key in [
            ("Initial channel / attachment", "Once per drop", "drop.channel"),
            ("Initial channel / CSI feedback", "Once per drop", "setup.feedback"),
        ]:
            lines.append(
                f"    | {label} | {scope} | {cpu_sample['detail'][key]:.3f} s | {cuda_sample['detail'][key]:.3f} s |"
            )
        cpu_blocks = _breakdown(selected["large", "native-cpu"])["slot"]
        cuda_blocks = _breakdown(selected["large", "native-cuda"])["slot"]
        for label, key in [
            ("Channel synthesis / FFT", "Channel generation / output transfer"),
            ("Matrix / covariance assembly", "Receiver assembly / covariance"),
            ("CSI feedback", "CSI feedback generation"),
            ("Batched MMSE solve", "Batched MMSE solve"),
        ]:
            lines.append(
                f"    | {label} | Per active slot | {cpu_blocks[key] / 5:.3f} s | {cuda_blocks[key] / 5:.3f} s |"
            )
        lines += [
            "",
            f"    Initial channel/attachment setup is {cpu_sample['detail']['drop.channel'] / cuda_sample['detail']['drop.channel']:.2f}× faster on GPU, and initial channel/CSI feedback is {cpu_sample['detail']['setup.feedback'] / cuda_sample['detail']['setup.feedback']:.2f}× faster. These setup phases combine channel and receiver work; they are not additional isolated kernels.",
            "",
            "    **The greedy scheduler stays on CPU**, using its worker threads in every configuration; this comparison does not test a GPU scheduler. Small control/bookkeeping and PHY phases do not show the same gains. Receiver assembly remains the largest active-slot cost on GPU even after its speedup.",
            "",
        ]
    from _placement_projection import _capacity_sections, _run_length_sections

    lines += _run_length_sections(selected, report["common_settings"]["subcarrier_spacing_khz"])
    if args.capacity_check:
        lines += _capacity_sections(json.loads(args.capacity_check.read_text()))
    content = "\n".join(
        "".join(
            line[4:] if line.startswith("    ") else line for line in part.splitlines(keepends=True)
        )
        if "\n" in part
        else part
        for part in lines
    )
    from textwrap import indent

    breakdown_start = content.index("## Block-by-block breakdowns\n")
    breakdown_end = content.index('??? info "Timer boundaries and accounting"', breakdown_start)
    breakdown = content[breakdown_start + len("## Block-by-block breakdowns\n") : breakdown_end]
    content = (
        content[:breakdown_start]
        + '??? info "Block-by-block breakdowns"\n\n'
        + indent(breakdown.strip(), "    ")
        + "\n\n"
        + content[breakdown_end:]
    )
    import csv
    import io
    from datetime import datetime
    from zoneinfo import ZoneInfo

    env = report["environment"]
    cpu = dict(
        (key.strip(), value.strip())
        for line in env["lscpu"].splitlines()
        if ":" in line
        for key, value in [line.split(":", 1)]
    )
    gpus = list(csv.DictReader(io.StringIO(env["gpu_preflight"]), skipinitialspace=True))
    physical = int(cpu["Socket(s)"]) * int(cpu["Core(s) per socket"])
    cpu_text = f"{cpu['Socket(s)']} × {cpu['Model name']}; {physical} physical cores; {cpu['Thread(s) per core']} thread(s)/core"
    gpu_text = f"One {env['gpu']}; {int(gpus[0]['memory.total [MiB]'].split()[0]) / 1024:.1f} GiB visible; CUDA:0"
    preflight = "; ".join(
        f"GPU {i}: {g['utilization.gpu [%]'].split()[0]}% utilization, {g['memory.used [MiB]'].split()[0]} MiB"
        for i, g in enumerate(gpus)
    )
    measured_date = (
        datetime.fromisoformat(env["measured_utc"])
        .astimezone(ZoneInfo("America/Los_Angeles"))
        .strftime("%-d %B %Y")
    )
    content = content.replace("27 October 2026", measured_date).replace(
        "`5983c6ce`", f"`{env['commit'][:8]}`"
    )
    substitutions = {
        "| CPU | 2 × Intel Xeon Gold 6336Y; 48 physical cores; SMT off |": f"| CPU | {cpu_text} |",
        "| Host RAM | 503 GiB |": f"| Host RAM | {env.get('host_memory_gib', 'Not recorded')} GiB |",
        "| GPU used | One NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB; CUDA:0 |": f"| GPU used | {gpu_text} |",
        "| Preflight | Both GPUs at 0% utilization, 3 MiB each after the parent GPU metadata query |": f"| Preflight | {preflight} |",
        "| Python | 3.14.7 free-threaded; GIL disabled in every measured child |": f"| Python | {env['python'].split()[0]}; GIL disabled in every measured child |",
        "| PyTorch / CUDA | 2.13.0+cu132 / 13.2 |": f"| PyTorch / CUDA | {env['torch']} / {env['cuda']} |",
        "| NVIDIA driver | 610.43.02 |": f"| NVIDIA driver | {gpus[0]['driver_version']} |",
    }
    for before, after in substitutions.items():
        content = content.replace(before, after)
    if partial and incomplete:
        progress = (
            '!!! info "Benchmark in progress"\n\n'
            f"    This preview contains {len(_CASES)} {workload_label} and "
            f"{len(samples)} successful fresh-process runs. "
            f"Incomplete workloads: {', '.join(name.title() for name in incomplete)}.\n\n"
        )
        content = content.replace(
            "## Configurations compared",
            progress + "## Configurations compared",
            1,
        )
    (DEST / "cpu-gpu.md").write_text(content)
    print("Validated and rendered", expected, "samples; all phase totals reconcile.")


if __name__ == "__main__":
    _main()
