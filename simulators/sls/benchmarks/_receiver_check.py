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

"""Receiver-granularity diagnostic support for bench_slot_breakdown.py.

Run separately for subcarrier and prbg; this diagnostic does not replace the
three-repeat placement matrix. The GPU must have room for the selected workload.
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Callable, Iterable
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:
    import aerial_sls as sls
    from _placement import _Case, _Profiler


def _run(args: argparse.Namespace, profile_simulation: _Profiler) -> None:
    import _placement

    import aerial_sls.receiver.pass1_batch as pass1

    original_build = _placement._build_simulation
    original_map = pass1._ordered_receiver_map
    observed = []

    def build(
        case: _Case, backend: str, device: str, *, slots: int, workers: int
    ) -> sls.Simulation:
        simulation = original_build(case, backend, device, slots=slots, workers=workers)
        simulation.channel = replace(simulation.channel, freq_granularity=args.granularity)
        return simulation

    def receiver_map[Input, Output](
        function: Callable[[Input], Output],
        items: Iterable[Input],
        *,
        num_threads: int,
        runtime: sls.RuntimeContext | None = None,
    ) -> list[Output]:
        observed.append(num_threads)
        return original_map(function, items, num_threads=num_threads, runtime=runtime)

    output = io.StringIO()
    with (
        patch.object(_placement, "_build_simulation", build),
        patch.object(pass1, "_ordered_receiver_map", receiver_map),
        redirect_stdout(output),
    ):
        _placement._run_child(
            SimpleNamespace(
                workload="large",
                arm="gpu3gpp-cuda",
                slots=5,
                scheduler_threads=21,
                torch_threads=1,
            ),
            profile_simulation,
        )
    sample = json.loads(
        next(
            line.removeprefix(_placement._PREFIX)
            for line in output.getvalue().splitlines()
            if line.startswith(_placement._PREFIX)
        )
    )
    sample.update(
        granularity=args.granularity,
        receiver_map_workers=observed,
        measured_utc=datetime.now(timezone.utc).isoformat(),
    )
    simulation = build(_placement._CASES["large"], "gpu3gpp", "cuda", slots=5, workers=21)
    params = simulation.build_params()
    sample["frequency_samples_per_prbg"] = params.freq_samples_per_prbg
    sample["num_prbgs"] = params.num_prbgs
    args.output.write_text(json.dumps(sample, indent=2) + "\n")
    print(
        f"{args.granularity}: receiver/CSI "
        f"{(sample['receive_seconds'] - sample['channel_seconds']) / 5:.3f} s per slot; "
        f"active slot {sample['slots_seconds'] / 5:.3f} s"
    )
