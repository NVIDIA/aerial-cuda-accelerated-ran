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

"""Test-process policy for a clean source checkout."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

# Tests import the package directly from ``src``.  Do not leave interpreter
# caches beside production sources while structural checks traverse that tree.
sys.dont_write_bytecode = True


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register optional paths used by external-reference assurance tests."""

    parser.addoption(
        "--reference-tv-root",
        action="store",
        default=None,
        help="Path to accepted reference TV artifacts.",
    )


@pytest.fixture(scope="session")
def lls_tv_signatures() -> dict[str, Any]:
    """Return fixed TV signatures regenerated from the recorded LLS source."""

    path = (
        Path(__file__).parent
        / "fixtures"
        / "assurance"
        / "lls_tv_signatures_2026-10-01.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def assert_matlab_pusch_measurements() -> Callable[..., None]:
    """Return a checker for MATLAB's all-observation PUSCH RMS reduction."""

    def rms(
        values: torch.Tensor,
        target: torch.Tensor | float,
        accumulator: torch.Tensor,
    ) -> torch.Tensor:
        # Preserve each observation's arithmetic before the policy-precision
        # reduction, including float32 genie targets in an fp64 campaign.
        if isinstance(target, torch.Tensor):
            references = torch.broadcast_to(target, values.shape).unbind()
        else:
            references = (target,) * values.numel()
        powers = torch.stack(
            [
                (value - reference).abs().square()
                for value, reference in zip(values.unbind(), references, strict=True)
            ]
        )
        return torch.sqrt(torch.mean(powers, dtype=accumulator.dtype))

    def check(
        result: Any,
        config: Any,
        *,
        post_eq_sinr_rtol: float | None = None,
        post_eq_sinr_atol: float | None = None,
    ) -> None:
        receivers = [slot.receiver for slot in result.slots]
        cfo = torch.stack([value.cfo_hz.reshape(-1)[0] for value in receivers])
        timing = torch.stack(
            [value.timing_microseconds.reshape(-1)[0] for value in receivers]
        )
        sinr = torch.stack([value.sinr_db.reshape(-1)[-1] for value in receivers])
        post_eq_sinr = torch.stack(
            [value.post_eq_sinr_db.reshape(-1)[-1] for value in receivers]
        )
        if config.receiver.genie_measurements_enabled:
            genie_sinr = torch.stack(
                [value.genie_sinr_db.reshape(-1)[-1] for value in receivers]
            )
            genie_post_eq_sinr = torch.stack(
                [value.genie_post_eq_sinr_db.reshape(-1)[-1] for value in receivers]
            )
            sinr_target = genie_sinr
            post_eq_sinr_target = genie_post_eq_sinr
        else:
            sinr_target = config.channel.snr_db + 10 * torch.log10(
                torch.as_tensor(
                    config.allocation.layers,
                    dtype=result.sinr_error_db.dtype,
                    device=sinr.device,
                )
            )
            post_eq_sinr_target = config.channel.snr_db + 10 * torch.log10(
                torch.as_tensor(
                    config.channel.output_antennas,
                    dtype=result.post_eq_sinr_error_db.dtype,
                    device=post_eq_sinr.device,
                )
            )
        torch.testing.assert_close(
            result.cfo_error_hz, rms(cfo, config.channel.cfo_hz, result.cfo_error_hz)
        )
        torch.testing.assert_close(
            result.timing_error_microseconds,
            rms(
                timing,
                config.channel.delay_seconds * 1e6,
                result.timing_error_microseconds,
            ),
        )
        torch.testing.assert_close(
            result.sinr_error_db, rms(sinr, sinr_target, result.sinr_error_db)
        )
        torch.testing.assert_close(
            result.post_eq_sinr_error_db,
            rms(post_eq_sinr, post_eq_sinr_target, result.post_eq_sinr_error_db),
            rtol=post_eq_sinr_rtol,
            atol=post_eq_sinr_atol,
        )

    return check
