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

"""Physical SRS RE and PRG alignment for the Group-2 NMSE campaign."""

from types import SimpleNamespace

import pytest
import torch

from aerial_lls.regression.applications import group2_srs_nmse
from aerial_lls.regression.applications.group2_srs_nmse import _srs_prg_energy
from aerial_lls.test.run_perfsim import main


def test_srs_nmse_uses_sounding_comb_and_absolute_prb_start() -> None:
    subcarriers = torch.arange(96, dtype=torch.float32)
    channel = torch.zeros((96, 14, 2, 1), dtype=torch.complex64)
    channel[:, 13, :, 0] = torch.exp(-0.1j * subcarriers)[:, None]
    pdu = SimpleNamespace(combSize=4, combOffset=1, timeStartPosition=13)
    output = SimpleNamespace(
        prgSize=2,
        nPrbsPerHop=4,
        hopStartPrbs=(1,),
        startValidPrg=0,
    )
    sounding = torch.tensor(
        [[12 * prb + 1 + 4 * tone for tone in range(3)] for prb in range(1, 5)]
    )
    truth = channel[sounding.reshape(2, 6), 13].mean(dim=1)
    error, reference = _srs_prg_energy(truth, channel, pdu, output)
    assert error == 0.0
    assert reference > 0.0
    offset_error, _ = _srs_prg_energy(truth + 1, channel, pdu, output)
    assert offset_error == pytest.approx(truth.numel())


def test_srs_nmse_measurement_reports_physical_diagnostic_ports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channel = torch.ones((96, 14, 2, 1), dtype=torch.complex64)
    estimate = torch.ones((2, 2, 1), dtype=torch.complex64)
    output = SimpleNamespace(
        HestPhysical=estimate,
        prgSize=2,
        nPrbsPerHop=4,
        hopStartPrbs=(1,),
        startValidPrg=0,
    )
    pdu = SimpleNamespace(
        RNTI=123,
        combSize=4,
        combOffset=1,
        timeStartPosition=13,
    )
    state = SimpleNamespace(srsOutput=output, srsOutput_noNoise=output)
    system = SimpleNamespace(
        SimCtrl=SimpleNamespace(global_idxSlot=1),
        Chan_UL=[object()],
        carrier=SimpleNamespace(mu=0),
        srs=[pdu],
    )
    accepted = SimpleNamespace(
        SysPar=system,
        gNB=SimpleNamespace(Phy=SimpleNamespace(srsState={"rnti_123": state})),
    )
    monkeypatch.setattr(group2_srs_nmse, "genieChannel", lambda *_args: channel)

    result = group2_srs_nmse._measure_slot(accepted)

    assert result["per_user"][0]["ports"] == 1
    assert result["error_energy"] == 0.0


def test_srs_nmse_dry_run_selects_only_four_pdsch_cases(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--test-group", "2", "--campaign", "srs-nmse", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "(3704, 3720, 3736, 3752)" in output
    assert "one sounding slot per point" in output


def _cpu_runtime() -> dict[str, object]:
    return {
        "device": "cpu",
        "backend": "prepared",
        "torch_threads": 1,
        "graph_warmup": 1,
        "plan_cache_mib": 1,
        "require_graph": False,
        "report_backend_decisions": False,
        "srs_channel_estimator": "mmse",
    }


def test_group2_srs_nmse_public_runner_executes_one_sounding_slot() -> None:
    result = group2_srs_nmse.run_group2_case_srs_nmse(3704, (0.0,), _cpu_runtime())
    assert result["case_id"] == 3704
    assert result["channel"] == "pdsch"
    assert len(result["snr_results"]) == 1
    point = result["snr_results"][0]
    assert point["snr_db"] == 0.0
    assert point["reference_energy"] > 0
    assert point["error_energy"] > point["clean_error_energy"] >= 0
    assert point["nmse_db"] > point["clean_nmse_db"]
    assert point["per_user"]
    assert all(row["ports"] > 0 for row in point["per_user"])


@pytest.mark.parametrize("case_id", (0, 7911))
def test_group2_srs_nmse_rejects_unsupported_case(case_id: int) -> None:
    with pytest.raises(ValueError, match="does not support case"):
        group2_srs_nmse.run_group2_case_srs_nmse(case_id, (0.0,), _cpu_runtime())


@pytest.mark.parametrize("snr", (float("nan"), float("inf"), float("-inf")))
def test_group2_srs_nmse_rejects_nonfinite_snr(snr: float) -> None:
    with pytest.raises(ValueError, match="finite SNR"):
        group2_srs_nmse.run_group2_case_srs_nmse(3704, (snr,), _cpu_runtime())


def test_group2_srs_nmse_rejects_unsupported_estimator() -> None:
    runtime = _cpu_runtime()
    runtime["srs_channel_estimator"] = "unsupported"
    with pytest.raises(ValueError, match="unsupported SRS estimator"):
        group2_srs_nmse.run_group2_case_srs_nmse(3704, (0.0,), runtime)
