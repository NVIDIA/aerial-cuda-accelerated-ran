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

"""Independent contracts for the opt-in SRS chest matrix."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from aerial_lls.channel.uma import UmaConfig
from aerial_lls.chest_model import CampaignConfig, run_campaign
from aerial_lls.chest_model.measurement import CampaignMeasurement
from aerial_lls.chest_model.results import read_result, validate_result
from aerial_lls.chest_model.srs import make_srs_case, project_srs_truth, study_seed
from aerial_lls.srs.config_catalog import SrsCaseConfig


@pytest.mark.parametrize("count,shifts", [(1, (0,)), (2, (0, 6)), (4, (0, 3, 6, 9))])
def test_srs_case_uses_independent_single_port_users(
    count: int, shifts: tuple[int, ...]
) -> None:
    case = make_srs_case(
        CampaignConfig(families=("srs",), drops=1),
        rx_antennas=4,
        cyclic_shifts=count,
        estimator="mmse",
        slot=0,
    )
    assert tuple(p.cyclic_shift for p in case.pdus) == shifts
    assert case.ue_count == count
    assert all(p.antenna_ports == 1 and p.total_ue_antennas == 1 for p in case.pdus)
    assert all(p.comb_size == 4 and p.prg_size == 4 for p in case.pdus)
    assert case.carrier.ue_antennas == 1
    assert case.carrier.gnb_srs_antennas == 4
    assert case.algorithm.report_physical_phase


def test_srs_truth_projection_uses_absolute_prb_and_sounding_comb() -> None:
    channel = torch.arange(96, dtype=torch.float64)[None, None, :].to(torch.complex128)
    pdu = SimpleNamespace(comb_size=4, comb_offset=1)
    output = SimpleNamespace(
        prgSize=2, nPrbsPerHop=4, hopStartPrbs=(1,), startValidPrg=0
    )
    actual = project_srs_truth(channel, pdu, output)
    # PRBs1+2 contain tones13,17,21,25,29,33; next PRG adds24.
    torch.testing.assert_close(
        actual[:, 0, 0], torch.tensor([23.0, 47.0], dtype=torch.complex128)
    )


def test_srs_seeds_do_not_depend_on_estimator_or_requested_subset() -> None:
    full = CampaignConfig(families=("srs",), drops=1)
    subset = replace(
        full,
        srs_estimators=("dft",),
        bs_rx=(4,),
        cyclic_shifts=(2,),
        snr_db=(12.0,),
    )
    assert study_seed(full, "channel", drop=0, ue=1) == study_seed(
        subset, "channel", drop=0, ue=1
    )
    assert study_seed(full, "channel", drop=0, ue=1) != study_seed(
        full, "channel", drop=0, ue=0
    )


def test_srs_flat_mmse_study_writes_valid_json_and_protects_outputs(
    tmp_path: Path,
) -> None:
    config = CampaignConfig(
        families=("srs",),
        drops=1,
        channel_model="awgn",
        bs_rx=(4,),
        cyclic_shifts=(1, 2, 4),
        srs_estimators=("mmse",),
        snr_db=(0.0, 30.0),
        device="cpu",
    )
    paths = run_campaign(config, tmp_path, chunk_size=1)
    result = read_result(paths["json"])
    assert len(result["tables"]) == 3
    validate_result(result)
    for table in result["tables"]:
        low, high = table["points"]
        assert (
            high["statistics"]["aggregate_nmse_linear"]
            < low["statistics"]["aggregate_nmse_linear"]
        )
        assert high["clean_nmse_linear"] < 1e-3
        assert high["reference_energy"] > 0
        assert high["drop_count"] == len(high["per_drop"]) == 1
        row = high["per_drop"][0]
        assert (
            row["measurement_sample_count"]
            == 68 * 4 * table["coordinates"]["cyclic_shifts"]
        )
        assert row["pilot_sample_count"] == 272 * 3 * 4
    assert len(result["channel_drops"]) == 3
    with pytest.raises(FileExistsError):
        run_campaign(config, tmp_path, chunk_size=1)


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="multiple CUDA devices required"
)
def test_srs_study_selects_and_restores_nondefault_cuda_device() -> None:
    previous = torch.cuda.current_device()
    target = 1 if previous != 1 else 0
    config = CampaignConfig(
        families=("srs",),
        drops=1,
        channel_model="awgn",
        bs_rx=(4,),
        cyclic_shifts=(1,),
        srs_estimators=("dft",),
        snr_db=(12.0,),
        device=f"cuda:{target}",
    )
    with CampaignMeasurement(
        config, config.groups()[0], f"cuda:{target}"
    ) as measurement:
        rows, _ = measurement.evaluate(0)
        assert torch.cuda.current_device() == target
    assert torch.cuda.current_device() == previous
    assert rows[0]["error_energy"] < rows[0]["reference_energy"]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rkhs64_adapter_preserves_asymmetric_physical_antenna_order() -> None:
    from aerial_lls.chest_model.srs import _physical_estimates
    from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables
    from aerial_lls.srs.transmitter import transmit_srs

    config = CampaignConfig(
        families=("srs",),
        drops=1,
        channel_model="awgn",
        bs_rx=(64,),
        cyclic_shifts=(1,),
        srs_estimators=("rkhs",),
        snr_db=(30.0,),
        device="cuda:0",
    )
    case = make_srs_case(
        config, rx_antennas=64, cyclic_shifts=1, estimator="rkhs", slot=0
    )
    v, h, p = torch.meshgrid(
        torch.arange(4, device="cuda"),
        torch.arange(8, device="cuda"),
        torch.arange(2, device="cuda"),
        indexing="ij",
    )
    phase = 0.37 * v + 0.83 * h + 0.7 * p
    physical = (torch.exp(1j * phase) * torch.where(p == 0, 1.0, 0.5)).reshape(64)
    tx = transmit_srs(
        case.pdus[0], case.carrier, slot_index=0, device="cuda:0", dtype=torch.complex64
    )
    received = tx.grid[..., 0, None] * physical
    outputs = _physical_estimates(case, received, "rkhs", derive_srs_receiver_tables())
    truth = physical[None, :, None].expand_as(outputs[0].Hest)
    relative = torch.linalg.vector_norm(
        outputs[0].Hest - truth
    ) / torch.linalg.vector_norm(truth)
    assert relative < 0.01


def test_srs_profile_captures_fixed_transmitter_and_physical_model() -> None:
    from aerial_lls.chest_model.srs import srs_profile

    identity, profile = srs_profile(CampaignConfig(families=("srs",), drops=1), 64, 4)
    assert len(identity) == 64
    assert profile["srs_configuration"]["sequence_id"] == 3
    assert profile["srs_configuration"]["configuration_index"] == 63
    assert profile["uma_fixed_configuration"]["parameter_version"] == "rel19"
    assert profile["uma_fixed_configuration"]["bs_pattern"] == "directional"
    assert profile["uma_fixed_configuration"]["ue_array"]["pattern"] == "isotropic"
    assert profile["port_order"] == "vertical,horizontal,polarization"
    assert profile["rx_array"]["m"] * profile["rx_array"]["n"] * 2 == 64


def test_profiles_follow_the_resolved_transmitter_and_receiver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aerial_lls.chest_model import srs

    resolve = srs.make_srs_case

    def authored_case(*args: Any, **kwargs: Any) -> SrsCaseConfig:
        case = resolve(*args, **kwargs)
        return replace(
            case,
            pdus=tuple(replace(pdu, sequence_id=17) for pdu in case.pdus),
            algorithm=replace(case.algorithm, normalization=0, constant_scaler=8192.0),
        )

    monkeypatch.setattr(srs, "make_srs_case", authored_case)
    config = CampaignConfig(
        families=("srs",),
        bs_rx=(4,),
        cyclic_shifts=(1,),
        srs_estimators=("mmse",),
        channel_model="awgn",
        drops=1,
        snr_db=(20.0,),
    )
    with CampaignMeasurement(config, config.groups()[0], "cpu") as measurement:
        profile = measurement.profiles()[0]
        assert profile["srs_configuration"]["sequence_id"] == 17
        assert profile["normalization"] == 0
        assert profile["constant_scaler"] == 8192.0
        rows, _ = measurement.evaluate(0)
        assert rows[0]["reference_energy"] > 0


def test_profiles_and_propagation_share_the_resolved_antenna_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aerial_lls.chest_model import channels

    resolve = channels.UmaConfig

    def authored_channel(**kwargs: Any) -> UmaConfig:
        return replace(resolve(**kwargs), bs_orientation_deg=(30.0, 7.0, 0.0))

    monkeypatch.setattr(channels, "UmaConfig", authored_channel)
    config = CampaignConfig(
        families=("srs",),
        bs_rx=(4,),
        cyclic_shifts=(1,),
        srs_estimators=("mmse",),
        drops=1,
        snr_db=(20.0,),
    )
    with CampaignMeasurement(config, config.groups()[0], "cpu") as measurement:
        profile = measurement.profiles()[0]
        assert list(profile["bs_orientation_deg"]) == [30.0, 7.0, 0.0]
        _, metadata = measurement.evaluate(0)
        assert metadata["links"][0]["config"]["bs_orientation_deg"] == [30.0, 7.0, 0.0]
