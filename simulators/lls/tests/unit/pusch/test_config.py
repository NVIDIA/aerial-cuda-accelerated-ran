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

"""Typed LLS PUSCH configuration adapter tests."""

from __future__ import annotations

import json

import pytest

from aerial_lls.pusch import (
    PuschCaseConfig,
    PuschConfigResolver,
    PuschScenarioSpec,
    TdlChannelConfig,
)
from aerial_lls.pusch.gentv_catalog import gentv_case_ids, gentv_manifest
from tests._paths import PROJECT_ROOT

ROOT = PROJECT_ROOT


def _manifest() -> dict[str, object]:
    return json.loads(
        (
            ROOT / "tests" / "fixtures" / "tc7201" / "tc7201_lls_semantic_manifest.json"
        ).read_text()
    )


def test_tc7201_resolves_exact_lls_configuration() -> None:
    config = PuschCaseConfig.from_semantic_manifest(_manifest())
    assert config.case_id == 7201
    assert config.carrier.subcarriers == 3276
    assert config.carrier.fft_size == 4096
    assert config.carrier.samples_per_slot == 61440
    assert config.carrier.tx_antennas == 4
    assert config.allocation.data_symbols == (
        1,
        2,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
    )
    assert config.allocation.data_resource_elements == 42588
    assert config.dmrs.symbols == (3,)
    assert config.dmrs.port_indices == (1,)
    assert config.dmrs.energy == 2.0
    assert config.coding.modulation == "QPSK"
    assert config.coding.target_code_rate == 193
    assert config.coding.transport_block_size == 16136
    assert config.coding.transport_crc == "24A"
    assert config.coding.base_graph == 2
    assert config.coding.code_blocks == 5
    assert config.coding.lifting_size == 352
    assert config.coding.lifting_set_index == 6
    assert config.coding.code_block_size == 3520
    assert config.coding.code_block_payload_size == 3256
    assert config.coding.filler_bits == 264
    assert config.coding.rate_matched_bits == 85176
    assert not config.transform_precoding
    assert not config.precoding_enabled
    assert config.channel.snr_db == 40
    assert config.channel.gain == 1
    assert config.channel.input_antennas == 4
    assert config.channel.output_antennas == 4
    assert config.channel.rng_seed == 7201
    assert config.channel.matrix_rng_offset == 69
    assert config.channel.fp16_algorithm == 2
    assert config.receiver.channel_estimator == 1
    assert config.receiver.mmse_delay_spread_option == 2
    assert config.receiver.delay_spread_seconds == 1e-6
    assert config.receiver.irc_enabled
    assert config.receiver.ldpc_max_iterations == 10
    assert not config.receiver.ldpc_early_termination_enabled
    assert config.receiver.ldpc_flags == 2


def test_configuration_rejects_unpinned_source() -> None:
    manifest = _manifest()
    manifest["source_revision"] = "different"
    with pytest.raises(ValueError, match="pinned LLS"):
        PuschCaseConfig.from_semantic_manifest(manifest)


@pytest.mark.parametrize(
    "duplex,expected",
    ((0, 0), (1, 1), (0.0, 0), (1.0, 1), ("0", 0), ("1", 1), (None, 1)),
)
def test_carrier_preserves_authored_duplex_and_defaults_to_tdd(
    duplex: int | float | str | None, expected: int
) -> None:
    """Preserve FDD/TDD selections and default an omitted duplex to TDD."""
    manifest = _manifest()
    carrier = manifest["configuration"]["carrier"]
    if duplex is None:
        carrier.pop("duplex", None)
    else:
        carrier["duplex"] = duplex
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    assert config.carrier.duplex == expected


@pytest.mark.parametrize("duplex", (-1, 2, "2", -0.1, 0.9, 1.9))
def test_carrier_rejects_unsupported_duplex(duplex: int | float | str) -> None:
    """Reject unsupported duplex values without truncating fractional inputs."""
    manifest = _manifest()
    manifest["configuration"]["carrier"]["duplex"] = duplex
    with pytest.raises(ValueError, match="duplex"):
        PuschCaseConfig.from_semantic_manifest(manifest)


def test_real_time_resolver_owns_an_immutable_authored_snapshot() -> None:
    manifest = _manifest()
    configuration = manifest["configuration"]
    assert isinstance(configuration, dict)
    spec = PuschScenarioSpec.from_sections(configuration)
    original_fingerprint = spec.fingerprint
    configuration["pusch"]["mcsIndex"] = 2

    resolved = PuschConfigResolver().resolve(spec)
    assert resolved.case_id == 7201
    assert resolved.coding.mcs_index == 1
    assert spec.fingerprint == original_fingerprint
    assert PuschConfigResolver.stages == (
        "validate_source",
        "resolve_carrier",
        "resolve_allocation_dmrs",
        "resolve_coding",
        "resolve_channel_rng",
        "resolve_receiver_harq",
        "resolve_fapi_fronthaul",
    )


def test_real_time_resolver_accepts_every_level1_oracle_row() -> None:
    resolver = PuschConfigResolver()
    resolved_case_ids = []
    for case_id in gentv_case_ids():
        manifest = gentv_manifest(case_id)
        spec = PuschScenarioSpec.from_semantic_manifest(manifest)
        resolved_case_ids.append(resolver.resolve(spec).case_id)
    assert tuple(resolved_case_ids) == gentv_case_ids()


def test_gentv_authoring_uses_readable_cfg_and_case_blocks() -> None:
    catalog_source = (
        ROOT / "src" / "aerial_lls" / "pusch" / "config_catalog.py"
    ).read_text(encoding="utf-8")

    assert "CFG = [" in catalog_source
    assert "UCI_CFG = [" in catalog_source
    assert "# base case" in catalog_source
    assert catalog_source.index("CFG = [") < catalog_source.index(
        "def build_pusch_system("
    )
    multi_ue = gentv_manifest(7155)["configuration"]["pusch_all"]
    assert [
        (pdu["rbStart"], pdu["rbSize"], pdu["mcsIndex"], pdu["nrOfLayers"])
        for pdu in multi_ue
    ] == [(0, 90, 2, 2), (91, 90, 2, 2), (181, 90, 2, 2)]
    negative = gentv_manifest(7705)["configuration"]["simulation"]["negTV"]
    assert negative["enable"] == 1
    assert negative["channel"] == ["PUSCH"]
    negative_fields = dict(
        zip(negative["pduFieldName"], negative["pduFieldValue"], strict=True)
    )
    assert negative_fields["pduBitmap"] == 4
    assert negative_fields["RNTI"] == 65535
    assert negative_fields["BWPSize"] == 276
    delay_case = gentv_manifest(7957)["configuration"]
    assert delay_case["channel"]["delay"] == 2.35e-6
    assert delay_case["simulation"]["timeDomainSim"] == 1
    assert "_BY_CASE" not in catalog_source
    assert "LLS_DEBUG_TX_XTF_CASE" not in catalog_source


def test_tc7417_resolves_lls_forced_zero_receive_boundary() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7417))
    assert config.force_receive_zero
    assert config.force_receive_value == 0


def test_tc7411_separates_shared_tdl_phase_seed_from_pdu_payload_seeds() -> None:
    manifest = gentv_manifest(7411)
    configuration = manifest["configuration"]
    assert isinstance(configuration, dict)
    pusch_all = configuration["pusch_all"]
    channel_all = configuration["channel_all"]
    assert isinstance(pusch_all, list)
    assert isinstance(channel_all, list)
    resolved = []
    for pusch, channel in zip(pusch_all, channel_all, strict=True):
        value = json.loads(json.dumps(manifest))
        value["configuration"]["pusch"] = pusch
        value["configuration"]["channel"] = channel
        resolved.append(PuschCaseConfig.from_semantic_manifest(value))
    assert [item.channel.rng_seed for item in resolved] == [7411, 7412]
    assert [item.channel.phase_rng_seed for item in resolved] == [7411, 7411]


def test_tc7491_level1_catalog_resolves_lls_ul_interference_boundary() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7491))
    assert config.interference is not None
    assert config.interference.count == 1
    assert config.interference.sir_db == 24.131746756198822
    assert config.interference.input_antennas == 4
    assert config.interference.output_antennas == 2
    assert config.interference.matrix_rng_offset == 18501


def test_tc7496_interference_matrix_follows_all_desired_ul_dl_tdl_phases() -> None:
    config = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7496))
    assert isinstance(config.channel, TdlChannelConfig)
    assert config.interference is not None
    assert config.interference.matrix_rng_offset == (
        69 + 3 * 2 * config.channel.phase_uniform_count
    )


def test_configuration_resolves_pi2_bpsk_mcs_table() -> None:
    manifest = _manifest()
    manifest["configuration"]["pusch"]["mcsTable"] = 4
    manifest["configuration"]["pusch"]["pi2BPSK"] = 1
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    assert config.coding.modulation_order == 1
    assert config.coding.modulation == "pi/2-BPSK"
    assert config.coding.target_code_rate == 314
    assert config.max_modulation_order == 6


def test_configuration_resolves_1024qam_mcs_table() -> None:
    manifest = _manifest()
    pusch = manifest["configuration"]["pusch"]
    pusch["mcsTable"] = 3
    pusch["mcsIndex"] = 26
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    assert config.coding.modulation_order == 10
    assert config.coding.modulation == "1024QAM"
    assert config.coding.target_code_rate == 948
    assert config.max_modulation_order == 10


def test_configuration_rejects_unimplemented_mcs_index() -> None:
    manifest = _manifest()
    manifest["configuration"]["pusch"]["mcsTable"] = 3
    manifest["configuration"]["pusch"]["mcsIndex"] = 28
    with pytest.raises(NotImplementedError, match="MCS table/index 3/"):
        PuschCaseConfig.from_semantic_manifest(manifest)


@pytest.mark.parametrize(
    "iterations,algorithm,consecutive,bad",
    [(4, "SAFEET", 2, 2), (8, "NBF", 3, 4)],
)
def test_authored_decoder_controls_survive_typed_conversion(
    iterations: int, algorithm: str, consecutive: int, bad: int
) -> None:
    from aerial_lls.pusch.gentv_catalog import gentv_manifest

    manifest = gentv_manifest(7208)
    manifest["configuration"]["simulation"]["alg"].update(
        LDPC_DMI_method="per_UE",
        LDPC_maxItr=20,
        LDPC_enableEarlyTerm=1,
        LDPC_earlyTermAlg=algorithm,
        LDPC_earlyTerm_NBF_num_consecutive_itr=consecutive,
        LDPC_earlyTerm_SAFEET_badItrThres=bad,
    )
    manifest["configuration"]["pusch"].update(
        ldpcMaxNumItrPerUe=iterations, ldpcEarlyTerminationPerUe=1
    )
    receiver = PuschCaseConfig.from_semantic_manifest(manifest).receiver
    assert (receiver.ldpc_max_iterations, receiver.ldpc_max_iterations_per_ue) == (
        20,
        iterations,
    )
    assert receiver.ldpc_early_termination_enabled
    assert receiver.ldpc_early_termination_per_ue_enabled
    assert (
        receiver.ldpc_early_termination_algorithm,
        receiver.ldpc_early_termination_consecutive_iterations,
        receiver.ldpc_early_termination_bad_iteration_threshold,
    ) == (algorithm, consecutive, bad)
