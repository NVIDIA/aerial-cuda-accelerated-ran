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

"""Canonical typed PUSCH configuration derived from LLS behavior.

The adapter resolves mutable LLS dictionaries once. Numerical
components consume only these immutable values and never inspect case tables.
"""

# Preserve compatibility initialization and rebinding order.
# isort: off
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
import hashlib
import json
from typing import Any, Literal, Mapping, Sequence, cast

from aerial_lls.case_policy import (
    ArtifactCompatibilityProfile,
    resolve_pusch_artifact_profile,
)
from aerial_lls.channel.config import (
    AwgnChannelConfig as SharedAwgnChannelConfig,
    AwgnInterferenceConfig as SharedAwgnInterferenceConfig,
    CdlChannelConfig as SharedCdlChannelConfig,
    TdlChannelConfig as SharedTdlChannelConfig,
)
from aerial_lls.channel.cdl_parameters import CDL_PARAM
# isort: on


LLS_SOURCE_REVISION = "1a26deb20912426e54fdc8609f6808eabc72c711"

_MCS_TABLE_1: tuple[tuple[int, float], ...] = (
    (2, 120),
    (2, 157),
    (2, 193),
    (2, 251),
    (2, 308),
    (2, 379),
    (2, 449),
    (2, 526),
    (2, 602),
    (2, 679),
    (4, 340),
    (4, 378),
    (4, 434),
    (4, 490),
    (4, 553),
    (4, 616),
    (4, 658),
    (6, 438),
    (6, 466),
    (6, 517),
    (6, 567),
    (6, 616),
    (6, 666),
    (6, 719),
    (6, 772),
    (6, 822),
    (6, 873),
    (6, 910),
    (6, 948),
)

_MCS_TABLE_2: tuple[tuple[int, float], ...] = (
    (2, 120),
    (2, 193),
    (2, 308),
    (2, 449),
    (2, 602),
    (4, 378),
    (4, 434),
    (4, 490),
    (4, 553),
    (4, 616),
    (4, 658),
    (6, 466),
    (6, 517),
    (6, 567),
    (6, 616),
    (6, 666),
    (6, 719),
    (6, 772),
    (6, 822),
    (6, 873),
    (8, 682.5),
    (8, 711),
    (8, 754),
    (8, 797),
    (8, 841),
    (8, 885),
    (8, 916.5),
    (8, 948),
)

_MCS_TABLE_3: tuple[tuple[int, float], ...] = (
    (2, 30),
    (2, 40),
    (2, 50),
    (2, 64),
    (2, 78),
    (2, 99),
    (2, 120),
    (2, 157),
    (2, 193),
    (2, 251),
    (2, 308),
    (2, 379),
    (2, 449),
    (2, 526),
    (2, 602),
    (4, 340),
    (4, 378),
    (4, 434),
    (4, 490),
    (4, 553),
    (4, 616),
    (6, 438),
    (6, 466),
    (6, 517),
    (6, 567),
    (6, 616),
    (6, 666),
    (6, 719),
    (6, 772),
)

_MCS_TABLE_4: tuple[tuple[int, float], ...] = (
    (2, 120),
    (2, 193),
    (2, 449),
    (4, 378),
    (4, 490),
    (4, 616),
    (6, 466),
    (6, 517),
    (6, 567),
    (6, 616),
    (6, 666),
    (6, 719),
    (6, 772),
    (6, 822),
    (6, 873),
    (8, 682.5),
    (8, 711),
    (8, 754),
    (8, 797),
    (8, 841),
    (8, 885),
    (8, 916.5),
    (8, 948),
    (10, 805.5),
    (10, 853),
    (10, 900.5),
    (10, 948),
)

_MCS_TABLE_5: tuple[tuple[int, float], ...] = (
    (2, 120),
    (2, 157),
    (2, 193),
    (2, 251),
    (2, 308),
    (2, 379),
    (2, 449),
    (2, 526),
    (2, 602),
    (2, 679),
    (4, 340),
    (4, 378),
    (4, 434),
    (4, 490),
    (4, 553),
    (4, 616),
    (4, 658),
    (6, 466),
    (6, 517),
    (6, 567),
    (6, 616),
    (6, 666),
    (6, 719),
    (6, 772),
    (6, 822),
    (6, 873),
    (6, 910),
    (6, 948),
)

_MCS_TABLE_6: tuple[tuple[int, float], ...] = (
    (2, 30),
    (2, 40),
    (2, 50),
    (2, 64),
    (2, 78),
    (2, 99),
    (2, 120),
    (2, 157),
    (2, 193),
    (2, 251),
    (2, 308),
    (2, 379),
    (2, 449),
    (2, 526),
    (2, 602),
    (2, 679),
    (4, 378),
    (4, 434),
    (4, 490),
    (4, 553),
    (4, 616),
    (4, 658),
    (4, 699),
    (4, 772),
    (6, 567),
    (6, 616),
    (6, 666),
    (6, 772),
)

_Z_LIST = (
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    3,
    6,
    12,
    24,
    48,
    96,
    192,
    384,
    5,
    10,
    20,
    40,
    80,
    160,
    320,
    7,
    14,
    28,
    56,
    112,
    224,
    9,
    18,
    36,
    72,
    144,
    288,
    11,
    22,
    44,
    88,
    176,
    352,
    13,
    26,
    52,
    104,
    208,
    15,
    30,
    60,
    120,
    240,
)

_TBS_TABLE = (
    24,
    32,
    40,
    48,
    56,
    64,
    72,
    80,
    88,
    96,
    104,
    112,
    120,
    128,
    136,
    144,
    152,
    160,
    168,
    176,
    184,
    192,
    208,
    224,
    240,
    256,
    272,
    288,
    304,
    320,
    336,
    352,
    368,
    384,
    408,
    432,
    456,
    480,
    504,
    528,
    552,
    576,
    608,
    640,
    672,
    704,
    736,
    768,
    808,
    848,
    888,
    928,
    984,
    1032,
    1064,
    1128,
    1160,
    1192,
    1224,
    1256,
    1288,
    1320,
    1352,
    1416,
    1480,
    1544,
    1608,
    1672,
    1736,
    1800,
    1864,
    1928,
    2024,
    2088,
    2152,
    2216,
    2280,
    2408,
    2472,
    2536,
    2600,
    2664,
    2728,
    2792,
    2856,
    2976,
    3104,
    3240,
    3368,
    3496,
    3624,
    3752,
    3824,
)

_CSI2_MAP_STARTS = (0, 4, 12, 16)
_CSI2_MAP_BUFFER = (
    5,
    5,
    4,
    4,
    4,
    8,
    10,
    5,
    2,
    11,
    20,
    8,
    8,
    8,
    3,
    3,
    5,
    7,
    8,
    11,
)


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _ldpc_dmi_method(value: Any) -> int:
    if isinstance(value, str):
        try:
            method = {"fixed": 0, "LUT_spef": 1, "per_UE": 2, "ML": 3}[value]
        except KeyError as error:
            raise ValueError(f"LDPC_DMI_method {value!r} is unsupported") from error
    else:
        method = _integer(value, "LDPC_DMI_method")
    if method not in (0, 1, 2, 3):
        raise ValueError(f"LDPC_DMI_method {value!r} is unsupported")
    return method


def _sequence(value: Any, name: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a sequence")
    return value


def _integer_tuple(value: Any, name: str) -> tuple[int, ...]:
    """Flatten MATLAB-style singleton columns into an integer tuple."""

    values: list[int] = []

    def append(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            for nested in item:
                append(nested)
        else:
            values.append(_integer(item, name))

    append(value)
    return tuple(values)


@dataclass(frozen=True, slots=True)
class CarrierConfig:
    numerology: int
    grid_resource_blocks: int
    subcarriers: int
    symbols_per_slot: int
    fft_size: int
    cp_long: int
    cp_short: int
    slot_index: int
    tx_antennas: int
    srs_receive_antennas: int
    fronthaul_downlink_ports: int
    fronthaul_uplink_ports: int
    cell_identity: int
    dmrs_type_a_position: int = 2
    frame_slot_index: int | None = None
    duplex: int = 1

    @classmethod
    def from_lls(
        cls, carrier: Mapping[str, Any], case_row: Mapping[str, Any]
    ) -> CarrierConfig:
        duplex = carrier.get("duplex", 1)
        if isinstance(duplex, str):
            duplex = int(duplex)
        if duplex not in (0, 1):
            raise ValueError("duplex must be 0 (FDD) or 1 (TDD)")
        duplex = _integer(duplex, "duplex")
        resource_blocks = _integer(carrier["N_grid_size_mu"], "N_grid_size_mu")
        subcarriers = 12 * resource_blocks
        fft_size = 1 << (subcarriers - 1).bit_length()
        numerology = _integer(carrier["mu"], "mu")
        # LLS updateCarrier derives the sample rate from the final grid and
        # numerology before OFDM.  Expressing its T_c/T_samp CP equations on
        # that updated sample grid gives the formulas below.
        cp_long = round((144 + 16 * 2**numerology) / 2048 * fft_size)
        cp_short = round(144 / 2048 * fft_size)
        return cls(
            numerology=numerology,
            grid_resource_blocks=resource_blocks,
            subcarriers=subcarriers,
            symbols_per_slot=14,
            fft_size=fft_size,
            cp_long=cp_long,
            cp_short=cp_short,
            slot_index=_integer(case_row["slotIdx"], "slotIdx"),
            tx_antennas=_integer(carrier["Nant_UE"], "Nant_UE"),
            srs_receive_antennas=_integer(
                carrier.get("Nant_gNB_srs", carrier["Nant_gNB"]),
                "Nant_gNB_srs",
            ),
            fronthaul_downlink_ports=_integer(
                carrier.get("N_FhPort_DL", carrier["Nant_gNB"]),
                "N_FhPort_DL",
            ),
            fronthaul_uplink_ports=_integer(
                carrier.get("N_FhPort_UL", carrier["Nant_gNB"]),
                "N_FhPort_UL",
            ),
            cell_identity=_integer(carrier["N_ID_CELL"], "N_ID_CELL"),
            dmrs_type_a_position=_integer(
                carrier.get("dmrsTypeAPos", 2), "dmrsTypeAPos"
            ),
            duplex=duplex,
        )

    @property
    def samples_per_slot(self) -> int:
        total = 0
        slot_in_subframe = self.slot_index % 2**self.numerology
        for symbol in range(self.symbols_per_slot):
            symbol_in_subframe = slot_in_subframe * self.symbols_per_slot + symbol + 1
            cp = (
                self.cp_long
                if symbol_in_subframe in (1, 1 + 7 * 2**self.numerology)
                else self.cp_short
            )
            total += self.fft_size + cp
        return total

    @property
    def subcarrier_spacing_hz(self) -> float:
        return 15e3 * 2**self.numerology

    @property
    def sample_rate_hz(self) -> float:
        return self.subcarrier_spacing_hz * self.fft_size

    @property
    def sample_period_seconds(self) -> float:
        return 1.0 / self.sample_rate_hz


@dataclass(frozen=True, slots=True)
class DmrsConfig:
    symbols: tuple[int, ...]
    max_length: int
    additional_position: int
    reported_additional_position: int
    scrambling_identity: int
    scid: int
    configuration_type: int
    mapping_type: int
    cdm_groups_without_data: int
    port_indices: tuple[int, ...]
    energy: float


@dataclass(frozen=True, slots=True)
class ResourceAllocation:
    bwp_start: int
    bwp_size: int
    rb_start: int
    rb_size: int
    start_prb_one_based: int
    start_symbol_one_based: int
    symbol_count: int
    data_symbols: tuple[int, ...]
    frequency_elements: int
    data_resource_elements: int
    layers: int


@dataclass(frozen=True, slots=True)
class CodingConfig:
    mcs_table: int
    mcs_index: int
    modulation_order: int
    modulation: str
    target_code_rate: float
    transport_block_size: int
    transport_crc: str
    base_graph: int
    code_blocks: int
    lifting_size: int
    lifting_set_index: int
    code_block_size: int
    code_block_payload_size: int
    filler_bits: int
    redundancy_version: int
    rate_matched_bits: int
    lbrm_enabled: bool
    nref: int


def with_pusch_runtime_overrides(
    config: "PuschCaseConfig",
    *,
    snr_db: float | None = None,
    seed: int | None = None,
) -> "PuschCaseConfig":
    """Return an immutable PUSCH config with explicit run-scoped overrides.

    The override changes the radio-link/RNG inputs only. It never mutates a
    cached catalog configuration or reinterprets the PUSCH allocation.
    """

    if not isinstance(config, PuschCaseConfig):
        raise TypeError("runtime overrides require a PuschCaseConfig")
    if snr_db is not None and not math.isfinite(float(snr_db)):
        raise ValueError("PUSCH SNR override must be finite")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("PUSCH seed override must be a nonnegative integer")
    channel = config.channel
    changes: dict[str, object] = {}
    if snr_db is not None:
        changes["snr_db"] = float(snr_db)
    if seed is not None:
        changes["rng_seed"] = seed
        if isinstance(channel, TdlChannelConfig):
            changes["phase_rng_seed"] = seed
        elif isinstance(channel, CdlChannelConfig):
            changes["fixture_seed"] = seed
    if not changes:
        return config
    return replace(config, channel=replace(channel, **changes))


# Propagation contracts are owned by ``aerial_lls.channel``.  These assignments
# preserve the long-standing PUSCH import surface while all resolvers and
# ``isinstance`` checks use the neutral classes.
AwgnChannelConfig = SharedAwgnChannelConfig
TdlChannelConfig = SharedTdlChannelConfig
CdlChannelConfig = SharedCdlChannelConfig
ChannelConfig = AwgnChannelConfig | TdlChannelConfig | CdlChannelConfig
AwgnInterferenceConfig = SharedAwgnInterferenceConfig


PuschReceiverPipeline = Literal["general"]


@dataclass(frozen=True, slots=True)
class PuschReceiverConfig:
    """Receiver selectors observable in PUSCH gNB artifacts."""

    pipeline: PuschReceiverPipeline
    channel_estimator: int
    mmse_delay_spread_option: int
    delay_spread_seconds: float
    irc_enabled: bool
    tdi_mode: int
    cfo_estimation_enabled: bool
    cfo_correction_enabled: bool
    weighted_average_cfo_enabled: bool
    timing_estimation_enabled: bool
    timing_correction_enabled: bool
    ldpc_max_iterations: int
    ldpc_dmi_method: int
    ldpc_max_iterations_per_ue: int
    ldpc_early_termination_enabled: bool
    ldpc_flags: int
    uci_list_length: int
    rssi_measurement_enabled: bool
    sinr_measurement_enabled: bool
    pusch_sinr_selector: int
    genie_measurements_enabled: bool
    genie_channel_enabled: bool
    genie_equalizer_enabled: bool
    covariance_regularizer: float
    covariance_shrinkage_enabled: bool
    covariance_shrinkage_method: int
    covariance_frequency_average_enabled: bool
    covariance_frequency_window: int
    covariance_frequency_threshold_db: float
    subslot_processing_option: int
    instant_equalizer_cfo_correction_enabled: bool
    dft_use_virtual_prbs: bool = True
    dft_virtual_prb_delay_spread_seconds: float = 1e-6
    dft_per_stream: bool = False
    ldpc_early_termination_per_ue_enabled: bool = False
    ldpc_early_termination_algorithm: str = "SAFEET"
    ldpc_early_termination_consecutive_iterations: int = 2
    ldpc_early_termination_bad_iteration_threshold: int = 2
    uci_dtx_enabled: bool = True
    uci_dtx_threshold: float = 1.0

    def __post_init__(self) -> None:
        # MATLAB formatU32Struct stores this FAPI field as uint32, while
        # cuPHY consumes a float. Reject values that would change in FAPI.
        threshold = self.uci_dtx_threshold
        if not 0 <= threshold <= 0xFFFFFFFF or threshold != math.trunc(threshold):
            raise ValueError(
                "PUSCH DTXthreshold must be a finite nonnegative whole value "
                "representable as uint32"
            )


@dataclass(frozen=True, slots=True)
class PuschHarqConfig:
    """Resolved LLS automatic HARQ scheduler and soft-buffer policy."""

    enabled: bool
    minimum_transmissions: int
    maximum_transmissions: int
    redundancy_versions: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PuschScenarioSpec:
    """Immutable authored input to the real-time PUSCH resolver.

    The JSON snapshot separates the production resolver input from the frozen
    case catalog: callers may author the configuration sections directly,
    while catalog manifests remain regression-oracle adapters.
    """

    source_revision: str
    _configuration_json: str = field(repr=False)
    schema: str = "lls.pusch-scenario-spec.v1"

    @classmethod
    def from_sections(
        cls,
        configuration: Mapping[str, Any],
        *,
        source_revision: str = LLS_SOURCE_REVISION,
    ) -> PuschScenarioSpec:
        if not isinstance(configuration, Mapping):
            raise TypeError("PUSCH scenario configuration must be a mapping")
        snapshot = json.dumps(
            configuration,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return cls(str(source_revision), snapshot)

    @classmethod
    def from_semantic_manifest(cls, manifest: Mapping[str, Any]) -> PuschScenarioSpec:
        if not isinstance(manifest, Mapping):
            raise TypeError("semantic manifest must be a mapping")
        configuration = manifest.get("configuration")
        if not isinstance(configuration, Mapping):
            raise TypeError("configuration must be a mapping")
        return cls.from_sections(
            configuration,
            source_revision=str(manifest.get("source_revision", "")),
        )

    @property
    def configuration(self) -> dict[str, Any]:
        return json.loads(self._configuration_json)

    @property
    def fingerprint(self) -> str:
        payload = f"{self.schema}\0{self.source_revision}\0{self._configuration_json}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_semantic_manifest(self) -> dict[str, Any]:
        return {
            "source_revision": self.source_revision,
            "configuration": self.configuration,
        }


@dataclass(frozen=True, slots=True)
class PuschCaseConfig:
    case_id: int
    source_revision: str
    carrier: CarrierConfig
    allocation: ResourceAllocation
    dmrs: DmrsConfig
    coding: CodingConfig
    channel: ChannelConfig
    interference: AwgnInterferenceConfig | None
    receiver: PuschReceiverConfig
    harq: PuschHarqConfig
    rnti: int
    harq_process_id: int
    data_scrambling_identity: int
    transform_precoding: bool
    precoding_enabled: bool
    precoding_matrix_index: int
    normalize_power_over_layers: bool
    pdu_bitmap: int
    harq_ack_bit_length: int
    csi_part1_bit_length: int
    csi_part2_bit_length: int
    forced_csi2_bit_length: int
    csi2_fapi_v3_enabled: bool
    csi_part2_flag: int
    csi2_report_count: int
    csi2_map_indices: tuple[int, ...]
    csi2_part1_parameter_counts: tuple[int, ...]
    csi2_parameter_offsets: tuple[int, ...]
    csi2_parameter_sizes: tuple[int, ...]
    csi2_parameter_values: tuple[int, ...]
    csi_rank: int
    rank_bit_offset: int
    rank_bit_size: int
    pusch_identity: int
    group_or_sequence_hopping: int
    ue_index: int
    ue_group_index: int
    alpha_scaling: float
    beta_offset_harq_ack: float
    beta_offset_csi1: float
    beta_offset_csi2: float
    max_layers: int
    max_modulation_order: int
    lbrm_resource_blocks: int
    ul_receive_beamforming_enabled: bool
    cell_config_ports: int
    dynamic_beamforming_enabled: bool
    static_dynamic_beamforming_enabled: bool
    per_prg_channel_estimation_enabled: bool
    num_prgs: int
    prg_size: int
    digital_beamforming_interfaces: int
    beam_indices: tuple[int, ...]
    bfp_for_cuphy: int
    fixed_point_for_cuphy: int
    ul_gain_calibration: float
    oran_maximum_resource_elements: int
    maximum_uplink_amplitude: float
    fo_forget_coefficient: float
    fo_compensation_buffer: complex
    force_receive_zero: bool
    force_receive_value: int
    artifact_chest_debug_enabled: bool
    csi2_maps_count: int
    csi2_maps_sum_of_parameter_sizes: tuple[int, ...]
    csi2_maps_buffer_start_indices: tuple[int, ...]
    csi2_maps_buffer: tuple[int, ...]
    artifact_profile: ArtifactCompatibilityProfile = ArtifactCompatibilityProfile()

    @property
    def receiver_symbols(self) -> tuple[int, ...]:
        """Symbols carrying PUSCH data or partially punctured DMRS data."""

        if self.dmrs.cdm_groups_without_data == 1:
            return tuple(sorted((*self.allocation.data_symbols, *self.dmrs.symbols)))
        return self.allocation.data_symbols

    @classmethod
    def from_semantic_manifest(cls, manifest: Mapping[str, Any]) -> PuschCaseConfig:
        """Compatibility adapter from a frozen/oracle-style manifest."""

        return PuschConfigResolver().resolve(
            PuschScenarioSpec.from_semantic_manifest(manifest)
        )

    @classmethod
    def _resolve_scenario_spec(cls, spec: PuschScenarioSpec) -> PuschCaseConfig:
        configuration = _pusch_scenario_configuration(spec)
        case_row = configuration["case_table_row"]
        carrier_mapping = configuration["carrier"]
        pusch = configuration["pusch"]
        channel_mapping = configuration["channel"]
        simulation = configuration["simulation"]
        if not all(
            isinstance(value, Mapping)
            for value in (case_row, carrier_mapping, pusch, channel_mapping, simulation)
        ):
            raise TypeError("resolved PUSCH configuration sections must be mappings")
        oran_compression = simulation.get("oranComp", {})
        if not isinstance(oran_compression, Mapping):
            raise TypeError("simulation.oranComp must be a mapping")
        beamforming = simulation.get("bfw", {})
        if not isinstance(beamforming, Mapping):
            raise TypeError("simulation.bfw must be a mapping")
        generation = simulation.get("genTV", {})
        if not isinstance(generation, Mapping):
            raise TypeError("simulation.genTV must be a mapping")

        case_id = _integer(case_row["caseNum"], "caseNum")
        carrier = CarrierConfig.from_lls(carrier_mapping, case_row)
        dmrs, allocation = _resolve_pusch_resource_configuration(
            pusch, carrier, case_row
        )
        coding = _derive_coding(pusch, allocation)
        rng = configuration.get("rng")
        algorithms = simulation.get("alg")
        if not isinstance(rng, Mapping) or not isinstance(algorithms, Mapping):
            raise TypeError("rng and simulation.alg must be mappings")
        if str(rng["family"]).lower() != "threefry":
            raise NotImplementedError("the PUSCH slices require MATLAB Threefry")
        channel = _resolve_pusch_channel_configuration(
            channel_mapping=channel_mapping,
            carrier_mapping=carrier_mapping,
            rng=rng,
            pusch=pusch,
            simulation=simulation,
            carrier=carrier,
            case_id=case_id,
        )
        interference = _resolve_pusch_interference_configuration(
            configuration=configuration,
            case_id=case_id,
            channel=channel,
            simulation=simulation,
            carrier_mapping=carrier_mapping,
            rng=rng,
        )
        receiver = _resolve_pusch_receiver_configuration(
            case_id=case_id, simulation=simulation, algorithms=algorithms, pusch=pusch
        )
        harq = _resolve_pusch_harq_configuration(simulation)
        pdu_bitmap = _integer(pusch["pduBitmap"], "pduBitmap")
        uci_present = bool(pdu_bitmap & (1 << 1))
        harq_ack_length = _integer(pusch.get("harqAckBitLength", 0), "harqAckBitLength")
        csi_part1_length = _integer(
            pusch.get("csiPart1BitLength", 0), "csiPart1BitLength"
        )
        csi_part2_configured = _integer(
            pusch.get("csiPart2BitLength", 0), "csiPart2BitLength"
        )
        dynamic_csi2, live_csi2_enabled = _resolve_pusch_csi_part2_report_fields(
            case_id, simulation, pusch
        )
        csi2_fapi_v3_enabled = live_csi2_enabled or dynamic_csi2 is not None
        # ``enable_multi_csiP2_fapiv3`` selects the API for the whole cell,
        # while ``flagCsiPart2`` selects CSI-Part-2 for one PDU.  Keep those
        # concepts separate: pattern 103 deliberately mixes four PDUs with
        # the flag clear and four with it set in the same slot.  Legacy CSI2
        # derives presence from pduBitmap bit 5, matching LLS's conversion
        # before gNB receiver/TV serialization.
        legacy_csi2_metadata_conversion = bool(
            _integer(
                simulation.get("legacy_csi2_metadata_conversion", 1),
                "legacy_csi2_metadata_conversion",
            )
        )
        csi_part2_flag = _pusch_csi_part2_presence_flag(
            pusch=pusch,
            live_csi2_enabled=live_csi2_enabled,
            legacy_csi2_metadata_conversion=legacy_csi2_metadata_conversion,
            pdu_bitmap=pdu_bitmap,
            dynamic_csi2=dynamic_csi2,
        )
        if dynamic_csi2 is None:
            csi2_map_indices: tuple[int, ...] = ()
            csi2_part1_parameter_counts: tuple[int, ...] = ()
            csi2_parameter_offsets: tuple[int, ...] = ()
            csi2_parameter_sizes: tuple[int, ...] = ()
            csi2_parameter_values: tuple[int, ...] = ()
        else:
            (
                csi2_map_indices,
                csi2_part1_parameter_counts,
                csi2_parameter_offsets,
                csi2_parameter_sizes,
                csi2_parameter_values,
            ) = dynamic_csi2
        rank_overrides = {
            # LLS UCI_CFG fields were not retained by the original semantic
            # catalog exporter. Freeze the fields that affect migrated cases.
            7528: (2, 1, 2),
        }
        rank, rank_bit_offset, rank_bit_size = rank_overrides.get(
            case_id,
            (
                _integer(pusch.get("rank", 1), "rank"),
                _integer(pusch.get("rankBitOffset", 0), "rankBitOffset"),
                _integer(pusch.get("rankBitSize", 2), "rankBitSize"),
            ),
        )
        csi_part2_length = csi_part2_configured
        # LLS uses 255 as an unconfigured CSI2 sentinel in its mutable base
        # PDU. It is not an on-air bit length and resolves to zero unless a
        # case explicitly configures CSI2.
        if not uci_present:
            harq_ack_length = 0
            csi_part1_length = 0
            csi_part2_length = 0
        else:
            forced_csi2_length = _integer(
                simulation.get("forceCsiPart2Length", 0),
                "forceCsiPart2Length",
            )
            if forced_csi2_length:
                csi_part2_length = forced_csi2_length
            elif csi2_fapi_v3_enabled:
                csi_part2_length = _pusch_fapi_v3_csi_part2_length(
                    csi_part2_flag=csi_part2_flag,
                    csi2_part1_parameter_counts=csi2_part1_parameter_counts,
                    csi2_parameter_sizes=csi2_parameter_sizes,
                    csi2_parameter_values=csi2_parameter_values,
                    csi2_map_indices=csi2_map_indices,
                )
            elif pdu_bitmap & (1 << 5):
                # LLS UEtransmitter derives the legacy CSI-Part-2 payload
                # size from rank whenever bitmap bit 5 is set; the mutable
                # PDU's 0/255 csiPart2BitLength value is not the on-air size.
                csi_part2_length = 5 if rank in (1, 2) else 4
            else:
                csi_part2_length = 0
        return cls(
            case_id=case_id,
            source_revision=LLS_SOURCE_REVISION,
            carrier=carrier,
            allocation=allocation,
            dmrs=dmrs,
            coding=coding,
            channel=channel,
            interference=interference,
            receiver=receiver,
            harq=harq,
            rnti=_integer(pusch["RNTI"], "RNTI"),
            harq_process_id=_integer(pusch.get("harqProcessID", 0), "harqProcessID"),
            data_scrambling_identity=_integer(
                pusch["dataScramblingId"], "dataScramblingId"
            ),
            transform_precoding=_integer(
                pusch["TransformPrecoding"], "TransformPrecoding"
            )
            == 0,
            precoding_enabled=bool(_integer(pusch["prcdBf"], "prcdBf")),
            precoding_matrix_index=_integer(pusch["prcdBf"], "prcdBf"),
            normalize_power_over_layers=bool(
                _integer(
                    simulation["normalize_pusch_tx_power_over_layers"],
                    "normalize_pusch_tx_power_over_layers",
                )
            ),
            pdu_bitmap=pdu_bitmap,
            harq_ack_bit_length=harq_ack_length,
            csi_part1_bit_length=csi_part1_length,
            csi_part2_bit_length=csi_part2_length,
            forced_csi2_bit_length=_integer(
                simulation.get("forceCsiPart2Length", 0),
                "forceCsiPart2Length",
            ),
            csi2_fapi_v3_enabled=csi2_fapi_v3_enabled,
            csi_part2_flag=csi_part2_flag,
            csi2_report_count=len(csi2_map_indices),
            csi2_map_indices=csi2_map_indices,
            csi2_part1_parameter_counts=csi2_part1_parameter_counts,
            csi2_parameter_offsets=csi2_parameter_offsets,
            csi2_parameter_sizes=csi2_parameter_sizes,
            csi2_parameter_values=csi2_parameter_values,
            csi_rank=rank,
            rank_bit_offset=rank_bit_offset,
            rank_bit_size=rank_bit_size,
            pusch_identity=_integer(pusch["puschIdentity"], "puschIdentity"),
            group_or_sequence_hopping=_integer(
                pusch["groupOrSequenceHopping"], "groupOrSequenceHopping"
            ),
            ue_index=_integer(pusch["idxUE"], "idxUE"),
            ue_group_index=_integer(pusch["idxUeg"], "idxUeg"),
            alpha_scaling=float(pusch["alphaScaling"]),
            beta_offset_harq_ack=float(pusch["betaOffsetHarqAck"]),
            beta_offset_csi1=float(pusch["betaOffsetCsi1"]),
            beta_offset_csi2=float(pusch["betaOffsetCsi2"]),
            max_layers=_integer(pusch["maxLayers"], "maxLayers"),
            # LLS gives table 4 (FAPI selector 3) the 1024-QAM ceiling and
            # resolves the remaining non-table-2 PUSCH tables to the
            # receiver's 64-QAM ceiling. This includes both pi/2-BPSK table
            # selectors (4 and 5).
            max_modulation_order=(
                10
                if _integer(pusch["mcsTable"], "mcsTable") == 3
                else 6
                if _integer(pusch["mcsTable"], "mcsTable") in (0, 2, 4, 5)
                else _integer(pusch["maxQm"], "maxQm")
            ),
            lbrm_resource_blocks=_integer(pusch["n_PRB_LBRM"], "n_PRB_LBRM"),
            ul_receive_beamforming_enabled=bool(
                _integer(simulation.get("enableUlRxBf", 0), "enableUlRxBf")
            ),
            cell_config_ports=_integer(
                simulation.get(
                    "CellConfigPorts",
                    carrier_mapping.get("N_FhPort_UL", carrier_mapping["Nant_gNB"]),
                ),
                "CellConfigPorts",
            ),
            dynamic_beamforming_enabled=bool(
                _integer(simulation.get("enable_dynamic_BF", 0), "enable_dynamic_BF")
            ),
            static_dynamic_beamforming_enabled=bool(
                _integer(
                    simulation.get("enable_static_dynamic_beamforming", 0),
                    "enable_static_dynamic_beamforming",
                )
            ),
            per_prg_channel_estimation_enabled=bool(
                _integer(
                    pusch.get(
                        "enable_prg_chest",
                        beamforming.get("enable_prg_chest", 0),
                    ),
                    "enable_prg_chest",
                )
            ),
            num_prgs=_integer(pusch.get("numPRGs", 1), "numPRGs"),
            prg_size=_integer(pusch.get("prgSize", allocation.rb_size), "prgSize"),
            digital_beamforming_interfaces=_integer(
                pusch.get("digBFInterfaces", 0), "digBFInterfaces"
            ),
            beam_indices=tuple(
                _integer(value, "beamIdx") for value in pusch.get("beamIdx", ())
            ),
            bfp_for_cuphy=_integer(simulation.get("BFPforCuphy", 14), "BFPforCuphy"),
            fixed_point_for_cuphy=_integer(
                simulation.get("FixedPointforCuphy", 0),
                "FixedPointforCuphy",
            ),
            ul_gain_calibration=float(simulation.get("ul_gain_calibration", 48.68)),
            oran_maximum_resource_elements=_integer(
                oran_compression.get("Nre_max", carrier.grid_resource_blocks * 12),
                "oranComp.Nre_max",
            ),
            maximum_uplink_amplitude=float(oran_compression.get("max_amp_ul", 65504.0)),
            fo_forget_coefficient=float(pusch.get("foForgetCoeff", 0.0)),
            fo_compensation_buffer=complex(pusch.get("foCompensationBuffer", 1.0)),
            force_receive_zero=bool(
                _integer(simulation.get("forceRxZero", 0), "forceRxZero")
            ),
            # LLS applies these negative-TV controls after its first FP16
            # projection. The frozen catalog predates exporting SimCtrl's
            # forceRxVal field, so retain the source-defined case mapping.
            force_receive_value={7950: 1, 7951: 2, 7952: 3, 7953: 4}.get(case_id, 0),
            artifact_chest_debug_enabled=bool(
                _integer(
                    generation.get("enable_logging_dbg_pusch_chest", 1),
                    "genTV.enable_logging_dbg_pusch_chest",
                )
            ),
            csi2_maps_count=_integer(simulation.get("nCsi2Maps", 4), "nCsi2Maps"),
            csi2_maps_sum_of_parameter_sizes=_integer_tuple(
                simulation.get("csi2Maps_sumOfPrmSizes", [2, 3, 2, 2]),
                "csi2Maps_sumOfPrmSizes",
            ),
            csi2_maps_buffer_start_indices=_integer_tuple(
                simulation.get("csi2Maps_bufferStartIdxs", [0, 4, 12, 16]),
                "csi2Maps_bufferStartIdxs",
            ),
            csi2_maps_buffer=_integer_tuple(
                simulation.get(
                    "csi2Maps_buffer",
                    [5, 5, 4, 4, 4, 8, 10, 5, 2, 11, 20, 8, 8, 8, 3, 3, 5, 7, 8, 11],
                ),
                "csi2Maps_buffer",
            ),
            artifact_profile=resolve_pusch_artifact_profile(case_id),
        )


class PuschConfigResolver:
    """Pure ordered PUSCH configuration resolver.

    Resolution performs no RNG draws, device work, or catalog lookup. Frozen
    Level-1 manifests can feed this resolver as parity oracles, but are not an
    execution dependency of the resolver itself.
    """

    stages = (
        "validate_source",
        "resolve_carrier",
        "resolve_allocation_dmrs",
        "resolve_coding",
        "resolve_channel_rng",
        "resolve_receiver_harq",
        "resolve_fapi_fronthaul",
    )

    def resolve(self, spec: PuschScenarioSpec) -> PuschCaseConfig:
        if not isinstance(spec, PuschScenarioSpec):
            raise TypeError("PUSCH resolver requires a PuschScenarioSpec")
        return PuschCaseConfig._resolve_scenario_spec(spec)

    def resolve_sections(
        self,
        configuration: Mapping[str, Any],
        *,
        source_revision: str = LLS_SOURCE_REVISION,
    ) -> PuschCaseConfig:
        return self.resolve(
            PuschScenarioSpec.from_sections(
                configuration,
                source_revision=source_revision,
            )
        )


def _pusch_lifting_set_index(lifting_index: int) -> int:
    """Select the authored lifting-size family using the original ordered index bounds."""
    for maximum_index, set_index in (
        (7, 1),
        (15, 2),
        (22, 3),
        (28, 4),
        (34, 5),
        (40, 6),
        (45, 7),
    ):
        if lifting_index <= maximum_index:
            return set_index
    return 8


def _resolve_pusch_modulation_and_rate(pusch, mcs_table, mcs_index, explicit_coding):
    """Resolve authored MCS modulation and rate, including explicit coding and pi-over-two BPSK."""
    try:
        (modulation_order, target_code_rate) = {
            0: _MCS_TABLE_1,
            1: _MCS_TABLE_2,
            2: _MCS_TABLE_3,
            3: _MCS_TABLE_4,
            4: _MCS_TABLE_5,
            5: _MCS_TABLE_6,
        }[mcs_table][mcs_index]
    except (KeyError, IndexError) as error:
        if not explicit_coding:
            raise NotImplementedError(
                f"PUSCH MCS table/index {mcs_table}/{mcs_index} is not migrated"
            ) from error
        modulation_order = _integer(pusch["qamModOrder"], "qamModOrder")
        target_code_rate = float(pusch["targetCodeRate"]) / 10
    if bool(_integer(pusch.get("pi2BPSK", 0), "pi2BPSK")) and (
        mcs_table == 4 and mcs_index <= 1 or (mcs_table == 5 and mcs_index <= 5)
    ):
        modulation_order //= 2
        target_code_rate *= 2
    return (modulation_order, target_code_rate)


def _derive_pusch_transport_block_size(
    pusch,
    allocation,
    explicit_coding,
    mcs_index,
    tables,
    mcs_table,
    target_code_rate,
    modulation_order,
):
    """Derive the existing explicit or resource-based PUSCH transport block size."""
    if explicit_coding and mcs_index >= len(tables.get(mcs_table, ())):
        transport_block_size = 8 * _integer(pusch["TBSize"], "TBSize")
    else:
        nre = (
            min(156, allocation.data_resource_elements / allocation.rb_size)
            * allocation.rb_size
        )
        ninfo = nre * (target_code_rate / 1024) * modulation_order * allocation.layers
        if ninfo <= 3824:
            n = max(3, math.floor(math.log2(ninfo)) - 6)
            ninfo_prime = max(24, 2**n * math.floor(ninfo / 2**n))
            transport_block_size = next(
                (value for value in _TBS_TABLE if value >= ninfo_prime)
            )
        else:
            n = math.floor(math.log2(ninfo - 24)) - 5
            ninfo_prime = max(3840, 2**n * math.floor((ninfo - 24) / 2**n + 0.5))
            if target_code_rate / 1024 < 0.25:
                temporary_blocks = math.ceil((ninfo_prime + 24) / 3816)
                transport_block_size = (
                    8
                    * temporary_blocks
                    * math.ceil((ninfo_prime + 24) / (8 * temporary_blocks))
                    - 24
                )
            elif ninfo_prime > 8424:
                temporary_blocks = math.ceil((ninfo_prime + 24) / 8424)
                transport_block_size = (
                    8
                    * temporary_blocks
                    * math.ceil((ninfo_prime + 24) / (8 * temporary_blocks))
                    - 24
                )
            else:
                transport_block_size = 8 * math.ceil((ninfo_prime + 24) / 8) - 24
    return transport_block_size


def _derive_pusch_lifting_parameters(
    base_graph, transport_with_crc, code_block_payload
):
    """Derive the lifting size, lifting family and encoded code-block size."""
    kb = (
        22
        if base_graph == 1
        else 10
        if transport_with_crc > 640
        else 9
        if transport_with_crc > 560
        else 8
        if transport_with_crc > 192
        else 6
    )
    (lifting_index, lifting_size) = min(
        enumerate(_Z_LIST),
        key=lambda item: (
            item[1] * kb - code_block_payload
            if item[1] * kb >= code_block_payload
            else math.inf
        ),
    )
    lifting_set_index = _pusch_lifting_set_index(lifting_index)
    code_block_size = lifting_size * (22 if base_graph == 1 else 10)
    return (lifting_size, lifting_set_index, code_block_size)


def _derive_pusch_lbrm_reference_size(pusch, mcs_table, code_blocks):
    """Derive limited-buffer rate-matching enablement and the existing reference size."""
    lbrm_enabled = bool(_integer(pusch.get("I_LBRM", 0), "I_LBRM"))
    nref = 0
    if lbrm_enabled:
        max_layers = min(_integer(pusch["maxLayers"], "maxLayers"), 4)
        max_qm = 10 if mcs_table == 3 else 8 if mcs_table == 1 else 6
        n_prb_lbrm = _integer(pusch["n_PRB_LBRM"], "n_PRB_LBRM")
        ninfo_lbrm = 156 * n_prb_lbrm * max_qm * (948 / 1024) * max_layers
        n_lbrm = math.floor(math.log2(ninfo_lbrm - 24)) - 5
        ninfo_prime_lbrm = max(
            3840, 2**n_lbrm * math.floor((ninfo_lbrm - 24) / 2**n_lbrm + 0.5)
        )
        c_lbrm = math.ceil((ninfo_prime_lbrm + 24) / 8424)
        tbs_lbrm = 8 * c_lbrm * math.ceil((ninfo_prime_lbrm + 24) / (8 * c_lbrm)) - 24
        nref = math.floor(tbs_lbrm / (code_blocks * (2 / 3)))
    return (lbrm_enabled, nref)


def _pusch_scenario_configuration(spec):
    """Read the pinned PUSCH scenario configuration and validate its source and mapping boundary."""
    manifest = spec.to_semantic_manifest()
    if manifest.get("source_revision") != LLS_SOURCE_REVISION:
        raise ValueError("semantic manifest does not match the pinned LLS source")
    configuration = manifest["configuration"]
    if not isinstance(configuration, Mapping):
        raise TypeError("configuration must be a mapping")
    return configuration


def _resolve_pusch_resource_configuration(pusch, carrier, case_row):
    """Resolve authored DMRS and resource allocation together with their shared symbol and port metadata."""
    layers = _integer(pusch["nrOfLayers"], "nrOfLayers")
    dmrs_mask = tuple(
        (
            _integer(value, "DmrsSymbPos")
            for value in _sequence(pusch["DmrsSymbPos"], "DmrsSymbPos")
        )
    )
    if len(dmrs_mask) != carrier.symbols_per_slot:
        raise ValueError("DmrsSymbPos must cover one complete slot")
    dmrs_symbols = tuple(
        (index + 1 for (index, present) in enumerate(dmrs_mask) if present)
    )
    if not dmrs_symbols:
        raise ValueError("at least one DMRS symbol is required")
    cdm_groups = _integer(pusch["numDmrsCdmGrpsNoData"], "numDmrsCdmGrpsNoData")
    if cdm_groups not in (1, 2):
        raise ValueError("only one or two DMRS CDM groups are supported")
    port_indices = _resolve_pusch_dmrs_ports(pusch, layers)
    dmrs_runs: list[list[int]] = []
    for symbol in dmrs_symbols:
        if not dmrs_runs or symbol != dmrs_runs[-1][-1] + 1:
            dmrs_runs.append([symbol])
        else:
            dmrs_runs[-1].append(symbol)
    authored_max_length = case_row.get("maxLen", pusch.get("maxLength"))
    dmrs_max_length = (
        max((len(run) for run in dmrs_runs))
        if authored_max_length is None
        else _integer(authored_max_length, "maxLen")
    )
    reported_dmrs_additional_position = _integer(
        case_row.get(
            "addPos",
            len(dmrs_runs) - 1
            if authored_max_length is None
            else len(dmrs_symbols) // dmrs_max_length - 1,
        ),
        "addPos",
    )
    dmrs_additional_position = reported_dmrs_additional_position
    if len(dmrs_symbols) > dmrs_max_length * (dmrs_additional_position + 1):
        # A small set of LLS multi-PDU rows changes the DMRS pattern on
        # later PDUs without changing the shared CFG table row. Recover
        # those PDU-local maxLength/addPos values from the resolved mask.
        dmrs_max_length = max((len(run) for run in dmrs_runs))
        dmrs_additional_position = len(dmrs_runs) - 1
    dmrs = DmrsConfig(
        symbols=dmrs_symbols,
        max_length=dmrs_max_length,
        additional_position=dmrs_additional_position,
        reported_additional_position=reported_dmrs_additional_position,
        scrambling_identity=_integer(pusch["DmrsScramblingId"], "DmrsScramblingId"),
        scid=_integer(pusch["SCID"], "SCID"),
        configuration_type=_integer(pusch["dmrsConfigType"], "dmrsConfigType"),
        mapping_type=_integer(pusch.get("DmrsMappingType", 0), "DmrsMappingType"),
        cdm_groups_without_data=cdm_groups,
        port_indices=port_indices,
        energy=2.0 if cdm_groups == 2 else 1.0,
    )
    start_symbol = _integer(pusch["StartSymbolIndex"], "StartSymbolIndex") + 1
    symbol_count = _integer(pusch["NrOfSymbols"], "NrOfSymbols")
    scheduled = range(start_symbol, start_symbol + symbol_count)
    data_symbols = tuple((symbol for symbol in scheduled if symbol not in dmrs_symbols))
    rb_size = _integer(pusch["rbSize"], "rbSize")
    frequency_elements = 12 * rb_size
    data_resource_elements = int(
        frequency_elements
        * (len(data_symbols) + (len(dmrs_symbols) / 2 if cdm_groups == 1 else 0))
    )
    allocation = ResourceAllocation(
        bwp_start=_integer(pusch["BWPStart"], "BWPStart"),
        bwp_size=_integer(pusch["BWPSize"], "BWPSize"),
        rb_start=_integer(pusch["rbStart"], "rbStart"),
        rb_size=rb_size,
        start_prb_one_based=_integer(pusch["BWPStart"], "BWPStart")
        + _integer(pusch["rbStart"], "rbStart")
        + 1,
        start_symbol_one_based=start_symbol,
        symbol_count=symbol_count,
        data_symbols=data_symbols,
        frequency_elements=frequency_elements,
        data_resource_elements=data_resource_elements,
        layers=layers,
    )
    return (dmrs, allocation)


def _resolve_pusch_channel_configuration(
    channel_mapping, carrier_mapping, rng, pusch, simulation, carrier, case_id
):
    """Resolve the authored AWGN, tapped-delay or clustered-delay channel configuration."""
    channel_type = str(channel_mapping["type"])
    common_channel = {
        "snr_db": float(channel_mapping["SNR"]),
        "gain": float(channel_mapping["gain"]),
        "input_antennas": _integer(carrier_mapping["Nant_UE"], "Nant_UE"),
        "output_antennas": _integer(carrier_mapping["Nant_gNB"], "Nant_gNB"),
        # GenTV resets payload/noise from each PUSCH PDU's seed.  A
        # performance manifest can pin the persistent performance stream
        # explicitly through rng.payload_seed.  The configuration stream
        # seed remains the independent channel-matrix seed.
        "rng_seed": _integer(
            rng.get("payload_seed", pusch.get("seed", rng["seed"])), "rng.payload_seed"
        ),
        "rx_power_scaling_db": float(simulation.get("UL_Rx_power_scaling_dB", 0.0)),
        "fp16_algorithm": _integer(simulation.get("fp16AlgoSel", 2), "fp16AlgoSel"),
    }
    if channel_type.upper() in {"AWGN", "P2P"}:
        channel: ChannelConfig = AwgnChannelConfig(
            **common_channel,
            channel_type="P2P" if channel_type.upper() == "P2P" else "AWGN",
            cfo_hz=float(channel_mapping.get("CFO", 0.0)),
            delay_seconds=float(channel_mapping.get("delay", 0.0)),
            # nrSimulator calls updateCarrier after case-specific grid and
            # numerology overrides.  Captured manifests can therefore
            # retain the pre-override T_samp value; the resolved carrier
            # is the authoritative runtime sample grid.
            sample_period_seconds=carrier.sample_period_seconds,
            matrix_rng_seed=_integer(
                rng.get("matrix_seed", rng["seed"]), "rng.matrix_seed"
            ),
            matrix_rng_offset=_integer(
                rng.get("matrix_offset", 69), "rng.matrix_offset"
            ),
            payload_rng_offset=_integer(
                rng.get("configuration_offset", 69), "rng.configuration_offset"
            )
            + (
                0
                if channel_type.upper() == "P2P"
                else 2
                * common_channel["input_antennas"]
                * common_channel["output_antennas"]
            ),
            frame_count=_integer(simulation["N_frame"], "N_frame"),
            time_domain_simulation=bool(
                _integer(simulation.get("timeDomainSim", 0), "timeDomainSim")
            ),
            # LLS initializes the flat matrix with NumPy's complex
            # exponential. UL receive ZF can amplify its last-bit libm
            # difference from CUDA enough to cross an FP16 boundary.
            legacy_numpy_phase_projection=bool(
                _integer(simulation.get("enableUlRxBf", 0), "enableUlRxBf")
            ),
        )
    elif channel_type in {"TDLA30-10-Low", "TDLB100-400-Low", "TDLC300-100-Low"}:
        profiles = {
            "TDLA30-10-Low": (
                10.0,
                (
                    0.0,
                    10.0,
                    15.0,
                    20.0,
                    25.0,
                    50.0,
                    65.0,
                    75.0,
                    105.0,
                    135.0,
                    150.0,
                    290.0,
                ),
                (
                    -15.5,
                    0.0,
                    -5.1,
                    -5.1,
                    -9.6,
                    -8.2,
                    -13.1,
                    -11.5,
                    -11.0,
                    -16.2,
                    -16.6,
                    -26.2,
                ),
            ),
            "TDLB100-400-Low": (
                400.0,
                (
                    0.0,
                    10.0,
                    20.0,
                    30.0,
                    35.0,
                    45.0,
                    55.0,
                    120.0,
                    170.0,
                    245.0,
                    330.0,
                    480.0,
                ),
                (0.0, -2.2, -0.6, -0.6, -0.3, -1.2, -5.9, -2.2, -0.8, -6.3, -7.5, -7.1),
            ),
            "TDLC300-100-Low": (
                100.0,
                (
                    0.0,
                    65.0,
                    70.0,
                    190.0,
                    195.0,
                    200.0,
                    240.0,
                    325.0,
                    520.0,
                    1045.0,
                    1510.0,
                    2595.0,
                ),
                (
                    -6.9,
                    0.0,
                    -7.7,
                    -2.5,
                    -2.4,
                    -9.9,
                    -8.0,
                    -6.6,
                    -7.1,
                    -13.0,
                    -14.2,
                    -16.0,
                ),
            ),
        }
        (doppler, path_delays, path_powers) = profiles[channel_type]
        phase_uniform_count = (
            common_channel["input_antennas"]
            * common_channel["output_antennas"]
            * len(path_delays)
            * 48
            * 2
        )
        channel = TdlChannelConfig(
            **common_channel,
            profile=channel_type,
            phase_rng_seed=_integer(
                rng.get("matrix_seed", rng["seed"]), "rng.matrix_seed"
            ),
            cfo_hz=float(channel_mapping["CFO"]),
            delay_seconds=float(channel_mapping["delay"]),
            ul_phase_rng_offset=_integer(
                rng.get("ul_phase_offset", 69), "rng.ul_phase_offset"
            ),
            dl_phase_rng_offset=_integer(
                rng.get("dl_phase_offset", 69 + phase_uniform_count),
                "rng.dl_phase_offset",
            ),
            payload_rng_offset=_integer(
                rng.get("first_payload_offset", 69 + 2 * phase_uniform_count),
                "rng.first_payload_offset",
            ),
            doppler_hz=doppler,
            sample_rate_hz=carrier.sample_rate_hz,
            sample_period_seconds=carrier.sample_period_seconds,
            frame_count=_integer(simulation["N_frame"], "N_frame"),
            paths_per_tap=48,
            batch_rate_hz=15000.0,
            path_delays_ns=path_delays,
            path_powers_db=path_powers,
        )
    elif channel_type == "CDL" and (7701 <= case_id <= 7748 or 7801 <= case_id <= 7808):
        mmimo = 7701 <= case_id <= 7748
        one_ue_antenna = case_id <= 7804 if not mmimo else False
        isotropic_gnb = case_id in {7801, 7802, 7805, 7806} if not mmimo else False
        delay_profile = str(channel_mapping.get("DelayProfile", "CDL-A-customized"))
        profile = {
            "CDL-A": "CDL-A-customized",
            "CDL_customized": "CDL-A-customized",
            "CDL-A-customized": "CDL-A-customized",
            "CDL-B": "CDL-B",
            "CDL-C": "CDL-C",
        }.get(delay_profile, delay_profile)
        profile_suffix = {"CDL-A-customized": "A", "CDL-B": "B", "CDL-C": "C"}.get(
            profile
        )
        if profile_suffix is None:
            raise NotImplementedError(
                f"PUSCH case {case_id} CDL profile {profile!r} is not migrated"
            )
        ue_array = tuple(
            (
                int(value)
                for value in channel_mapping.get(
                    "UE_AntArraySize", [1, 1, 1] if one_ue_antenna else [1, 2, 1]
                )
            )
        )
        gnb_array = tuple(
            (
                int(value)
                for value in channel_mapping.get(
                    "gNB_AntArraySize", [1, 4, 1] if isotropic_gnb else [1, 2, 2]
                )
            )
        )
        channel = CdlChannelConfig(
            **common_channel,
            profile=profile,
            fixture_seed=7701 if mmimo else case_id if case_id % 2 else case_id - 1,
            # Mode-7 creates the custom CDL realization from the live
            # initSysPar Threefry cursor. The explicitly frozen
            # TC7801..7808 fixtures instead restart at offset zero.
            fixture_rng_offset=_integer(
                rng.get("configuration_offset", 69), "rng.configuration_offset"
            )
            if mmimo
            else 0,
            payload_rng_offset=_integer(
                rng.get("configuration_offset", 69), "rng.configuration_offset"
            ),
            cfo_hz=float(channel_mapping["CFO"]),
            delay_seconds=float(channel_mapping["delay"]),
            sample_rate_hz=carrier.sample_rate_hz,
            sample_period_seconds=carrier.sample_period_seconds,
            frame_count=_integer(simulation["N_frame"], "N_frame"),
            numerology=carrier.numerology,
            update_rate_type=str(
                channel_mapping.get("CDL_updateRateType", "perSample")
            ),
            delay_spread_seconds=float(channel_mapping.get("DelaySpread", 3e-08)),
            doppler_hz=float(channel_mapping.get("MaximumDopplerShift", 10.0)),
            ue_array_size=ue_array,
            ue_array_spacing=(0.5, 0.5),
            ue_polarization_angles=tuple(
                (
                    float(value)
                    for value in channel_mapping.get(
                        "UE_AntPolarizationAngles", [0, 90]
                    )
                )
            ),
            ue_antenna_pattern=str(channel_mapping.get("UE_AntPattern", "isotropic")),
            gnb_array_size=gnb_array,
            gnb_array_spacing=(0.5, 0.5),
            gnb_polarization_angles=tuple(
                (
                    float(value)
                    for value in channel_mapping.get(
                        "gNB_AntPolarizationAngles",
                        [0, 90] if isotropic_gnb else [45, -45],
                    )
                )
            ),
            gnb_antenna_pattern=str(
                channel_mapping.get(
                    "gNB_AntPattern", "isotropic" if isotropic_gnb else "38.901"
                )
            ),
            xpr_db=float(CDL_PARAM[f"PCP_{profile_suffix}"][4]),
        )
    else:
        raise NotImplementedError(
            f"PUSCH case {case_id} channel {channel_type!r} is not migrated"
        )
    return channel


def _resolve_pusch_interference_configuration(
    configuration, case_id, channel, simulation, carrier_mapping, rng
):
    """Resolve the existing optional interference mapping and typed channel configuration."""
    interference_mapping = configuration.get("interference")
    if interference_mapping is None:
        interference_all = configuration.get("interference_all")
        if interference_all is not None:
            if not isinstance(interference_all, list):
                raise TypeError("interference_all must be a list")
            if interference_all:
                interference_mapping = interference_all[0]
    interference = None
    if interference_mapping is not None:
        if not isinstance(interference_mapping, Mapping):
            raise TypeError("interference must be a mapping")
        interference_type = str(interference_mapping.get("type", "AWGN"))
        if interference_type.upper() != "AWGN":
            raise NotImplementedError(
                f"PUSCH case {case_id} interference {interference_type!r} is not migrated"
            )
        count = _integer(interference_mapping.get("count", 1), "interference.count")
        if count < 1:
            raise ValueError("interference.count must be positive")
        if isinstance(channel, TdlChannelConfig):
            # initSysPar initializes both UL and DL realizations for every
            # desired UE before initializing Interf_Chan.  A custom TDL
            # realization consumes one phase_uniform_count per direction.
            desired_ues = _integer(simulation.get("N_UE", 1), "N_UE")
            matrix_offset = (
                channel.ul_phase_rng_offset
                + desired_ues * 2 * channel.phase_uniform_count
            )
        else:
            matrix_offset = channel.matrix_rng_offset + (
                0
                if isinstance(channel, AwgnChannelConfig)
                and channel.channel_type == "P2P"
                else channel.input_antennas * channel.output_antennas
            )
        interference = AwgnInterferenceConfig(
            count=count,
            sir_db=float(interference_mapping["SIR"]),
            input_antennas=_integer(
                interference_mapping.get("input_antennas", carrier_mapping["Nant_UE"]),
                "interference.input_antennas",
            ),
            output_antennas=_integer(
                interference_mapping.get(
                    "output_antennas", carrier_mapping["Nant_gNB"]
                ),
                "interference.output_antennas",
            ),
            matrix_rng_seed=_integer(
                interference_mapping.get("matrix_seed", rng["seed"]),
                "interference.matrix_seed",
            ),
            matrix_rng_offset=_integer(
                interference_mapping.get("matrix_offset", matrix_offset),
                "interference.matrix_offset",
            ),
            gain=float(interference_mapping.get("gain", 1.0)),
        )
    return interference


def _resolve_pusch_receiver_configuration(case_id, simulation, algorithms, pusch):
    """Resolve receiver algorithms, subslot covariance rules and the supported pipeline boundary."""
    covariance_subslot_family = 7433 <= case_id <= 7443
    receiver_pipeline = str(simulation.get("receiver_pipeline", "general"))
    if receiver_pipeline != "general":
        raise ValueError(f"unsupported PUSCH receiver pipeline {receiver_pipeline!r}")
    receiver = PuschReceiverConfig(
        pipeline=cast(PuschReceiverPipeline, receiver_pipeline),
        channel_estimator=_integer(
            algorithms["ChEst_alg_selector"], "ChEst_alg_selector"
        ),
        mmse_delay_spread_option=_integer(
            algorithms["ChEst_MMSE_w_delay_and_spread_est_opt"],
            "ChEst_MMSE_w_delay_and_spread_est_opt",
        ),
        delay_spread_seconds=float(simulation.get("delaySpread", 1e-06)),
        irc_enabled=bool(_integer(algorithms["enableIrc"], "enableIrc")),
        tdi_mode=_integer(algorithms["TdiMode"], "TdiMode"),
        cfo_estimation_enabled=bool(
            _integer(algorithms["enableCfoEstimation"], "enableCfoEstimation")
        ),
        cfo_correction_enabled=bool(
            _integer(algorithms["enableCfoCorrection"], "enableCfoCorrection")
        ),
        weighted_average_cfo_enabled=bool(
            _integer(
                algorithms.get("enableWeightedAverageCfo", 0),
                "enableWeightedAverageCfo",
            )
        ),
        timing_estimation_enabled=bool(
            _integer(algorithms["enableToEstimation"], "enableToEstimation")
        ),
        timing_correction_enabled=bool(
            _integer(algorithms["enableToCorrection"], "enableToCorrection")
        ),
        ldpc_max_iterations=_integer(algorithms["LDPC_maxItr"], "LDPC_maxItr"),
        ldpc_dmi_method=_ldpc_dmi_method(algorithms.get("LDPC_DMI_method", "LUT_spef")),
        ldpc_max_iterations_per_ue=_integer(
            pusch.get("ldpcMaxNumItrPerUe", 10), "ldpcMaxNumItrPerUe"
        ),
        ldpc_early_termination_enabled=bool(
            _integer(algorithms["LDPC_enableEarlyTerm"], "LDPC_enableEarlyTerm")
        ),
        ldpc_early_termination_per_ue_enabled=bool(
            _integer(
                pusch.get("ldpcEarlyTerminationPerUe", 0), "ldpcEarlyTerminationPerUe"
            )
        ),
        ldpc_early_termination_algorithm=str(
            algorithms.get("LDPC_earlyTermAlg", "SAFEET")
        ),
        ldpc_early_termination_consecutive_iterations=_integer(
            algorithms.get("LDPC_earlyTerm_NBF_num_consecutive_itr", 2),
            "LDPC_earlyTerm_NBF_num_consecutive_itr",
        ),
        ldpc_early_termination_bad_iteration_threshold=_integer(
            algorithms.get("LDPC_earlyTerm_SAFEET_badItrThres", 2),
            "LDPC_earlyTerm_SAFEET_badItrThres",
        ),
        ldpc_flags=_integer(algorithms["LDPC_flags"], "LDPC_flags"),
        uci_list_length=1
        if case_id == 7532
        else _integer(algorithms.get("listLength", 8), "listLength"),
        uci_dtx_enabled=bool(
            _integer(algorithms.get("dtxModeUciOnPusch", 1), "dtxModeUciOnPusch")
        ),
        uci_dtx_threshold=float(pusch.get("DTXthreshold", 1.0)),
        rssi_measurement_enabled=bool(
            _integer(algorithms["enableRssiMeas"], "enableRssiMeas")
        ),
        sinr_measurement_enabled=bool(
            _integer(algorithms["enableSinrMeas"], "enableSinrMeas")
        ),
        pusch_sinr_selector=_integer(
            algorithms.get("pusch_sinr_selector", 1), "pusch_sinr_selector"
        ),
        genie_measurements_enabled=bool(
            _integer(
                algorithms.get("enable_get_genie_meas", 0), "enable_get_genie_meas"
            )
        ),
        genie_channel_enabled=bool(
            _integer(
                simulation.get("enable_get_genie_channel_matrix", 0),
                "enable_get_genie_channel_matrix",
            )
        ),
        genie_equalizer_enabled=bool(
            _integer(
                algorithms.get("enable_use_genie_channel_for_equalizer", 0),
                "enable_use_genie_channel_for_equalizer",
            )
        ),
        covariance_regularizer=float(algorithms.get("Rww_regularizer_val", 1e-08)),
        covariance_shrinkage_enabled=bool(
            _integer(
                algorithms.get("enable_nCov_shrinkage", 1), "enable_nCov_shrinkage"
            )
        ),
        covariance_shrinkage_method=1
        if covariance_subslot_family or 7497 <= case_id <= 7500
        else _integer(
            algorithms.get("nCov_shrinkage_method", 0), "nCov_shrinkage_method"
        ),
        covariance_frequency_average_enabled=covariance_subslot_family
        or bool(
            _integer(
                algorithms.get("enable_avg_nCov_prbs_fd", 0), "enable_avg_nCov_prbs_fd"
            )
        ),
        covariance_frequency_window=3
        if covariance_subslot_family
        else _integer(
            algorithms.get("win_size_avg_nCov_prbs_fd", 3), "win_size_avg_nCov_prbs_fd"
        ),
        covariance_frequency_threshold_db=float({7437: 1, 7438: 2}.get(case_id, 3))
        if covariance_subslot_family
        else float(algorithms.get("threshold_avg_nCov_prbs_fd_dB", 3)),
        subslot_processing_option=2
        if covariance_subslot_family
        else _integer(simulation.get("subslot_proc_option", 0), "subslot_proc_option"),
        instant_equalizer_cfo_correction_enabled=covariance_subslot_family
        or bool(
            _integer(
                algorithms.get("enable_instant_equ_coef_cfo_corr", 1),
                "enable_instant_equ_coef_cfo_corr",
            )
        ),
    )
    return receiver


def _resolve_pusch_harq_configuration(simulation):
    """Resolve HARQ controls and validate transmission counts and redundancy versions."""
    harq_mapping = simulation.get("puschHARQ", {})
    if not isinstance(harq_mapping, Mapping):
        raise TypeError("simulation.puschHARQ must be a mapping")
    harq = PuschHarqConfig(
        enabled=bool(_integer(harq_mapping.get("EnableAutoHARQ", 0), "EnableAutoHARQ")),
        minimum_transmissions=_integer(
            harq_mapping.get("MinTransmissions", 1), "MinTransmissions"
        ),
        maximum_transmissions=_integer(
            harq_mapping.get("MaxTransmissions", 1), "MaxTransmissions"
        ),
        redundancy_versions=tuple(
            (
                _integer(value, "rvTable")
                for value in harq_mapping.get("rvTable", (0, 2, 3, 1))
            )
        ),
    )
    if harq.minimum_transmissions < 1:
        raise ValueError("HARQ minimum transmissions must be positive")
    if harq.maximum_transmissions < harq.minimum_transmissions:
        raise ValueError("HARQ maximum transmissions precede its minimum")
    if not harq.redundancy_versions:
        raise ValueError("HARQ redundancy-version table must not be empty")
    return harq


def _resolve_pusch_csi_part2_report_fields(case_id, simulation, pusch):
    """Resolve frozen or live CSI-Part2 report fields with the original per-report source stride."""
    dynamic_csi2_overrides = {
        # LLS's FAPI-v3 CSI-Part-2 setup is applied after the base PDU
        # is copied, so the original semantic catalog did not retain it.
        # Freeze the complete family directly from testCompGenTV_pusch.
        7599: ((0,), (1,), (0,), (2,), (0,)),
        7600: ((0, 0, 0, 0), (1, 1, 1, 1), (0, 2, 4, 6), (2, 2, 2, 2), (0, 2, 1, 3)),
        7623: ((1,), (2,), (3, 7), (1, 2), (1, 2)),
        7624: ((0, 2), (1, 1), (0, 6), (2, 2), (0, 3)),
    }
    dynamic_csi2 = dynamic_csi2_overrides.get(case_id)
    # Mixed-slot authoring carries the FAPI-v3 CSI-Part-2 maps directly
    # on each PUSCH PDU.  The original standalone catalog needed the
    # overrides above because those late MATLAB mutations were absent
    # from its frozen manifest; do not discard the live metadata when it
    # is available (notably PERF pattern 103 ULMIX).
    live_csi2_enabled = bool(
        _integer(
            simulation.get("enable_multi_csiP2_fapiv3", 0), "enable_multi_csiP2_fapiv3"
        )
    )
    if live_csi2_enabled:
        report_count = _integer(pusch.get("nCsi2Reports", 0), "nCsi2Reports")
        map_indices = tuple(
            (
                _integer(value, "calcCsi2Size_csi2MapIdx")
                for value in pusch.get("calcCsi2Size_csi2MapIdx", ())[:report_count]
            )
        )
        parameter_counts = tuple(
            (
                _integer(value, "calcCsi2Size_nPart1Prms")
                for value in pusch.get("calcCsi2Size_nPart1Prms", ())[:report_count]
            )
        )
        # The FAPI-v3 fields reserve four parameter entries per report.
        # Compact only the authored entries, but preserve that fixed
        # source stride while reading them.  A contiguous slice works for
        # one report and silently corrupts every later report (for
        # example standalone TC7600 and TC7624).
        raw_offsets = tuple(pusch.get("calcCsi2Size_prmOffsets", ()))
        raw_sizes = tuple(pusch.get("calcCsi2Size_prmSizes", ()))
        raw_values = tuple(pusch.get("calcCsi2Size_prmValues", ()))
        parameter_offsets: list[int] = []
        parameter_sizes: list[int] = []
        parameter_values: list[int] = []
        for report, parameter_count in enumerate(parameter_counts):
            if parameter_count < 0 or parameter_count > 4:
                raise ValueError(
                    "FAPI-v3 CSI-Part-2 supports at most four Part-1 parameters per report"
                )
            for parameter in range(parameter_count):
                source_index = report * 4 + parameter
                if source_index >= min(
                    len(raw_offsets), len(raw_sizes), len(raw_values)
                ):
                    raise ValueError(
                        "FAPI-v3 CSI-Part-2 parameter arrays are shorter than the declared report layout"
                    )
                parameter_offsets.append(
                    _integer(raw_offsets[source_index], "calcCsi2Size_prmOffsets")
                )
                parameter_sizes.append(
                    _integer(raw_sizes[source_index], "calcCsi2Size_prmSizes")
                )
                parameter_values.append(
                    _integer(raw_values[source_index], "calcCsi2Size_prmValues")
                )
        dynamic_csi2 = (
            map_indices,
            parameter_counts,
            tuple(parameter_offsets),
            tuple(parameter_sizes),
            tuple(parameter_values),
        )
    return (dynamic_csi2, live_csi2_enabled)


def _resolve_pusch_dmrs_ports(pusch, layers):
    """Resolve authored DMRS ports or expand the existing scalar port fallback for the layer count."""
    authored_ports = pusch.get("_yaml_portIdx")
    if not isinstance(authored_ports, (list, tuple)):
        port_start = _integer(pusch["portIdx"], "portIdx")
        port_indices = tuple(range(port_start + 1, port_start + layers + 1))
    else:
        port_indices = tuple(
            (_integer(value, "_yaml_portIdx") + 1 for value in authored_ports)
        )
        if len(port_indices) != layers:
            raise ValueError("_yaml_portIdx must provide one DMRS port per layer")
    return port_indices


def _pusch_fapi_v3_csi_part2_length(
    csi_part2_flag,
    csi2_part1_parameter_counts,
    csi2_parameter_sizes,
    csi2_parameter_values,
    csi2_map_indices,
):
    """Derive CSI-Part2 payload length from enabled report maps with existing parameter bounds checks."""
    csi_part2_length = 0
    if csi_part2_flag:
        parameter_index = 0
        for report, parameter_count in enumerate(csi2_part1_parameter_counts):
            map_lookup_index = 0
            for _ in range(parameter_count):
                size = csi2_parameter_sizes[parameter_index]
                value = csi2_parameter_values[parameter_index]
                if value < 0 or value >= 1 << size:
                    raise ValueError("CSI-Part-2 parameter value exceeds its size")
                map_lookup_index = map_lookup_index << size | value
                parameter_index += 1
            map_index = csi2_map_indices[report]
            csi_part2_length += _CSI2_MAP_BUFFER[
                _CSI2_MAP_STARTS[map_index] + map_lookup_index
            ]
    return csi_part2_length


def _pusch_csi_part2_presence_flag(
    pusch, live_csi2_enabled, legacy_csi2_metadata_conversion, pdu_bitmap, dynamic_csi2
) -> int:
    """Resolve the original live, legacy-bitmap or dynamic-report CSI-Part2 presence flag."""
    return (
        _integer(pusch.get("flagCsiPart2", 0), "flagCsiPart2")
        if live_csi2_enabled
        else 65535
        if legacy_csi2_metadata_conversion
        and (pdu_bitmap & 1 << 5 or dynamic_csi2 is not None)
        else 0
    )


def _derive_coding(
    pusch: Mapping[str, Any], allocation: ResourceAllocation
) -> CodingConfig:
    mcs_table = _integer(pusch["mcsTable"], "mcsTable")
    mcs_index = _integer(pusch["mcsIndex"], "mcsIndex")
    tables = {
        0: _MCS_TABLE_1,
        1: _MCS_TABLE_2,
        2: _MCS_TABLE_3,
        3: _MCS_TABLE_4,
        4: _MCS_TABLE_5,
        5: _MCS_TABLE_6,
    }
    explicit_coding = (
        float(pusch.get("targetCodeRate", 0)) > 0
        and _integer(pusch.get("qamModOrder", 0), "qamModOrder") > 0
        and _integer(pusch.get("TBSize", 0), "TBSize") > 0
    )
    modulation_order, target_code_rate = _resolve_pusch_modulation_and_rate(
        pusch=pusch,
        mcs_table=mcs_table,
        mcs_index=mcs_index,
        explicit_coding=explicit_coding,
    )
    transport_block_size = _derive_pusch_transport_block_size(
        pusch=pusch,
        allocation=allocation,
        explicit_coding=explicit_coding,
        mcs_index=mcs_index,
        tables=tables,
        mcs_table=mcs_table,
        target_code_rate=target_code_rate,
        modulation_order=modulation_order,
    )

    base_graph = (
        2
        if transport_block_size <= 292
        or (transport_block_size <= 3824 and target_code_rate / 1024 <= 0.67)
        or target_code_rate / 1024 <= 0.25
        else 1
    )
    transport_crc = "24A" if transport_block_size > 3824 else "16"
    transport_with_crc = transport_block_size + (24 if transport_crc == "24A" else 16)
    maximum_block = 8448 if base_graph == 1 else 3840
    if transport_with_crc <= maximum_block:
        code_blocks = 1
        total_segmented = transport_with_crc
    else:
        code_blocks = math.ceil(transport_with_crc / (maximum_block - 24))
        total_segmented = transport_with_crc + code_blocks * 24
    code_block_payload = total_segmented // code_blocks
    lifting_size, lifting_set_index, code_block_size = _derive_pusch_lifting_parameters(
        base_graph, transport_with_crc, code_block_payload
    )
    lbrm_enabled, nref = _derive_pusch_lbrm_reference_size(
        pusch, mcs_table, code_blocks
    )
    return CodingConfig(
        mcs_table=mcs_table,
        mcs_index=mcs_index,
        modulation_order=modulation_order,
        modulation={
            1: "pi/2-BPSK",
            2: "QPSK",
            4: "16QAM",
            6: "64QAM",
            8: "256QAM",
            10: "1024QAM",
        }[modulation_order],
        target_code_rate=float(target_code_rate),
        transport_block_size=transport_block_size,
        transport_crc=transport_crc,
        base_graph=base_graph,
        code_blocks=code_blocks,
        lifting_size=lifting_size,
        lifting_set_index=lifting_set_index,
        code_block_size=code_block_size,
        code_block_payload_size=code_block_payload,
        filler_bits=code_block_size - code_block_payload,
        redundancy_version=_integer(pusch["rvIndex"], "rvIndex"),
        rate_matched_bits=(
            allocation.data_resource_elements * allocation.layers * modulation_order
        ),
        lbrm_enabled=lbrm_enabled,
        nref=nref,
    )
