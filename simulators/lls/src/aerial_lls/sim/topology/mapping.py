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

"""Map author-facing objects to behavior-validated aerial_lls configurations."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from typing import Any as _Any

from aerial_lls.prach import PrachCaseConfig
from aerial_lls.pucch import PucchCaseConfig
from aerial_lls.pusch import (
    PuschCaseConfig,
    PuschConfigOverride,
    dmrs_symbol_positions,
    with_pusch_runtime_overrides,
)
from aerial_lls.pusch.config import (
    AwgnChannelConfig,
    CdlChannelConfig,
    TdlChannelConfig,
)
from aerial_lls.pusch.gentv_catalog import build_gentv_manifest, gentv_cfg_row
from aerial_lls.sim.topology.entities import (
    AwgnRadioLink,
    CdlRadioLink,
    Cell,
    Du,
    Gnb,
    RadioLink,
    RadioUnit,
    TdlRadioLink,
    Ue,
)
from aerial_lls.srs import SrsCaseConfig

from ..errors import UnsupportedConfigurationError
from .channels import Prach, Pucch, Pusch, Srs, UlAllocation
from .config import Carrier, Grid

if TYPE_CHECKING:
    from ..scenario import Scenario


def _validate_pusch_authoring_layout(
    pusch: Pusch, carrier: Carrier, grid: Grid
) -> None:
    """Validate authored grid geometry, carrier timing and PUSCH allocation bounds."""
    if grid.n_re % 12:
        raise UnsupportedConfigurationError("PUSCH grid.n_re must contain whole PRBs")
    expected_fft = 1 << (grid.n_re - 1).bit_length()
    if grid.fft_size != expected_fft:
        raise UnsupportedConfigurationError(
            f"PUSCH fft_size must be {expected_fft} for {grid.n_re} subcarriers"
        )
    if grid.n_sym != 14 or grid.cyclic_prefix != "normal":
        raise UnsupportedConfigurationError(
            "the accepted PUSCH authoring surface requires a normal 14-symbol slot"
        )
    if carrier.n_slot_frame != 10 * 2**carrier.mu or carrier.sfn != 0:
        raise UnsupportedConfigurationError(
            "PUSCH carrier timing must match its numerology and start at SFN 0"
        )
    if pusch.prb.stop > grid.n_re // 12:
        raise UnsupportedConfigurationError("PUSCH PRBs exceed the authored grid")
    if pusch.bwp_start + pusch.bwp_size > grid.n_re // 12:
        raise UnsupportedConfigurationError("PUSCH BWP exceeds the authored grid")


def resolve_pusch_config(
    pusch: Pusch,
    carrier: Carrier,
    grid: Grid,
    *,
    radio_link: RadioLink | None = None,
    gnb_antennas: int | None = None,
) -> PuschCaseConfig:
    """Resolve typed authored PUSCH fields through the common real-time builder."""

    _validate_pusch_authoring_layout(pusch, carrier, grid)
    output_antennas = 4 if gnb_antennas is None else int(gnb_antennas)
    if output_antennas < 1:
        raise ValueError("gNB antenna count must be positive")

    try:
        donor_row = gentv_cfg_row(pusch.case_id or 7201)
    except (KeyError, ValueError):
        # Mixed/system case IDs are useful provenance but are not standalone
        # PUSCH catalog rows. The complete authored patch below still resolves
        # them deterministically from the accepted base row.
        donor_row = gentv_cfg_row(7201)
    row = replace(
        donor_row,
        mcsTable=pusch.mcs_table,
        mcs=pusch.mcs,
        nl=pusch.layers,
        rb0=pusch.prb.start,
        Nrb=len(pusch.prb),
        sym0=pusch.start_symbol_index,
        Nsym=pusch.n_symbols,
        SCID=pusch.scid,
        BWP0=pusch.bwp_start,
        nBWP=pusch.bwp_size,
        RNTI=pusch.rnti,
        rvIdx=pusch.redundancy_version,
        dataScId=pusch.data_scrambling_id,
        dmrs0=pusch.dmrs_type_a_position,
        maxLen=pusch.dmrs_max_length,
        addPos=pusch.dmrs_additional_position,
        dmrsScId=pusch.dmrs_scrambling_id,
        nCdm=pusch.dmrs_cdm_groups_without_data,
        port0=pusch.dmrs_port,
        nAnt=output_antennas,
    )
    resolved_dmrs_symbols = (
        list(dmrs_symbol_positions(row, mapping_type=pusch.dmrs_mapping_type))
        if pusch.dmrs_symbol_indices is None
        else [
            1 if index in set(pusch.dmrs_symbol_indices) else 0 for index in range(14)
        ]
    )
    pusch_patch = {
        # LLS stores this authored Boolean with inverted MATLAB semantics:
        # zero enables transform precoding and one disables it.
        "TransformPrecoding": 0 if pusch.transform_precoding else 1,
        "DmrsMappingType": 0 if pusch.dmrs_mapping_type == "typeA" else 1,
        "DmrsSymbPos": resolved_dmrs_symbols,
        "dmrsConfigType": pusch.dmrs_configuration_type,
        "harqProcessID": pusch.harq_process_id,
        "newDataIndicator": pusch.new_data_indicator,
        "pduBitmap": pusch.pdu_bitmap,
        "harqAckBitLength": pusch.harq_ack_bits,
        "csiPart1BitLength": pusch.csi_part1_bits,
        "csiPart2BitLength": pusch.csi_part2_bits,
        "puschIdentity": pusch.pusch_identity,
        "pi2BPSK": int(pusch.pi2_bpsk),
    }
    if pusch.dmrs_port_indices is not None:
        pusch_patch["_yaml_portIdx"] = list(pusch.dmrs_port_indices)
    if pusch.modulation_order is not None:
        pusch_patch.update(
            {
                "qamModOrder": pusch.modulation_order,
                # The donor's explicit out-of-table representation stores the
                # resolved rate in tenths and the TB size in bytes.
                "targetCodeRate": float(pusch.target_code_rate) * 10,
                "TBSize": int(pusch.transport_block_size) // 8,
            }
        )
    carrier_patch = {
        "mu": carrier.mu,
        "N_ID_CELL": carrier.n_id_cell,
        "N_grid_size_mu": grid.n_re // 12,
        "Nant_UE": grid.n_ant,
        "Nant_gNB": output_antennas,
        "Nant_gNB_srs": output_antennas,
        "N_FhPort_UL": output_antennas,
    }
    manifest = build_gentv_manifest(
        row,
        overrides=(
            PuschConfigOverride.from_mapping(
                "public-authoring",
                {
                    "configuration": {
                        "carrier": carrier_patch,
                        "pusch": pusch_patch,
                        "simulation": {
                            "forceCsiPart2Length": (
                                pusch.csi_part2_bits
                                if pusch.pdu_bitmap & (1 << 1)
                                and pusch.csi_part2_bits != 255
                                else 0
                            )
                        },
                    }
                },
            ),
        ),
    )
    resolved = PuschCaseConfig.from_semantic_manifest(manifest)
    if radio_link is None:
        return resolved
    if not isinstance(radio_link, AwgnRadioLink):
        raise UnsupportedConfigurationError(
            "direct authored PUSCH currently accepts an AWGN radio link; "
            "TDL/CDL execution uses a resolved testcase or ScenarioSpec"
        )
    if (
        radio_link.ue_id != pusch.ue_id
        or radio_link.cell_id != pusch.cell_id
        or (
            pusch.radio_unit_id is not None
            and radio_link.radio_unit_id != pusch.radio_unit_id
        )
    ):
        raise ValueError("PUSCH allocation and radio-link endpoints do not match")
    runtime = with_pusch_runtime_overrides(
        resolved, snr_db=radio_link.snr_db, seed=radio_link.seed
    )
    return replace(
        runtime,
        channel=replace(
            runtime.channel,
            gain=float(radio_link.gain),
            cfo_hz=float(radio_link.cfo_hz),
            delay_seconds=float(radio_link.delay_seconds),
        ),
    )


def scenario_from_pusch_configs(
    configs: tuple[PuschCaseConfig, ...],
) -> Scenario:
    """Project resolved PUSCH configurations onto public simulation objects."""

    if not configs:
        raise ValueError("a PUSCH scenario requires at least one configuration")
    from ..scenario import Scenario

    first = configs[0]
    cell = Cell(
        id="cell-0",
        numerology=first.carrier.numerology,
        physical_cell_id=first.carrier.cell_identity,
        grid_size_rb=first.carrier.grid_resource_blocks,
    )
    gnb = Gnb(
        id="gnb-0",
        antennas=first.channel.output_antennas,
        cells=(cell,),
    )
    ue_by_index = {
        config.ue_index: Ue(
            id=f"ue-{config.ue_index}", antennas=config.channel.input_antennas
        )
        for config in configs
    }
    links: dict[tuple[str, str, str], RadioLink] = {}
    allocations = []
    for config in configs:
        ue_id = ue_by_index[config.ue_index].id
        channel = config.channel
        common = {
            "ue_id": ue_id,
            "cell_id": cell.id,
            "snr_db": channel.snr_db,
            "seed": channel.rng_seed,
            "gain": channel.gain,
            "cfo_hz": channel.cfo_hz,
            "delay_seconds": channel.delay_seconds,
        }
        if isinstance(channel, AwgnChannelConfig):
            link = AwgnRadioLink(**common)
        elif isinstance(channel, TdlChannelConfig):
            link = TdlRadioLink(
                **common, profile=channel.profile, doppler_hz=channel.doppler_hz
            )
        elif isinstance(channel, CdlChannelConfig):
            link = CdlRadioLink(
                **common,
                profile=channel.profile,
                doppler_hz=channel.doppler_hz,
                delay_spread_seconds=channel.delay_spread_seconds,
            )
        else:
            raise TypeError(f"unsupported PUSCH radio link {type(channel).__name__}")
        endpoint = (link.ue_id, link.cell_id, link.radio_unit_id)
        previous = links.get(endpoint)
        if previous is not None and previous != link:
            raise ValueError(
                "PUSCH allocations for one UE-cell relationship disagree on "
                "wireless-link configuration"
            )
        links[endpoint] = link
        allocations.append(
            Pusch(
                case_id=config.case_id,
                rnti=config.rnti,
                mcs=config.coding.mcs_index,
                prb=range(
                    config.allocation.rb_start,
                    config.allocation.rb_start + config.allocation.rb_size,
                ),
                layers=config.allocation.layers,
                mcs_table=config.coding.mcs_table,
                transform_precoding=int(config.transform_precoding),
                start_symbol_index=config.allocation.start_symbol_one_based - 1,
                n_symbols=config.allocation.symbol_count,
                bwp_start=config.allocation.bwp_start,
                bwp_size=config.allocation.bwp_size,
                redundancy_version=config.coding.redundancy_version,
                scid=config.dmrs.scid,
                data_scrambling_id=config.data_scrambling_identity,
                dmrs_type_a_position=config.carrier.dmrs_type_a_position,
                dmrs_max_length=config.dmrs.max_length,
                dmrs_additional_position=config.dmrs.reported_additional_position,
                dmrs_scrambling_id=config.dmrs.scrambling_identity,
                dmrs_configuration_type=config.dmrs.configuration_type,
                dmrs_cdm_groups_without_data=config.dmrs.cdm_groups_without_data,
                dmrs_port=config.dmrs.port_indices[0] - 1,
                dmrs_port_indices=tuple(port - 1 for port in config.dmrs.port_indices),
                dmrs_mapping_type=(
                    "typeA" if config.dmrs.mapping_type == 0 else "typeB"
                ),
                dmrs_symbol_indices=tuple(value - 1 for value in config.dmrs.symbols),
                modulation_order=config.coding.modulation_order,
                target_code_rate=config.coding.target_code_rate,
                transport_block_size=config.coding.transport_block_size,
                pi2_bpsk=config.coding.modulation == "pi/2-BPSK",
                harq_process_id=config.harq_process_id,
                pdu_bitmap=config.pdu_bitmap,
                harq_ack_bits=config.harq_ack_bit_length,
                csi_part1_bits=config.csi_part1_bit_length,
                csi_part2_bits=config.csi_part2_bit_length,
                pusch_identity=config.pusch_identity,
                ue_id=ue_id,
                cell_id=cell.id,
                radio_unit_id="ru-0",
                allocation_id=f"pusch-{len(allocations)}",
            )
        )
    carrier = Carrier(
        mu=first.carrier.numerology,
        n_id_cell=first.carrier.cell_identity,
        n_slot_frame=10 * 2**first.carrier.numerology,
    )
    grid = Grid(
        n_re=first.carrier.subcarriers,
        n_sym=first.carrier.symbols_per_slot,
        n_ant=first.channel.input_antennas,
        fft_size=first.carrier.fft_size,
    )
    radio_unit = RadioUnit(id="ru-0", antennas=gnb.antennas, cell_ids=(cell.id,))
    return Scenario(
        carrier=carrier,
        grid=grid,
        channels=tuple(allocations),
        gnb=gnb,
        du=Du(
            id="du-0",
            gnb_id=gnb.id,
            cell_ids=(cell.id,),
            radio_unit_ids=(radio_unit.id,),
        ),
        ues=tuple(ue_by_index[index] for index in sorted(ue_by_index)),
        radio_units=(radio_unit,),
        radio_links=tuple(links.values()),
    )


def scenario_from_prach_config(config: PrachCaseConfig) -> Scenario:
    """Project one resolved PRACH configuration onto shared public entities."""

    from ..scenario import Scenario

    cell = Cell(
        id="cell-0",
        numerology=config.carrier.numerology,
        physical_cell_id=config.carrier.cell_identity,
        grid_size_rb=config.carrier.grid_resource_blocks,
    )
    gnb = Gnb(id="gnb-0", antennas=config.carrier.gnb_antennas, cells=(cell,))
    radio_unit = RadioUnit(id="ru-0", antennas=gnb.antennas, cell_ids=(cell.id,))
    ues = tuple(
        Ue(id=f"ue-{index}", antennas=channel.input_antennas)
        for index, channel in enumerate(config.channels)
    )
    links = tuple(
        AwgnRadioLink(
            ue_id=ues[index].id,
            cell_id=cell.id,
            radio_unit_id=radio_unit.id,
            snr_db=channel.snr_db,
            seed=channel.rng_seed,
            gain=channel.gain,
            cfo_hz=channel.cfo_hz,
            delay_seconds=channel.delay_seconds,
        )
        for index, channel in enumerate(config.channels)
    )
    allocations = []
    scheduled = config.scheduled_occasions
    for occasion_index, occasion in enumerate(scheduled):
        slot_offset = config.slot_indices[
            min(occasion_index, len(config.slot_indices) - 1)
        ]
        for ue_index in occasion.ue_indices:
            allocations.append(
                Prach(
                    case_id=config.case_id,
                    configuration_index=occasion.configuration_index,
                    restricted_set=occasion.restricted_set,
                    root_sequence_index=occasion.root_sequence_index,
                    zero_correlation_zone=occasion.zero_correlation_zone,
                    preamble_index=(occasion.preamble_index + ue_index * 3) % 64,
                    n_ra_start=occasion.n_ra_start,
                    msg1_fdm=occasion.msg1_fdm,
                    noncoherent_accumulations=occasion.noncoherent_accumulations,
                    ue_id=ues[ue_index].id,
                    cell_id=cell.id,
                    allocation_id=f"prach-{occasion_index}-ue-{ue_index}",
                    slot_offset=slot_offset,
                )
            )
    carrier = Carrier(
        mu=config.carrier.numerology,
        n_id_cell=config.carrier.cell_identity,
        n_slot_frame=10 * 2**config.carrier.numerology,
    )
    grid = Grid(
        n_re=config.carrier.subcarriers,
        n_sym=14,
        n_ant=config.carrier.ue_antennas,
        fft_size=config.carrier.fft_size,
    )
    return Scenario(
        carrier=carrier,
        grid=grid,
        channels=tuple(allocations),
        gnb=gnb,
        du=Du(
            id="du-0",
            gnb_id=gnb.id,
            cell_ids=(cell.id,),
            radio_unit_ids=(radio_unit.id,),
        ),
        ues=ues,
        radio_units=(radio_unit,),
        radio_links=links,
    )


def scenario_from_pucch_config(config: PucchCaseConfig) -> Scenario:
    """Project one resolved PUCCH case onto shared public entities."""

    from ..scenario import Scenario

    cell = Cell(
        id="cell-0",
        numerology=config.carrier.numerology,
        physical_cell_id=config.carrier.cell_identity,
        grid_size_rb=config.carrier.grid_resource_blocks,
    )
    gnb = Gnb(id="gnb-0", antennas=config.carrier.gnb_antennas, cells=(cell,))
    radio_unit = RadioUnit(id="ru-0", antennas=gnb.antennas, cell_ids=(cell.id,))
    ues = tuple(
        Ue(id=f"ue-{index}", antennas=channel.input_antennas)
        for index, channel in enumerate(config.channels)
    )
    links = tuple(
        AwgnRadioLink(
            ue_id=ues[index].id,
            cell_id=cell.id,
            radio_unit_id=radio_unit.id,
            snr_db=channel.snr_db,
            seed=channel.rng_seed,
            gain=channel.gain,
            cfo_hz=channel.cfo_hz,
            delay_seconds=channel.delay_seconds,
        )
        for index, channel in enumerate(config.channels)
    )
    allocations = tuple(
        Pucch(
            case_id=config.case_id,
            format_type=pdu.format_type,
            rnti=pdu.rnti,
            prb=range(
                pdu.bwp_start + pdu.prb_start,
                pdu.bwp_start + pdu.prb_start + pdu.prb_size,
            ),
            second_hop_prb=pdu.bwp_start + pdu.second_hop_prb,
            start_symbol_index=pdu.start_symbol,
            n_symbols=pdu.symbol_count,
            harq_bits=pdu.harq_bits,
            sr_bits=pdu.sr_bits,
            csi_part1_bits=pdu.csi_part1_bits,
            ue_id=ues[index].id,
            cell_id=cell.id,
            allocation_id=f"pucch-{index}",
            slot_offset=config.slot_index,
        )
        for index, pdu in enumerate(config.pdus)
    )
    return Scenario(
        carrier=Carrier(
            mu=config.carrier.numerology,
            n_id_cell=config.carrier.cell_identity,
            n_slot_frame=config.carrier.slots_per_frame,
        ),
        grid=Grid(
            n_re=config.carrier.subcarriers,
            n_sym=14,
            n_ant=config.carrier.ue_antennas,
            fft_size=config.carrier.fft_size,
        ),
        channels=allocations,
        gnb=gnb,
        du=Du(
            id="du-0",
            gnb_id=gnb.id,
            cell_ids=(cell.id,),
            radio_unit_ids=(radio_unit.id,),
        ),
        ues=ues,
        radio_units=(radio_unit,),
        radio_links=links,
    )


def scenario_from_srs_config(config: SrsCaseConfig) -> Scenario:
    """Project one resolved SRS case onto UE/DU/RU/channel entities."""
    from ..scenario import Scenario

    cell = Cell(
        id="cell-0",
        numerology=config.carrier.numerology,
        physical_cell_id=config.carrier.cell_identity,
        grid_size_rb=config.carrier.grid_resource_blocks,
    )
    gnb = Gnb(id="gnb-0", antennas=config.carrier.gnb_antennas, cells=(cell,))
    ru = RadioUnit(id="ru-0", antennas=gnb.antennas, cell_ids=(cell.id,))
    ues = tuple(
        Ue(id=f"ue-{i}", antennas=config.channels[i].input_antennas)
        for i in range(config.ue_count)
    )
    links = []
    for i, channel in enumerate(config.channels):
        common = dict(
            ue_id=ues[i].id,
            cell_id=cell.id,
            radio_unit_id=ru.id,
            snr_db=channel.snr_db,
            seed=channel.rng_seed,
            gain=channel.gain,
            cfo_hz=channel.cfo_hz,
            delay_seconds=channel.delay_seconds,
        )
        if channel.channel_type == "AWGN":
            links.append(AwgnRadioLink(**common))
        else:
            links.append(
                CdlRadioLink(
                    **common,
                    profile=channel.delay_profile or "CDL-B",
                    doppler_hz=0.0,
                    delay_spread_seconds=channel.delay_spread_seconds,
                )
            )
    allocations = tuple(
        Srs(
            case_id=config.case_id,
            rnti=p.rnti,
            antenna_ports=p.antenna_ports,
            n_symbols=p.symbols,
            repetitions=p.repetitions,
            start_symbol_index=p.start_symbol,
            configuration_index=p.configuration_index,
            bandwidth_index=p.bandwidth_index,
            comb_size=p.comb_size,
            comb_offset=p.comb_offset,
            cyclic_shift=p.cyclic_shift,
            sequence_id=p.sequence_id,
            frequency_position=p.frequency_position,
            frequency_shift=p.frequency_shift,
            frequency_hopping=p.frequency_hopping,
            group_or_sequence_hopping=p.group_or_sequence_hopping,
            usage=p.usage,
            prg_size=p.prg_size,
            estimate_buffer_index=p.estimate_buffer_index,
            ue_id=ues[i].id,
            cell_id=cell.id,
            allocation_id=f"srs-{i}",
            slot_offset=config.slot_index,
        )
        for i, p in enumerate(config.pdus[: config.ue_count])
    )
    return Scenario(
        carrier=Carrier(
            mu=config.carrier.numerology,
            n_id_cell=config.carrier.cell_identity,
            n_slot_frame=config.carrier.slots_per_frame,
        ),
        grid=Grid(
            n_re=config.carrier.subcarriers,
            n_sym=14,
            n_ant=config.carrier.ue_antennas,
            fft_size=config.carrier.fft_size,
        ),
        channels=allocations,
        gnb=gnb,
        du=Du(id="du-0", gnb_id=gnb.id, cell_ids=(cell.id,), radio_unit_ids=(ru.id,)),
        ues=ues,
        radio_units=(ru,),
        radio_links=tuple(links),
    )


def _resolve_ulmix_public_allocations(
    ulmix_config: _Any, channel_scenarios: list[_Any]
) -> list[UlAllocation]:
    """Bind ULMIX allocation IDs and UE endpoints to the authored channel projections."""
    allocations_by_id: dict[str, UlAllocation] = {}
    for channel_scenario in channel_scenarios:
        for allocation in channel_scenario.channels:
            if not allocation.allocation_id:
                continue
            allocations_by_id[allocation.allocation_id] = allocation
            if isinstance(allocation, Prach):
                allocations_by_id[allocation.allocation_id.replace("-ue-", "-")] = (
                    allocation
                )
    projected_allocations = []
    for allocation_id, channel, ue_index in ulmix_config.allocation_bindings:
        try:
            allocation = allocations_by_id[allocation_id]
        except KeyError as error:
            raise ValueError(
                f"ULMIX allocation {allocation_id!r} has no public projection"
            ) from error
        if allocation.channel != channel:
            raise ValueError("ULMIX public projection changed channel identity")
        projected_allocations.append(
            replace(
                allocation,
                ue_id=f"ue-{ue_index}",
                cell_id="cell-0",
                radio_unit_id="ru-0",
                allocation_id=allocation_id,
                slot_offset=0,
            )
        )
    return projected_allocations


def scenario_from_ulmix_config(config: object) -> Scenario:
    """Project one accepted ULMIX configuration onto public typed objects."""

    from aerial_lls.sim.slots.ulmix_config import UlMixCaseConfig

    from ..scenario import Scenario

    if not isinstance(config, UlMixCaseConfig):
        raise TypeError("ULMIX projection requires an UlMixCaseConfig")
    parts: list[Scenario] = []
    if config.prach is not None:
        parts.append(scenario_from_prach_config(config.prach))
    if config.pucch is not None:
        parts.append(scenario_from_pucch_config(config.pucch))
    if config.srs is not None:
        parts.append(scenario_from_srs_config(config.srs))
    if config.pusch:
        parts.append(scenario_from_pusch_configs(config.pusch))
    if not parts:
        raise ValueError("ULMIX configuration contains no typed channel")

    allocations = _resolve_ulmix_public_allocations(config, parts)

    base = parts[0]
    assert base.gnb is not None
    cell = replace(base.gnb.cells[0], grid_size_rb=base.grid.n_re // 12)
    gnb = Gnb("gnb-0", config.physical_gnb_antennas, (cell,))
    radio_unit = RadioUnit("ru-0", gnb.antennas, (cell.id,))
    ue_by_id = {ue.id: ue for part in parts for ue in part.ues}
    ues = tuple(
        ue_by_id.get(f"ue-{index}", Ue(f"ue-{index}", 1))
        for index in range(config.ue_count)
    )
    # Match the numerical ULMIX owner precedence: PUSCH is the final authority
    # for a shared link, followed by SRS, PUCCH, and PRACH availability.
    links_by_ue: dict[str, RadioLink] = {}
    for part in parts:
        links_by_ue.update((link.ue_id, link) for link in part.radio_links)
    links = tuple(
        replace(
            links_by_ue.get(
                ue.id,
                AwgnRadioLink(
                    ue_id=ue.id,
                    cell_id=cell.id,
                    radio_unit_id=radio_unit.id,
                    snr_db=30.0,
                    seed=config.rng_seed,
                ),
            ),
            cell_id=cell.id,
            radio_unit_id=radio_unit.id,
        )
        for ue in ues
    )
    return Scenario(
        carrier=base.carrier,
        grid=base.grid,
        channels=tuple(allocations),
        gnb=gnb,
        du=Du(
            id="du-0",
            gnb_id=gnb.id,
            cell_ids=(cell.id,),
            radio_unit_ids=(radio_unit.id,),
        ),
        ues=ues,
        radio_units=(radio_unit,),
        radio_links=links,
        ulmix_case_id=config.case_id,
    )


__all__ = [
    "resolve_pusch_config",
    "scenario_from_prach_config",
    "scenario_from_pucch_config",
    "scenario_from_srs_config",
    "scenario_from_ulmix_config",
    "scenario_from_pusch_configs",
]
