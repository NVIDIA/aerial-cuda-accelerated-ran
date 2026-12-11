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

"""Typed numerical model derived from live ULMIX authoring state."""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Iterable

from aerial_lls.case_policy import (
    ArtifactCompatibilityProfile as ArtifactCompatibilityProfile,
)
from aerial_lls.case_policy import (
    resolve_srs_policies,
    resolve_ulmix_artifact_profile,
)
from aerial_lls.prach.config import (
    PrachCarrierConfig,
    PrachCaseConfig,
    PrachChannelConfig,
    PrachOccasionConfig,
)
from aerial_lls.pucch.config import (
    PucchAlgorithmConfig,
    PucchCarrierConfig,
    PucchCaseConfig,
    PucchChannelConfig,
    PucchPduConfig,
)
from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.runtime import (
    ConfigurationProvenance,
    ResolvedGentvConfiguration,
    derived_configuration,
)
from aerial_lls.sim.configuration.initSysPar import initSysPar
from aerial_lls.sim.configuration.syspar_yaml_view import syspar_yaml_view
from aerial_lls.sim.slots.ulmix_config import UlMixCaseConfig, UlMixRngEvent
from aerial_lls.srs.config import (
    SrsAlgorithmConfig,
    SrsCarrierConfig,
    SrsCaseConfig,
    SrsChannelConfig,
    SrsPduConfig,
)

from .config import (
    UlMixResolvedConfig,
    _plain,
    resolve_ulmix_case,
    ulmix_table_rows,
)


@lru_cache(maxsize=1)
def _yaml_default_channels() -> dict[str, Any]:
    defaults = _plain(syspar_yaml_view(initSysPar()))
    return {name: defaults[name] for name in ("pdsch", "csirs", "Interf_Chan")}


def _ulmix_yaml_configuration(system: Any) -> dict[str, Any] | None:
    if not bool(system.SimCtrl.genTV.genYamlCfg):
        return None
    document = _plain(syspar_yaml_view(system))
    # MATLAB's single-element cell value remains a YAML sequence; the
    # translated resolver collapses it to a scalar for numerical use.
    negative_tv = document["SimCtrl"]["negTV"]
    ro_value = negative_tv.get("roConfigFieldValue")
    if (
        negative_tv.get("roConfigFieldName")
        and ro_value is not None
        and not isinstance(ro_value, list)
    ):
        negative_tv["roConfigFieldValue"] = [ro_value]
    # The numerical resolver trims inactive channel records; MATLAB writes
    # the original initSysPar defaults in its pre-simulation Cfg YAML.
    for name, default in _yaml_default_channels().items():
        if not document[name]:
            document[name] = deepcopy(default)
    return document


def _slot(system: Any) -> int:
    value = system.SimCtrl.genTV.slotIdx
    if isinstance(value, list):
        return int(value[0])
    return int(value)


def _beam_indices(value: object) -> tuple[int, ...]:
    if isinstance(value, list):
        return tuple(int(item) for item in value)
    return (int(value),)


def _integer_tuple(value: object) -> tuple[int, ...]:
    if isinstance(value, list):
        return tuple(int(item) for item in value)
    return (int(value),)


def _channel(system: Any, ue_index: int) -> Any:
    channels = system.Chan
    return channels[min(int(ue_index), len(channels) - 1)]


def _matrix_offset(system: Any, ue_index: int) -> int:
    carrier = system.carrier
    stride = 2 * int(carrier.Nant_UE) * int(carrier.Nant_gNB)
    # P2P uses a deterministic identity; only earlier AWGN matrices draw RNG.
    random_channels = sum(
        str(_channel(system, index).type).upper() != "P2P"
        for index in range(int(ue_index))
    )
    return 69 + random_channels * stride


def _authoring_rng_seed(resolved: UlMixResolvedConfig) -> int:
    """Return the live donor's case-specific MATLAB Threefry seed."""

    return int(resolved.system.SimCtrl.matlabRngStream.seed)


def _prach(resolved: UlMixResolvedConfig, count: int) -> PrachCaseConfig | None:
    if not count:
        return None
    system = resolved.system
    carrier = system.carrier
    beamformed = bool(
        system.SimCtrl.enable_static_dynamic_beamforming
        or system.SimCtrl.enable_dynamic_BF
    )
    occasions = tuple(
        PrachOccasionConfig(
            configuration_index=int(pdu.configurationIndex),
            restricted_set=int(pdu.restrictedSet),
            root_sequence_index=int(pdu.rootSequenceIndex),
            zero_correlation_zone=int(pdu.zeroCorrelationZone),
            preamble_index=int(pdu.prmbIdx),
            n_ra_start=int(pdu.n_RA_start),
            msg1_fdm=int(pdu.msg1_FDM),
            noncoherent_accumulations=int(pdu.N_nc),
            ssb_index=int(pdu.ssbIdx),
            ue_indices=_integer_tuple(pdu.idxUE),
            beam_indices=_beam_indices(pdu.beamIdx),
            digital_bf_interfaces=int(pdu.digBFInterfaces),
            force_threshold=float(pdu.force_thr0),
            all_subframes=bool(pdu.allSubframes),
        )
        for pdu in system.prach[:count]
    )
    detector_antennas = (
        len(occasions[0].beam_indices) if beamformed else int(carrier.Nant_gNB)
    )
    channels = tuple(
        PrachChannelConfig(
            snr_db=float(channel.SNR),
            delay_seconds=float(channel.delay),
            cfo_hz=float(channel.CFO),
            gain=float(channel.gain),
            rng_seed=_authoring_rng_seed(resolved),
            matrix_rng_offset=_matrix_offset(system, index),
            input_antennas=int(carrier.Nant_UE),
            output_antennas=int(carrier.Nant_gNB),
        )
        for index in range(int(system.SimCtrl.N_UE))
        for channel in (_channel(system, index),)
    )
    return PrachCaseConfig(
        case_id=resolved.case_id,
        carrier=PrachCarrierConfig(
            numerology=int(carrier.mu),
            duplex=int(carrier.duplex),
            grid_resource_blocks=int(carrier.N_grid_size_mu),
            gnb_antennas=detector_antennas,
            ue_antennas=int(carrier.Nant_UE),
            cell_identity=int(carrier.N_ID_CELL),
            grid_start=int(carrier.N_grid_start_mu),
            carrier_frequency_ghz=float(carrier.carrierFreq),
        ),
        occasions=occasions,
        channels=channels,
        slot_indices=(_slot(system),),
        force_receive_zero=bool(system.SimCtrl.forceRxZero),
        bfp_width=int(system.SimCtrl.BFPforCuphy),
        fixed_point_width=int(system.SimCtrl.FixedPointforCuphy),
        generate_ue_tv=bool(system.SimCtrl.genTV.enableUE),
        generate_yaml=bool(system.SimCtrl.genTV.genYamlCfg),
        scheduled_occasion_count=count,
    )


def _pucch(resolved: UlMixResolvedConfig, count: int) -> PucchCaseConfig | None:
    if not count:
        return None
    system = resolved.system
    carrier = system.carrier
    beamformed = bool(
        system.SimCtrl.enable_static_dynamic_beamforming
        or system.SimCtrl.enable_dynamic_BF
    )
    detector_antennas = (
        int(carrier.N_FhPort_UL) if beamformed else int(carrier.Nant_gNB)
    )
    pdus = tuple(
        PucchPduConfig(
            ue_index=int(pdu.idxUE),
            bwp_size=int(pdu.BWPSize),
            bwp_start=int(pdu.BWPStart),
            rnti=int(pdu.RNTI),
            format_type=int(pdu.FormatType),
            multi_slot_tx_indicator=int(pdu.multiSlotTxIndicator),
            pi2_bpsk=int(pdu.pi2Bpsk),
            max_code_rate=int(pdu.maxCodeRate),
            prb_start=int(pdu.prbStart),
            prb_size=int(pdu.prbSize),
            start_symbol=int(pdu.startSym),
            symbol_count=int(pdu.nSym),
            frequency_hopping=int(pdu.freqHopFlag),
            second_hop_prb=int(pdu.secondHopPRB),
            group_hopping=int(pdu.groupHopFlag),
            sequence_hopping=int(pdu.sequenceHopFlag),
            hopping_id=int(pdu.hoppingId),
            initial_cyclic_shift=int(pdu.cs0),
            data_scrambling_id=int(pdu.dataScramblingId),
            time_domain_occ_index=int(pdu.tOCCidx),
            pre_dft_occ_index=int(pdu.PreDftOccIdx),
            pre_dft_occ_length=int(pdu.PreDftOccLen),
            additional_dmrs=int(pdu.AddDmrsFlag),
            dmrs_scrambling_id=int(pdu.DmrsScramblingId),
            dmrs_cyclic_shift=int(pdu.DMRScyclicshift),
            digital_bf_interfaces=int(pdu.digBFInterfaces),
            beam_indices=_beam_indices(pdu.beamIdx),
            sr_flag=int(pdu.SRFlag),
            harq_bits=int(pdu.BitLenHarq),
            sr_bits=int(pdu.BitLenSr),
            csi_part1_bits=int(pdu.BitLenCsiPart1),
            positive_sr=int(pdu.positiveSR),
            dtx=int(pdu.DTX),
            dtx_threshold=float(pdu.DTXthreshold),
            rank=int(pdu.rank),
            rank_bit_offset=int(pdu.rankBitOffset),
            rank_bit_size=int(pdu.rankBitSize),
            csi_part2_reports=int(pdu.UciP1ToP2Crpd.numPart2s),
        )
        for pdu in system.pucch[:count]
    )
    channels = tuple(
        PucchChannelConfig(
            snr_db=float(_channel(system, pdu.ue_index).SNR),
            delay_seconds=float(_channel(system, pdu.ue_index).delay),
            cfo_hz=float(_channel(system, pdu.ue_index).CFO),
            gain=float(_channel(system, pdu.ue_index).gain),
            rng_seed=_authoring_rng_seed(resolved),
            matrix_rng_offset=_matrix_offset(system, pdu.ue_index),
            input_antennas=int(carrier.Nant_UE),
            output_antennas=int(carrier.Nant_gNB),
            channel_type=str(_channel(system, pdu.ue_index).type),
        )
        for pdu in pdus
    )
    alg = system.SimCtrl.alg
    force = str(system.SimCtrl.force_pucch_payload_as).lower()
    if force not in {"random", "zeros", "ones"}:
        force = "random"
    return PucchCaseConfig(
        case_id=resolved.case_id,
        carrier=PucchCarrierConfig(
            numerology=int(carrier.mu),
            grid_resource_blocks=int(carrier.N_grid_size_mu),
            gnb_antennas=detector_antennas,
            ue_antennas=int(carrier.Nant_UE),
            cell_identity=int(carrier.N_ID_CELL),
            duplex=int(carrier.duplex),
            grid_start=int(carrier.N_grid_start_mu),
            carrier_frequency_ghz=float(carrier.carrierFreq),
        ),
        pdus=pdus,
        channels=channels,
        slot_index=_slot(system),
        algorithm=PucchAlgorithmConfig(
            use_nr_uci_decode=bool(alg.useNrUCIDecode),
            dtx_mode_format2=bool(alg.dtxModePf2),
            tdi_mode_format3=int(alg.TdiModePf3),
            list_length=int(alg.listLength),
        ),
        time_domain_simulation=bool(system.SimCtrl.timeDomainSim),
        force_receive_zero=bool(system.SimCtrl.forceRxZero),
        bfp_width=int(system.SimCtrl.BFPforCuphy),
        fixed_point_width=int(system.SimCtrl.FixedPointforCuphy),
        force_payload=force,
        generate_ue_tv=bool(system.SimCtrl.genTV.enableUE),
        generate_yaml=bool(system.SimCtrl.genTV.genYamlCfg),
    )


def _pdu_row(
    case_id: int, pdu: dict[str, Any], carrier: dict[str, Any], slot: int
) -> dict[str, int]:
    positions = [index for index, value in enumerate(pdu["DmrsSymbPos"]) if value]
    runs: list[list[int]] = []
    for symbol in positions:
        if not runs or symbol != runs[-1][-1] + 1:
            runs.append([symbol])
        else:
            runs[-1].append(symbol)
    max_length = max(map(len, runs), default=1)
    port = pdu.get("portIdx", 0)
    if isinstance(port, list):
        port = port[0]
    return {
        "caseNum": case_id,
        "mcsTable": int(pdu["mcsTable"]),
        "mcs": int(pdu["mcsIndex"]),
        "nl": int(pdu["nrOfLayers"]),
        "rb0": int(pdu["rbStart"]),
        "Nrb": int(pdu["rbSize"]),
        "sym0": int(pdu["StartSymbolIndex"]),
        "Nsym": int(pdu["NrOfSymbols"]),
        "SCID": int(pdu["SCID"]),
        "BWP0": int(pdu["BWPStart"]),
        "nBWP": int(pdu["BWPSize"]),
        "RNTI": int(pdu["RNTI"]),
        "rvIdx": int(pdu["rvIndex"]),
        "dataScId": int(pdu["dataScramblingId"]),
        "dmrs0": positions[0] if positions else int(carrier.get("dmrsTypeAPos", 2)),
        "maxLen": max_length,
        "addPos": max(0, len(runs) - 1),
        "dmrsScId": int(pdu["DmrsScramblingId"]),
        "nCdm": int(pdu["numDmrsCdmGrpsNoData"]),
        "port0": int(port),
        "nAnt": int(carrier["Nant_gNB"]),
        "slotIdx": slot % int(carrier["N_slot_frame_mu"]),
    }


def _pusch(resolved: UlMixResolvedConfig, count: int) -> tuple[PuschCaseConfig, ...]:
    if not count:
        return ()
    system = resolved.system
    carrier = _plain(system.carrier)
    receiver_carrier = deepcopy(carrier)
    if bool(system.SimCtrl.enable_dynamic_BF):
        # Dynamic UL beamforming serializes the physical Nant_gNB streams, but
        # the PUSCH receiver operates after projection onto the fronthaul UL
        # interfaces.  Preserve the physical count on UlMixCaseConfig and give
        # this channel-local typed config the receiver-side antenna count.
        receiver_carrier["Nant_gNB"] = int(receiver_carrier["N_FhPort_UL"])
    simulation = _plain(system.SimCtrl)
    slot = _slot(system)
    result = []
    for source in system.pusch[:count]:
        pdu = _plain(source)
        precoding = pdu.get("prcdBf", 0)
        if isinstance(precoding, (list, tuple)):
            # MATLAB treats [] as disabled.  YAML import can also preserve a
            # one-element MATLAB vector, which is semantically scalar here.
            precoding = precoding[0] if precoding else 0
        pdu["prcdBf"] = precoding
        ue_index = int(pdu["idxUE"])
        authored_ports = pdu.get("portIdx", 0)
        ports = _integer_tuple(authored_ports)
        pdu["portIdx"] = ports[0]
        if isinstance(authored_ports, (list, tuple)):
            pdu["_yaml_portIdx"] = list(ports)
        manifest = deepcopy(gentv_manifest(7201))
        config = manifest["configuration"]
        config["case_table_row"] = _pdu_row(
            case_id=resolved.case_id, pdu=pdu, carrier=receiver_carrier, slot=slot
        )
        config["carrier"].update(receiver_carrier)
        config["pusch"] = deepcopy(pdu)
        config["pusch_all"] = [deepcopy(pdu)]
        config["channel"] = _plain(_channel(system, ue_index))
        config["channel_all"] = [_plain(value) for value in system.Chan]
        config["simulation"].update(simulation)
        if not bool(getattr(resolved, "legacy_csi2_metadata_conversion", True)):
            # General RUNSIM does not execute the standalone PUSCH catalog's
            # late FAPI-0.2-to-0.4 CSI2 metadata conversion.  It still derives
            # the on-air legacy CSI2 payload from pduBitmap bit 5, but its gNB
            # descriptor fields remain zero.
            config["simulation"]["legacy_csi2_metadata_conversion"] = 0
        config["rng"].update(
            {
                "seed": int(pdu.get("seed", resolved.case_id)),
                "matrix_seed": _authoring_rng_seed(resolved),
                "matrix_offset": _matrix_offset(system, ue_index),
            }
        )
        # Standalone PUSCH cases 7950..7953 use a case-ID fallback for
        # forceRxVal. ULMIX reuses those IDs for unrelated multi-UE cases;
        # its live SimCtrl value must take precedence over that fallback.
        result.append(
            replace(
                PuschCaseConfig.from_semantic_manifest(manifest),
                force_receive_value=int(system.SimCtrl.forceRxVal),
            )
        )
    return tuple(result)


def _srs(resolved: UlMixResolvedConfig, count: int) -> SrsCaseConfig | None:
    if not count:
        return None
    system = resolved.system
    carrier = system.carrier
    pdus = tuple(
        SrsPduConfig(
            ue_index=int(pdu.idxUE),
            rnti=int(pdu.RNTI),
            bwp_size=int(pdu.BWPSize),
            bwp_start=int(pdu.BWPStart),
            antenna_ports=int(pdu.numAntPorts),
            symbols=int(pdu.numSymbols),
            repetitions=int(pdu.numRepetitions),
            start_symbol=int(pdu.timeStartPosition),
            configuration_index=int(pdu.configIndex),
            sequence_id=int(pdu.sequenceId),
            bandwidth_index=int(pdu.bandwidthIndex),
            comb_size=int(pdu.combSize),
            comb_offset=int(pdu.combOffset),
            cyclic_shift=int(pdu.cyclicShift),
            frequency_position=int(pdu.frequencyPosition),
            frequency_shift=int(pdu.frequencyShift),
            frequency_hopping=int(pdu.frequencyHopping),
            group_or_sequence_hopping=int(pdu.groupOrSequenceHopping),
            resource_type=int(pdu.resourceType),
            periodicity=int(pdu.Tsrs),
            offset=int(pdu.Toffset),
            beamforming=int(pdu.Beamforming),
            digital_bf_interfaces=int(pdu.digBFInterfaces),
            beam_indices=_beam_indices(pdu.beamIdx),
            total_ue_antennas=int(pdu.numTotalUeAntennas),
            resource_set_ue_antennas=int(pdu.ueAntennasInThisSrsResourceSet),
            sampled_ue_antennas=int(pdu.sampledUeAntennas),
            usage=int(pdu.usage),
            prg_size=int(pdu.prgSize),
            estimate_buffer_index=int(
                getattr(pdu, "srsChestBufferIndex", int(pdu.RNTI) - 1)
            ),
        )
        for pdu in system.srs[:count]
    )
    channels = tuple(
        SrsChannelConfig(
            snr_db=float(_channel(system, pdu.ue_index).SNR),
            delay_seconds=float(_channel(system, pdu.ue_index).delay),
            cfo_hz=float(_channel(system, pdu.ue_index).CFO),
            gain=float(_channel(system, pdu.ue_index).gain),
            rng_seed=_authoring_rng_seed(resolved),
            matrix_rng_offset=_matrix_offset(system, pdu.ue_index),
            input_antennas=int(carrier.Nant_UE),
            output_antennas=int(carrier.Nant_gNB),
            channel_type=str(_channel(system, pdu.ue_index).type),
            delay_profile=str(_channel(system, pdu.ue_index).DelayProfile),
            delay_spread_seconds=float(_channel(system, pdu.ue_index).DelaySpread),
        )
        for pdu in pdus
    )
    alg = system.SimCtrl.alg
    execution_compatibility, artifact_profile = resolve_srs_policies(resolved.case_id)
    return SrsCaseConfig(
        case_id=resolved.case_id,
        carrier=SrsCarrierConfig(
            numerology=int(carrier.mu),
            grid_resource_blocks=int(carrier.N_grid_size_mu),
            gnb_antennas=int(carrier.Nant_gNB),
            gnb_srs_antennas=int(carrier.Nant_gNB_srs),
            ue_antennas=int(carrier.Nant_UE),
            cell_identity=int(carrier.N_ID_CELL),
            downlink_fronthaul_ports=int(carrier.N_FhPort_DL),
            uplink_fronthaul_ports=int(carrier.N_FhPort_UL),
            sfn_start=int(carrier.SFN_start),
        ),
        pdus=pdus,
        channels=channels,
        slot_index=_slot(system),
        algorithm=SrsAlgorithmConfig(
            estimator=int(alg.srs_chEst_alg_selector),
            normalization=int(alg.srs_chEst_toL2_normalization_algo_selector),
            constant_scaler=float(alg.srs_chEst_toL2_constant_scaler),
            report_physical_phase=bool(
                getattr(system.SimCtrl, "reportSrsPhysicalHest", False)
            ),
        ),
        time_domain_simulation=bool(system.SimCtrl.timeDomainSim),
        force_receive_zero=bool(system.SimCtrl.forceRxZero),
        dynamic_beamforming=bool(system.SimCtrl.enable_dynamic_BF),
        bfp_width=int(system.SimCtrl.BFPforCuphy),
        generate_ue_tv=bool(system.SimCtrl.genTV.enableUE),
        generate_yaml=bool(system.SimCtrl.genTV.genYamlCfg),
        rng_seed=_authoring_rng_seed(resolved),
        scheduled_ue_count=count,
        artifact_reference_requested=bool(
            system.SimCtrl.genTV.cuPHY or system.SimCtrl.genTV.FAPI
        ),
        execution_compatibility=execution_compatibility,
        artifact_profile=artifact_profile,
    )


def _append_ulmix_pusch_rng_event(
    config: PuschCaseConfig,
    raw: Any,
    events: list[UlMixRngEvent],
    ue_index: int,
    stream_seed: int,
    stream_offset: int,
) -> tuple[int, int]:
    """Append one PUSCH draw/reset event and advance the receive RNG seed and offset."""
    data_present = bool(config.pdu_bitmap & 1)
    seed = int(raw.seed)
    # UEtransmitter resets Threefry for a positive authored seed or an absent
    # data payload. Empty seed-zero PERF payloads also restart at zero;
    # preserve that handoff rather than continuing the authoring stream.
    authored_payload = getattr(raw, "payload", ())
    reset = seed if data_present and (seed > 0 or not authored_payload) else None
    if reset is not None:
        (stream_seed, stream_offset) = (reset, 0)
    draws = (
        (config.coding.transport_block_size if data_present else 0)
        + int(config.harq_ack_bit_length)
        + int(config.csi_part1_bit_length)
        + int(config.csi_part2_bit_length)
    )
    stream_offset += draws
    events.append(
        UlMixRngEvent(
            ue_index=ue_index, channel="pusch", draw_count=draws, reset_seed=reset
        )
    )
    return (stream_seed, stream_offset)


def _plan_ulmix_receive_rng_events(
    resolved: UlMixResolvedConfig,
    system: Any,
    pucch: PucchCaseConfig | None,
    counts: dict[str, int],
    pusch: tuple[PuschCaseConfig, ...],
) -> tuple[int, int, list[UlMixRngEvent]]:
    """Plan UE-ordered payload draws and receive RNG state without consuming the stream."""
    stream_seed = _authoring_rng_seed(resolved)
    stream_offset = _matrix_offset(system, int(system.SimCtrl.N_UE))
    events: list[UlMixRngEvent] = []
    pucch_by_ue: dict[int, list[Any]] = {}
    if pucch is not None:
        for pdu in pucch.pdus:
            pucch_by_ue.setdefault(pdu.ue_index, []).append(pdu)
    pusch_by_ue: dict[int, list[tuple[Any, PuschCaseConfig]]] = {}
    for raw, config in zip(system.pusch[: counts["pusch"]], pusch, strict=True):
        pusch_by_ue.setdefault(config.ue_index, []).append((raw, config))
    for ue_index in range(int(system.SimCtrl.N_UE)):
        for pdu in pucch_by_ue.get(ue_index, ()):
            draws = (
                0
                if pdu.dtx or pucch.force_payload != "random"
                else pdu.harq_bits + pdu.sr_bits + pdu.csi_part1_bits
            )
            stream_offset += draws
            events.append(UlMixRngEvent(ue_index, "pucch", draws))
        for raw, config in pusch_by_ue.get(ue_index, ()):
            stream_seed, stream_offset = _append_ulmix_pusch_rng_event(
                config=config,
                raw=raw,
                events=events,
                ue_index=ue_index,
                stream_seed=stream_seed,
                stream_offset=stream_offset,
            )
    return (stream_seed, stream_offset, events)


def _build_resolved_case(resolved: UlMixResolvedConfig) -> UlMixCaseConfig:
    counts = dict(resolved.allocation_counts)
    system = resolved.system
    negative = system.SimCtrl.negTV
    prach = _prach(resolved, counts["prach"])
    pucch = _pucch(resolved, counts["pucch"])
    pusch = _pusch(resolved, counts["pusch"])
    srs = _srs(resolved, counts["srs"])
    negative_names = _plain(negative.pduFieldName)
    negative_values = _plain(negative.pduFieldValue)
    if not isinstance(negative_names, list):
        negative_names = [] if negative_names in (None, "") else [negative_names]
    if not isinstance(negative_values, list):
        negative_values = [] if negative_values in (None, "") else [negative_values]
    negative_fields = tuple(
        (str(name), int(value))
        for name, value in zip(negative_names, negative_values, strict=True)
    )
    negative_ro_names = _plain(getattr(negative, "roConfigFieldName", ()))
    negative_ro_values = _plain(getattr(negative, "roConfigFieldValue", ()))
    if not isinstance(negative_ro_names, list):
        negative_ro_names = (
            [] if negative_ro_names in (None, "") else [negative_ro_names]
        )
    if not isinstance(negative_ro_values, list):
        negative_ro_values = (
            [] if negative_ro_values in (None, "") else [negative_ro_values]
        )
    negative_ro_fields = tuple(
        (str(name), int(value))
        for name, value in zip(negative_ro_names, negative_ro_values, strict=True)
    )
    alg_overrides = tuple(
        (str(name), value)
        for name, value in _plain(system.SimCtrl.alg).items()
        if isinstance(value, (bool, int, float, str))
    )
    stream_seed, stream_offset, events = _plan_ulmix_receive_rng_events(
        resolved=resolved, system=system, pucch=pucch, counts=counts, pusch=pusch
    )
    config = UlMixCaseConfig(
        case_id=resolved.case_id,
        slot_index=_slot(system),
        cell_config_index=resolved.row.cell_config,
        prach=prach,
        pucch=pucch,
        pusch=pusch,
        srs=srs,
        emit_cuphy=bool(system.SimCtrl.genTV.cuPHY),
        emit_fapi=bool(system.SimCtrl.genTV.FAPI),
        negative_mode=int(negative.enable),
        rng_seed=_authoring_rng_seed(resolved),
        physical_ue_count=int(system.SimCtrl.N_UE),
        physical_gnb_antennas=int(system.carrier.Nant_gNB),
        receive_rng_seed=stream_seed,
        receive_rng_offset=stream_offset,
        rng_events=tuple(events),
        negative_pdu_fields=negative_fields,
        negative_ro_fields=negative_ro_fields,
        alg_overrides=alg_overrides,
        static_dynamic_beamforming=bool(
            system.SimCtrl.enable_static_dynamic_beamforming
        ),
        num_static_beam_idx=int(system.SimCtrl.num_static_beamIdx),
        num_trx_beamforming=int(system.SimCtrl.num_TRX_beamforming),
        srs_state_enabled=bool(system.SimCtrl.enableSrsState),
        srs_known_channel=bool(system.SimCtrl.BfKnownChannel),
        srs_update_slots=int(system.SimCtrl.nSlotSrsUpdate),
        configuration_provenance=getattr(system, "configuration_provenance", None),
        yaml_configuration=_ulmix_yaml_configuration(system),
        artifact_profile=resolve_ulmix_artifact_profile(resolved.case_id),
    )
    parent = getattr(resolved, "resolution", None)
    if isinstance(parent, ResolvedGentvConfiguration):
        native = derived_configuration(
            parent,
            config,
            resolver="lls.catalogs.mixed_uplink.build_ulmix_case_config",
        )
        config = replace(config, configuration_provenance=native.provenance)
    return config


def build_ulmix_case_config(case_id: int) -> UlMixCaseConfig:
    """Resolve one table row in real time and convert every active channel."""

    return _build_resolved_case(resolve_ulmix_case(int(case_id)))


def _runtime_case_id(system: Any) -> int:
    """Recover an optional numeric case identifier at the SysPar boundary.

    General RUNSIM YAML is not required to carry a catalog case number.  A
    numeric ``TVname`` is useful for trace and artifact identity when present;
    otherwise zero is the explicit non-catalog sentinel.
    """

    name = str(getattr(getattr(system.SimCtrl, "genTV", object()), "TVname", ""))
    matches = re.findall(r"(?:^|_)(\d{3,})(?:_|$)", name)
    return int(matches[-1]) if matches else 0


def _runtime_allocation_counts(system: Any) -> dict[str, int]:
    allocation = system.testAlloc
    counts: dict[str, int] = {}
    for channel in ("prach", "pucch", "pusch", "srs"):
        scheduled = int(getattr(allocation, channel, 0))
        configured = getattr(system, channel, ())
        if not scheduled:
            counts[channel] = 0
        elif isinstance(configured, (list, tuple)):
            counts[channel] = min(scheduled, len(configured))
        else:
            counts[channel] = 1
    return counts


def build_ulmix_case_from_syspar(
    system: Any,
    *,
    case_id: int | None = None,
    cell_config_index: int = 0,
    legacy_csi2_metadata_conversion: bool = True,
) -> UlMixCaseConfig:
    """Translate one already-resolved RUNSIM SysPar slot to native UL types.

    This is the sole legacy-input mapping used by both ULMIX authoring and
    general RUNSIM.  The returned object owns no reference to the mutable
    SysPar graph; every numerical field is copied into frozen channel-local
    dataclasses before execution.
    """

    provenance = getattr(system, "configuration_provenance", None)
    source = SimpleNamespace(
        case_id=_runtime_case_id(system) if case_id is None else int(case_id),
        system=system,
        legacy_csi2_metadata_conversion=bool(legacy_csi2_metadata_conversion),
        allocation_counts=tuple(_runtime_allocation_counts(system).items()),
        row=SimpleNamespace(cell_config=int(cell_config_index)),
        resolution=(
            ResolvedGentvConfiguration(system, provenance)
            if isinstance(provenance, ConfigurationProvenance)
            else None
        ),
    )
    return _build_resolved_case(source)


def build_ulmix_case_configs(case_ids: Iterable[int]) -> tuple[UlMixCaseConfig, ...]:
    """Resolve an ordered case batch with one donor-table traversal."""

    selected = tuple(int(value) for value in case_ids)
    rows = {row.case_id: row for row in ulmix_table_rows()}
    unknown = tuple(value for value in selected if value not in rows)
    if unknown:
        raise ValueError(f"ULMIX case {unknown[0]} is not configured")
    return tuple(
        _build_resolved_case(resolve_ulmix_case(case_id)) for case_id in selected
    )


__all__ = [
    "UlMixCaseConfig",
    "UlMixRngEvent",
    "build_ulmix_case_config",
    "build_ulmix_case_configs",
    "build_ulmix_case_from_syspar",
]
