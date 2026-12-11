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

"""TC7201 UE cuPHY and resolved-SysPar oracle validation."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
import yaml

from aerial_lls.artifacts import compare_h5_exact, write_pusch_ue_cuphy
from aerial_lls.pusch import PuschCaseConfig, PuschTxResult

ConfigPath = tuple[str | int, ...]


def tc7201_config_projection(config: PuschCaseConfig) -> dict[ConfigPath, Any]:
    """Project TC7201 fields into the resolved oracle YAML layout."""

    dmrs_mask = [0] * config.carrier.symbols_per_slot
    for symbol in config.dmrs.symbols:
        dmrs_mask[symbol - 1] = 1
    port_index: int | list[int] = config.dmrs.port_indices[0] - 1
    if len(config.dmrs.port_indices) > 1:
        port_index = [value - 1 for value in config.dmrs.port_indices]
    return {
        ("carrier", "mu"): config.carrier.numerology,
        ("carrier", "N_grid_size_mu"): config.carrier.grid_resource_blocks,
        ("carrier", "N_ID_CELL"): config.carrier.cell_identity,
        ("carrier", "Nant_gNB"): config.channel.output_antennas,
        ("carrier", "Nant_UE"): config.channel.input_antennas,
        ("SimCtrl", "N_frame"): 1,
        ("SimCtrl", "N_slot_run"): config.carrier.slot_index + 1,
        ("SimCtrl", "timeDomainSim"): 0,
        ("SimCtrl", "normalize_pusch_tx_power_over_layers"): int(
            config.normalize_power_over_layers
        ),
        ("SimCtrl", "genTV", "enable"): 1,
        ("SimCtrl", "genTV", "enableUE"): 1,
        ("SimCtrl", "genTV", "genYamlCfg"): 1,
        ("SimCtrl", "genTV", "slotIdx"): config.carrier.slot_index,
        ("SimCtrl", "genTV", "TVname"): f"TVnr_{config.case_id:04d}",
        ("SimCtrl", "alg", "ChEst_alg_selector"): config.receiver.channel_estimator,
        (
            "SimCtrl",
            "alg",
            "ChEst_MMSE_w_delay_and_spread_est_opt",
        ): config.receiver.mmse_delay_spread_option,
        ("SimCtrl", "alg", "enableIrc"): int(config.receiver.irc_enabled),
        ("SimCtrl", "alg", "TdiMode"): config.receiver.tdi_mode,
        ("SimCtrl", "alg", "enableCfoEstimation"): int(
            config.receiver.cfo_estimation_enabled
        ),
        ("SimCtrl", "alg", "enableCfoCorrection"): int(
            config.receiver.cfo_correction_enabled
        ),
        ("SimCtrl", "alg", "enableToEstimation"): int(
            config.receiver.timing_estimation_enabled
        ),
        ("SimCtrl", "alg", "enableToCorrection"): int(
            config.receiver.timing_correction_enabled
        ),
        ("SimCtrl", "alg", "LDPC_maxItr"): config.receiver.ldpc_max_iterations,
        ("SimCtrl", "alg", "LDPC_enableEarlyTerm"): int(
            config.receiver.ldpc_early_termination_enabled
        ),
        ("SimCtrl", "alg", "LDPC_flags"): config.receiver.ldpc_flags,
        ("Chan", 0, "type"): "AWGN",
        ("Chan", 0, "SNR"): config.channel.snr_db,
        ("Chan", 0, "gain"): config.channel.gain,
        ("pusch", 0, "pduBitmap"): config.pdu_bitmap,
        ("pusch", 0, "BWPSize"): config.allocation.bwp_size,
        ("pusch", 0, "BWPStart"): config.allocation.bwp_start,
        ("pusch", 0, "RNTI"): config.rnti,
        ("pusch", 0, "mcsIndex"): config.coding.mcs_index,
        ("pusch", 0, "mcsTable"): config.coding.mcs_table,
        ("pusch", 0, "rvIndex"): config.coding.redundancy_version,
        ("pusch", 0, "TransformPrecoding"): int(not config.transform_precoding),
        ("pusch", 0, "dataScramblingId"): config.data_scrambling_identity,
        ("pusch", 0, "nrOfLayers"): config.allocation.layers,
        ("pusch", 0, "portIdx"): port_index,
        ("pusch", 0, "DmrsSymbPos"): dmrs_mask,
        ("pusch", 0, "dmrsConfigType"): config.dmrs.configuration_type,
        ("pusch", 0, "DmrsScramblingId"): config.dmrs.scrambling_identity,
        ("pusch", 0, "puschIdentity"): config.pusch_identity,
        ("pusch", 0, "SCID"): config.dmrs.scid,
        ("pusch", 0, "numDmrsCdmGrpsNoData"): config.dmrs.cdm_groups_without_data,
        ("pusch", 0, "rbStart"): config.allocation.rb_start,
        ("pusch", 0, "rbSize"): config.allocation.rb_size,
        ("pusch", 0, "StartSymbolIndex"): config.allocation.start_symbol_one_based - 1,
        ("pusch", 0, "NrOfSymbols"): config.allocation.symbol_count,
        ("pusch", 0, "prcdBf"): int(config.precoding_enabled),
        ("pusch", 0, "maxLayers"): config.max_layers,
        ("pusch", 0, "maxQm"): config.max_modulation_order,
        ("pusch", 0, "n_PRB_LBRM"): config.lbrm_resource_blocks,
        ("pusch", 0, "seed"): config.channel.rng_seed,
        ("pusch", 0, "idxUE"): config.ue_index,
        ("pusch", 0, "idxUeg"): config.ue_group_index,
        ("pusch", 0, "alphaScaling"): config.alpha_scaling,
        ("pusch", 0, "betaOffsetHarqAck"): config.beta_offset_harq_ack,
        ("pusch", 0, "betaOffsetCsi1"): config.beta_offset_csi1,
        ("pusch", 0, "betaOffsetCsi2"): config.beta_offset_csi2,
        ("pusch", 0, "groupOrSequenceHopping"): config.group_or_sequence_hopping,
    }


def compare_tc7201_config_yaml(
    config: PuschCaseConfig, reference: Path | str
) -> dict[str, Any]:
    """Compare every projected TC7201 field with the resolved oracle YAML."""

    path = Path(reference)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    mismatches: list[dict[str, Any]] = []
    projection = tc7201_config_projection(config)
    for field, expected in projection.items():
        actual: Any = document
        try:
            for component in field:
                actual = actual[component]
        except (KeyError, IndexError, TypeError):
            mismatches.append(
                {
                    "path": _format_path(field),
                    "expected": expected,
                    "actual": "<missing>",
                }
            )
            continue
        if actual != expected:
            mismatches.append(
                {"path": _format_path(field), "expected": expected, "actual": actual}
            )
    return {
        "passed": not mismatches,
        "reference": str(path),
        "checked_fields": len(projection),
        "mismatches": mismatches,
    }


def compare_tc7201_ue_h5(
    config: PuschCaseConfig,
    payload: torch.Tensor,
    transmit: PuschTxResult,
    reference: Path | str,
) -> dict[str, Any]:
    """Write the UE artifact and compare it exactly with the oracle TV."""

    with TemporaryDirectory(prefix="lls_tc7201_ue_") as directory:
        candidate = write_pusch_ue_cuphy(
            destination=Path(directory) / "TVnr_7201_PUSCH_UE_CUPHY_s0p0.h5",
            config=config,
            payload=payload,
            result=transmit,
        )
        return compare_h5_exact(candidate, reference)


def _format_path(path: ConfigPath) -> str:
    value = "$"
    for component in path:
        value += f"[{component}]" if isinstance(component, int) else f".{component}"
    return value
