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

"""Complete structural translation of ``ssb/genSsb.m``."""

from __future__ import annotations

import importlib
from copy import deepcopy
from typing import Any as _Any

import numpy as np
import torch

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime import request_artifact
from aerial_lls.runtime.channel_graph_cache import (
    execute_channel_graph,
    prepared_channel_value,
)
from aerial_lls.runtime.numerical_policy import active_optimization_backend
from aerial_lls.runtime.small_channels import resolve_small_channel_backend
from aerial_lls.ssb._references import _SsbReferences
from aerial_lls.ssb.genSsbIdx import genSsbIdx
from aerial_lls.ssb.reference_cache import (
    dmrs_bank_torch,
    indices_torch,
    pss_bank_torch,
    sss_bank_torch,
)

_SsbArray = np.ndarray | torch.Tensor


def _prepare_ssb_transmit_parameters(
    pdus: _Any, ssb_configuration: _Any, carrier: _Any
) -> tuple[list[_Any], list[_Any]]:
    """Project SSB PDUs into transmit parameters and retain their PBCH payloads."""
    (transmit_parameters, pbch_payloads) = ([], [])
    for pdu in pdus:
        if pdu.betaPss not in (0, 1):
            raise ValueError(f"Unknown value for betaPss: {pdu.betaPss}")
        transmit_parameters.append(
            struct(
                NID=carrier.N_ID_CELL,
                SFN=carrier.idxFrame,
                nHF=ssb_configuration.n_hf,
                Lmax=ssb_configuration.L_max,
                beta_pss=1 if pdu.betaPss == 0 else 10 ** (3 / 20),
                beta_sss=1,
                k_SSB=pdu.ssbSubcarrierOffset,
                blockIndex=pdu.ssbBlockIndex,
                t0=pdu.nSSBStartSymbol,
                f0=(pdu.ssbSubcarrierOffset + pdu.SsbOffsetPointA * carrier.N_sc_RB)
                / 2**carrier.mu,
                enablePrcdBf=pdu.enablePrcdBf,
                PM_W=pdu.PM_W,
            )
        )
        pbch_payloads.append(pdu.bchPayload)
    return (transmit_parameters, pbch_payloads)


def _should_save_ssb_test_vector(
    transmit_parameters: list[_Any], control: _Any, carrier: _Any
) -> bool:
    """Resolve the existing SSB test-vector capture guard with its short-circuit order."""
    save_tv = bool(
        transmit_parameters
        and control.genTV.enable
        and control.genTV.cuPHY
        and (carrier.idxSlotInFrame in control.genTV.slotIdx)
    )
    return save_tv


def _request_ssb_gnb_test_vector(
    control: _Any,
    carrier: _Any,
    pdus: _Any,
    pbch_payloads: list[_Any],
    transmit_parameters: list[_Any],
    delta_grid: _SsbArray,
) -> None:
    """Request the SSB gNB test vector and advance its accepted artifact index."""
    name = f"{control.genTV.TVname}_SSB_gNB_CUPHY_s{carrier.idxSlotInFrame}p{pdus[-1].ssbPduIdx - 1}"
    if not request_artifact(
        "ssb.gnb",
        control.genTV.tvDirName,
        name,
        pbch_payloads,
        transmit_parameters,
        delta_grid,
    ):
        raise RuntimeError("SSB GenTV requires a post-commit artifact collector")
    control.genTV.idx += 1


def genSsb(pduList, ssb, carrier, Xtf):
    params, payloads = _prepare_ssb_transmit_parameters(pduList, ssb, carrier)
    SimCtrl = _sim_ctrl()
    save_tv = _should_save_ssb_test_vector(params, SimCtrl, carrier)
    prepared_delta = None
    if isinstance(Xtf, torch.Tensor) and active_optimization_backend() != "original":
        cache_key = (int(carrier.idxSlotInFrame), tuple(Xtf.shape), str(Xtf.dtype))
        prepared_delta = prepared_channel_value(
            carrier,
            ("ssb", cache_key),
            lambda: genSsb_cuphy(payloads, params, torch.zeros_like(Xtf)).detach(),
        )

    def scatter_prepared(value):
        assert prepared_delta is not None
        for prm in params:
            f0, t0 = int(prm.f0), int(prm.t0)
            value[f0 : f0 + 240, t0 : t0 + 4, :].copy_(
                prepared_delta[f0 : f0 + 240, t0 : t0 + 4, :]
            )
        return value

    if save_tv and isinstance(Xtf, torch.Tensor):
        delta = (
            prepared_delta
            if prepared_delta is not None
            else genSsb_cuphy(payloads, params, torch.zeros_like(Xtf))
        )
        for prm in params:
            f0, t0 = int(prm.f0), int(prm.t0)
            Xtf[f0 : f0 + 240, t0 : t0 + 4, :] = delta[f0 : f0 + 240, t0 : t0 + 4, :]
        output = Xtf
    else:
        before = np.array(Xtf, copy=True) if save_tv else None
        output = (
            execute_channel_graph(
                carrier,
                (
                    "ssb",
                    int(carrier.idxSlotInFrame),
                    "grid",
                    tuple(Xtf.shape),
                    str(Xtf.dtype),
                ),
                scatter_prepared,
                Xtf,
                accepted_auto=True,
            )
            if isinstance(Xtf, torch.Tensor)
            and active_optimization_backend() != "original"
            else genSsb_cuphy(payloads, params, Xtf)
        )
        delta = output - before if save_tv else None
    if save_tv:
        _request_ssb_gnb_test_vector(
            control=SimCtrl,
            carrier=carrier,
            pdus=pduList,
            pbch_payloads=payloads,
            transmit_parameters=params,
            delta_grid=delta,
        )
    return output


def genSsb_cuphy(pbch_payload_list, SSTxParamsList, Xtf):
    if (
        isinstance(Xtf, torch.Tensor)
        and resolve_small_channel_backend("ssb", Xtf) == "numpy"
    ):
        host_dtype = np.complex128 if Xtf.dtype == torch.complex128 else np.complex64
        for payload, prm in zip(pbch_payload_list, SSTxParamsList):
            local = deepcopy(prm)
            f0, t0 = int(local.f0), int(local.t0)
            local.f0 = 0
            local.t0 = 0
            host = np.zeros((240, 4, Xtf.shape[2]), dtype=host_dtype)
            result = _genSsb_cuphy_impl([payload], [local], host)
            Xtf[f0 : f0 + 240, t0 : t0 + 4, :] = torch.as_tensor(
                result, dtype=Xtf.dtype, device=Xtf.device
            )
        return Xtf
    return _genSsb_cuphy_impl(pbch_payload_list, SSTxParamsList, Xtf)


def _encode_ssb_pbch_qpsk_symbols(
    pbch_payload: int, parameters: _Any, output_grid: _SsbArray, tensor_path: bool
) -> _SsbArray:
    """Encode and scramble one PBCH payload into its QPSK symbols."""
    bits = _required("aerial_lls.ssb.pbch_payload_coding", "pbch_payload_coding")(
        pbch_payload,
        parameters.SFN,
        parameters.nHF,
        parameters.blockIndex,
        parameters.NID,
        parameters.Lmax,
        parameters.k_SSB,
    )
    coding_bits = (
        torch.as_tensor(bits, dtype=torch.uint8, device=output_grid.device).reshape(-1)
        if tensor_path
        else np.asarray(bits).reshape(-1)
    )
    (crc_payload, _crc_bits) = _required("aerial_lls.fec.crc", "add_CRC_LUT")(
        coding_bits, "24C"
    )
    (encoded, polar_length) = _required("aerial_lls.ssb.polar_encode", "polar_encode")(
        crc_payload, 56, 864
    )
    rate_matched = _required("aerial_lls.ssb.polar_rate_match", "polar_rate_match")(
        encoded, polar_length, 56, 864
    )
    scrambled = _required("aerial_lls.ssb.pbch_scrambling", "pbch_scrambling")(
        rate_matched, 864, parameters.NID, parameters.Lmax, parameters.blockIndex
    )
    qam = _required("aerial_lls.common.qpsk", "qpsk_modulate")(scrambled, 864)
    if tensor_path:
        qam = qam.to(output_grid.dtype)
    return qam


def _select_ssb_reference_sequences_and_indices(
    parameters: _Any, output_grid: _SsbArray, tensor_path: bool
) -> _SsbReferences:
    """Select SSB resource indices and DMRS, PSS and SSS reference sequences."""
    if tensor_path:
        (qam_idx, dmrs_idx, pss_idx, sss_idx) = indices_torch(
            parameters.NID, output_grid.device
        )
        dmrs_sequence_index = int(parameters.blockIndex) + (
            4 * int(parameters.nHF) if int(parameters.Lmax) == 4 else 0
        )
        dmrs = dmrs_bank_torch(parameters.NID, output_grid.device, output_grid.dtype)[
            dmrs_sequence_index
        ]
        pss = pss_bank_torch(output_grid.device, output_grid.dtype)[
            int(parameters.NID) % 3
        ]
        sss = sss_bank_torch(
            int(parameters.NID) % 3, output_grid.device, output_grid.dtype
        )[int(parameters.NID) // 3]
    else:
        indices = genSsbIdx(parameters.NID)
        (qam_idx, dmrs_idx, pss_idx, sss_idx) = (
            indices.qam_idx,
            indices.dmrs_idx,
            indices.pss_idx,
            indices.sss_idx,
        )
        dmrs = _required("aerial_lls.ssb.build_pbch_dmrs", "build_pbch_dmrs")(
            parameters.Lmax, parameters.blockIndex, parameters.nHF, parameters.NID
        )
        pss = _required("aerial_lls.ssb.build_pss", "build_pss")(parameters.NID)
        sss = _required("aerial_lls.ssb.build_sss", "build_sss")(parameters.NID)
    return _SsbReferences(
        pbch_indices=qam_idx,
        dmrs_indices=dmrs_idx,
        pss_indices=pss_idx,
        sss_indices=sss_idx,
        dmrs_sequence=dmrs,
        pss_sequence=pss,
        sss_sequence=sss,
    )


def _prepare_ssb_precoding_weight_vector(
    parameters: _Any, output_grid: _SsbArray, tensor_path: bool
) -> _SsbArray:
    """Convert authored precoding weights to a flat vector on the output backend."""
    precoding_weights = (
        torch.as_tensor(
            parameters.PM_W, dtype=output_grid.dtype, device=output_grid.device
        ).reshape(-1)
        if tensor_path
        else np.asarray(parameters.PM_W).reshape(-1)
    )
    return precoding_weights


def _genSsb_cuphy_impl(pbch_payload_list, SSTxParamsList, Xtf):
    tensor_path = isinstance(Xtf, torch.Tensor)
    output = Xtf if tensor_path else np.asarray(Xtf)
    for payload, prm in zip(pbch_payload_list, SSTxParamsList):
        qam = _encode_ssb_pbch_qpsk_symbols(
            pbch_payload=payload,
            parameters=prm,
            output_grid=output,
            tensor_path=tensor_path,
        )
        flat_block = (
            torch.zeros(240 * 4, dtype=output.dtype, device=output.device)
            if tensor_path
            else np.zeros(240 * 4, dtype=complex)
        )
        references = _select_ssb_reference_sequences_and_indices(
            prm, output, tensor_path
        )
        flat_block[references.pbch_indices] = prm.beta_sss * qam.reshape(-1)
        flat_block[references.dmrs_indices] = (
            prm.beta_sss * references.dmrs_sequence.reshape(-1)
        )
        flat_block[references.pss_indices] = (
            prm.beta_pss * references.pss_sequence.reshape(-1)
        )
        flat_block[references.sss_indices] = (
            prm.beta_sss * references.sss_sequence.reshape(-1)
        )
        block = (
            flat_block.reshape((4, 240)).transpose(0, 1)
            if tensor_path
            else flat_block.reshape((240, 4), order="F")
        )
        f0, t0 = int(prm.f0), int(prm.t0)
        if prm.enablePrcdBf:
            weights = _prepare_ssb_precoding_weight_vector(prm, output, tensor_path)
            weight_size = weights.numel() if tensor_path else weights.size
            if weight_size < output.shape[2]:
                weights = (
                    torch.nn.functional.pad(weights, (0, output.shape[2] - weight_size))
                    if tensor_path
                    else np.pad(weights, (0, output.shape[2] - weight_size))
                )
            elif weight_size > output.shape[2]:
                import warnings

                warnings.warn("SSB precoding ports exceed antennas", stacklevel=2)
                weights = weights[: output.shape[2]]
            output[f0 : f0 + 240, t0 : t0 + 4, :] = (
                block[:, :, None] * weights[None, None, :]
            )
        else:
            output[f0 : f0 + 240, t0 : t0 + 4, 0] = block
    return output


def _required(module, name):
    return getattr(importlib.import_module(module), name)


def _sim_ctrl():
    from aerial_lls.runtime.configuration_context import SimCtrl

    if SimCtrl is None:
        raise RuntimeError("Global SimCtrl has not been initialized")
    return SimCtrl
