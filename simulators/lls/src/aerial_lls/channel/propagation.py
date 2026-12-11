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

"""Line-by-line translation seed for ``nr_matlab/channel/Channel.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.channel.fading import fadingChan
from aerial_lls.channel.fading_cdl import fadingChanCDL2
from aerial_lls.channel.genie import genieChannel
from aerial_lls.runtime.layout import reshape_fortran
from aerial_lls.runtime.numerical_policy import (
    active_dtype_policy,
    active_fidelity_mode,
    resolve_device,
)

_TDL_TYPES = {
    "TDL",
    "TDLA30-5-Low",
    "TDLA30-10-Low",
    "TDLB100-400-Low",
    "TDLC300-100-Low",
    "TDLA30-10-UplinkMedium",
    "TDLB100-400-UplinkMedium",
    "TDLC300-100-UplinkMedium",
}


def _channel_uses_torch(txSamp, Chan, SimCtrl):
    """Select the existing tensor execution lane for this input and configured channel."""
    use_torch = bool(
        isinstance(txSamp, torch.Tensor)
        and (
            Chan.type in {"AWGN", "P2P"}
            or (
                bool(SimCtrl.timeDomainSim)
                and (Chan.type in _TDL_TYPES or Chan.type == "CDL")
                and (Chan.model_source == "custom")
            )
        )
    ) or (
        resolve_device().type == "cuda"
        and bool(SimCtrl.timeDomainSim)
        and (Chan.type in _TDL_TYPES or Chan.type == "CDL")
        and (Chan.model_source == "custom")
    )
    return use_torch


def _apply_tdl_propagation(SimCtrl, Chan, txSamp, carrier, currentTime):
    """Apply the configured TDL source, publish requested genie measurements, and scale its output."""
    if SimCtrl.timeDomainSim and Chan.model_source == "custom":
        rxSampSum = fadingChan(
            txSamp=txSamp, Chan=Chan, SimCtrl=SimCtrl, currentTime=currentTime
        )
        if _genie_enabled(SimCtrl):
            Chan.chanMatrix_FD_oneSlot = genieChannel(
                Chan=Chan, SimCtrl=SimCtrl, currentTime=currentTime, carrier=carrier
            )
    elif not SimCtrl.timeDomainSim and Chan.model_source == "sionna":
        rxSampSum = _apply_sionna_with_optional_genie(txSamp, Chan, SimCtrl)
    elif Chan.model_source == "MATLAB5Gtoolbox":
        raise RuntimeError(
            "MATLAB 5G Toolbox channel objects are an approved external dependency and are not executed by LLS"
        )
    else:
        raise ValueError("TDL source/time-domain combination is not supported")
    rxSampSum = rxSampSum * Chan.gain
    return rxSampSum


def _apply_cdl_propagation(SimCtrl, Chan, txSamp, carrier, currentTime):
    """Apply the configured CDL runtime model and retain its updated channel state."""
    if SimCtrl.timeDomainSim and Chan.model_source == "custom":
        if getattr(Chan, "CDL_updateRateType", None) == "perSymbol":
            rxSampSum = fadingChan(
                txSamp=txSamp, Chan=Chan, SimCtrl=SimCtrl, currentTime=currentTime
            )
        elif getattr(Chan, "CDL2_runtimeModel", None) == "continuous-rays":
            (rxSampSum, Chan) = fadingChanCDL2(
                txSamp=txSamp, Chan=Chan, _SimCtrl=SimCtrl, currentTime=currentTime
            )
        else:
            rxSampSum = fadingChan(
                txSamp=txSamp, Chan=Chan, SimCtrl=SimCtrl, currentTime=currentTime
            )
        if _genie_enabled(SimCtrl):
            Chan.chanMatrix_FD_oneSlot = genieChannel(
                Chan=Chan, SimCtrl=SimCtrl, currentTime=currentTime, carrier=carrier
            )
    elif not SimCtrl.timeDomainSim and Chan.model_source == "sionna":
        rxSampSum = _apply_sionna_with_optional_genie(txSamp, Chan, SimCtrl)
    elif Chan.model_source == "MATLAB5Gtoolbox":
        raise RuntimeError(
            "MATLAB 5G Toolbox channel objects are an approved external dependency and are not executed by LLS"
        )
    else:
        raise ValueError("CDL source/time-domain combination is not supported")
    rxSampSum = rxSampSum * Chan.gain
    return (rxSampSum, Chan)


def _apply_channel_delay_and_cfo(Chan, lenSamp, rxSampSum):
    """Apply the existing circular sample delay and CFO sequence on the current backend."""
    delay_samp = round(Chan.delay / Chan.T_samp)
    if isinstance(rxSampSum, torch.Tensor):
        rxSampSum = torch.roll(rxSampSum, delay_samp, dims=0)
        indices = torch.arange(
            lenSamp, dtype=active_dtype_policy().real, device=rxSampSum.device
        )
        phase = 2 * np.pi * indices * float(Chan.T_samp) * float(Chan.CFO)
        cfo_sequence = torch.polar(torch.ones_like(phase), phase)
        rxSampSum = rxSampSum * cfo_sequence.reshape(-1, 1)
    else:
        rxSampSum = np.roll(rxSampSum, delay_samp, axis=0)
        CFOseq = np.exp(1j * 2 * np.pi * (np.arange(lenSamp) * Chan.T_samp * Chan.CFO))
        rxSampSum = rxSampSum * CFOseq.reshape(-1, 1)
    return rxSampSum


def _apply_sionna_with_optional_genie(txSamp, Chan, SimCtrl):
    """Apply the Sionna leaf and publish its gain-scaled genie matrix only when requested."""
    (rxSampSum, channel_matrix) = _apply_sionna(txSamp, Chan)
    alg = getattr(SimCtrl, "alg", {})
    if getattr(alg, "enable_get_genie_meas", 0) or getattr(
        SimCtrl, "enable_get_genie_channel_matrix", 0
    ):
        Chan.chanMatrix_FD_oneSlot = Chan.gain * channel_matrix
    return rxSampSum


def Channel(txSamp, Chan, SimCtrl, carrier):
    """Simulate mobile channel, preserving the MATLAB call shape."""

    use_torch = _channel_uses_torch(txSamp, Chan, SimCtrl)
    if use_torch:
        txSamp = torch.as_tensor(
            txSamp, dtype=active_dtype_policy().complex, device=resolve_device()
        )
    else:
        txSamp = np.asarray(txSamp)
    lenSamp = txSamp.shape[0]
    currentTime = (SimCtrl.global_idxSlot - 1) * 0.001 / (2**carrier.mu)

    if Chan.type in ["AWGN", "P2P"]:
        rxSampSum = _apply_flat_channel(txSamp, Chan)
        alg = getattr(SimCtrl, "alg", {})
        if getattr(alg, "enable_get_genie_meas", 0) or getattr(
            SimCtrl, "enable_get_genie_channel_matrix", 0
        ):
            base = Chan.gain * np.asarray(Chan.chanMatrix)
            Chan.chanMatrix_FD_oneSlot = np.broadcast_to(
                base.T[None, None, :, :],
                (
                    int(carrier.N_sc),
                    int(carrier.N_symb_slot),
                    base.shape[1],
                    base.shape[0],
                ),
            ).copy()
        if abs(Chan.delay) > 0 or abs(Chan.CFO) > 0:
            if not SimCtrl.timeDomainSim:
                raise ValueError(
                    "To simulate non-zero Chan.CFO or Chan.delay, SimCtrl.timeDomainSim must be set to 1."
                )
    elif Chan.type in _TDL_TYPES:
        rxSampSum = _apply_tdl_propagation(
            SimCtrl=SimCtrl,
            Chan=Chan,
            txSamp=txSamp,
            carrier=carrier,
            currentTime=currentTime,
        )
    elif Chan.type == "CDL":
        rxSampSum, Chan = _apply_cdl_propagation(
            SimCtrl=SimCtrl,
            Chan=Chan,
            txSamp=txSamp,
            carrier=carrier,
            currentTime=currentTime,
        )
    elif Chan.type in ("UMi", "UMa", "RMa"):
        if SimCtrl.timeDomainSim or Chan.model_source != "sionna":
            raise ValueError(
                "UMi/UMa/RMa require frequency-domain simulation with model_source='sionna'"
            )
        rxSampSum, channel_matrix = _apply_sionna(txSamp, Chan)
        rxSampSum = rxSampSum * Chan.gain
        Chan.chanMatrix_FD_oneSlot = Chan.gain * channel_matrix
    else:
        raise ValueError("channel type is not supported ...")

    if SimCtrl.timeDomainSim:
        rxSampSum = _apply_channel_delay_and_cfo(Chan, lenSamp, rxSampSum)

    return rxSampSum, Chan


def _genie_enabled(SimCtrl) -> bool:
    alg = getattr(SimCtrl, "alg", {})
    return bool(
        getattr(alg, "enable_get_genie_meas", 0)
        or getattr(SimCtrl, "enable_get_genie_channel_matrix", 0)
    )


def _apply_flat_channel(txSamp, Chan):
    if isinstance(txSamp, torch.Tensor):
        return _apply_flat_channel_torch(txSamp, Chan)
    chanMatrix = np.asarray(Chan.chanMatrix)
    if txSamp.ndim == 3:
        dim = txSamp.shape
        txSamp1 = txSamp.reshape(dim[0] * dim[1], dim[2], order="F")
        rxSampSum1 = txSamp1 @ chanMatrix
        rxSampSum = rxSampSum1.reshape(dim[0], dim[1], Chan.Nout, order="F")
    elif txSamp.ndim == 2 and Chan.Nin == 1 and txSamp.shape[1] > 1:
        dim = txSamp.shape
        txSamp1 = txSamp.reshape(dim[0] * dim[1], 1, order="F")
        rxSampSum1 = txSamp1 @ chanMatrix
        rxSampSum = rxSampSum1.reshape(dim[0], dim[1], Chan.Nout, order="F")
    else:
        rxSampSum = txSamp @ chanMatrix
    return rxSampSum * Chan.gain


def _apply_flat_channel_torch(txSamp, Chan):
    """Apply AWGN/P2P spatial gain without leaving the selected device."""

    if txSamp.device.type == "cuda" and active_fidelity_mode() == "exact":
        # cuBLAS is free to choose a different complex GEMM reduction tree.
        # Preserve the frozen NumPy/MATLAB arithmetic order for strict TV
        # generation; the performance lane below remains CUDA-native.
        from aerial_lls.runtime.host_boundary import (
            enter_registered_host_numerical_boundary,
        )

        with enter_registered_host_numerical_boundary(
            "reference-flat-channel-reduction"
        ):
            projected = _apply_flat_channel(txSamp.detach().cpu().numpy(), Chan)
        return torch.as_tensor(projected, dtype=txSamp.dtype, device=txSamp.device)

    channel = torch.as_tensor(Chan.chanMatrix, dtype=txSamp.dtype, device=txSamp.device)
    if txSamp.ndim == 3:
        dim = tuple(int(value) for value in txSamp.shape)
        flattened = reshape_fortran(txSamp, (dim[0] * dim[1], dim[2]))
        received = flattened @ channel
        result = reshape_fortran(received, (dim[0], dim[1], int(Chan.Nout)))
    elif txSamp.ndim == 2 and int(Chan.Nin) == 1 and txSamp.shape[1] > 1:
        dim = tuple(int(value) for value in txSamp.shape)
        flattened = reshape_fortran(txSamp, (dim[0] * dim[1], 1))
        received = flattened @ channel
        result = reshape_fortran(received, (dim[0], dim[1], int(Chan.Nout)))
    else:
        result = txSamp @ channel
    return result * float(Chan.gain)


def _apply_sionna(txSamp, Chan):
    """Apply the TensorFlow/Sionna callable with MATLAB's dimension order."""
    values = np.asarray(txSamp)
    tensor_values = np.transpose(values, tuple(reversed(range(values.ndim))))
    try:
        import tensorflow as tf  # type: ignore[import-not-found]

        tensor_values = tf.convert_to_tensor(tensor_values.astype(np.complex64))
    except ModuleNotFoundError:
        tensor_values = tensor_values.astype(np.complex64)
    result = Chan.sionna_chan(tensor_values)
    received, matrix = result[0], result[1]
    if hasattr(received, "numpy"):
        received = received.numpy()
    if hasattr(matrix, "numpy"):
        matrix = matrix.numpy()
    received = np.transpose(
        np.asarray(received), tuple(reversed(range(np.asarray(received).ndim)))
    )
    matrix = np.transpose(
        np.asarray(matrix), tuple(reversed(range(np.asarray(matrix).ndim)))
    )
    return received, matrix
