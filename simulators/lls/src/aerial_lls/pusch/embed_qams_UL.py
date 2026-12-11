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

"""Line-by-line translation seed for ``nr_matlab/pxsch/embed_qams_UL.m``."""

from __future__ import annotations

from typing import Any

import torch

from aerial_lls.runtime.layout import reshape_fortran
from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


def _embed_precoded_numpy_pusch_qams(
    grid: Any,
    qams: Any,
    precoding_weights: Any,
    *,
    numpy: Any,
    layers: int,
    symbol_range: range,
    frequency_indices: Any,
    data_subcarrier_count: int,
    dmrs_symbols: list[int],
    dmrs_cdm_groups_without_data: int,
    transform_precoding: bool,
) -> Any:
    """Embed precoded PUSCH symbols with sequential complex64 accumulation."""
    qam_index = 0
    precoding_weights = numpy.asarray(precoding_weights, dtype=numpy.complex64)
    antenna_count = precoding_weights.shape[0]
    layer_qams = qams.reshape(-1, layers, order="F").astype(numpy.complex64)
    qams = numpy.zeros((layer_qams.shape[0], antenna_count), dtype=numpy.complex64)
    for layer_index in range(layer_qams.shape[1]):
        qams = (
            qams
            + layer_qams[:, layer_index : layer_index + 1]
            * precoding_weights[:, layer_index][None, :]
        ).astype(numpy.complex64)
    for symbol_index in symbol_range:
        if symbol_index in dmrs_symbols and dmrs_cdm_groups_without_data == 1:
            symbol_qams = qams[qam_index : qam_index + data_subcarrier_count // 2, :]
            if transform_precoding:
                symbol_qams = (2 / data_subcarrier_count) ** 0.5 * numpy.fft.fft(
                    symbol_qams, axis=0
                )
            grid[frequency_indices[1::2], symbol_index - 1, :] = symbol_qams.reshape(
                data_subcarrier_count // 2, antenna_count
            )
            qam_index = qam_index + data_subcarrier_count // 2
        elif symbol_index not in dmrs_symbols:
            symbol_qams = qams[qam_index : qam_index + data_subcarrier_count, :]
            if transform_precoding:
                symbol_qams = (1 / data_subcarrier_count) ** 0.5 * numpy.fft.fft(
                    symbol_qams, axis=0
                )
            grid[frequency_indices, symbol_index - 1, :] = symbol_qams.reshape(
                data_subcarrier_count, antenna_count
            )
            qam_index = qam_index + data_subcarrier_count
    return grid


def embed_qams_UL(
    xTF: Any,
    Qams: Any,
    lm_flag: int,
    nl: int,
    portIdx: list[int],
    n_scid: int,
    nPrb: int,
    startPrb: int,
    Nf_data: int,
    Nt_data: int,
    N_data: int,
    symIdx_data: list[int],
    symIdx_dmrs: list[int],
    numDmrsCdmGrpsNoData: int,
    isDataPresent: int,
    enableTfPrcd: bool,
    enablePrcdBf: int,
    PM_W: Any,
):
    if isinstance(xTF, torch.Tensor) or isinstance(Qams, torch.Tensor):
        return embed_qams_UL_torch(
            xTF=xTF,
            Qams=Qams,
            lm_flag=lm_flag,
            nl=nl,
            portIdx=portIdx,
            n_scid=n_scid,
            nPrb=nPrb,
            startPrb=startPrb,
            Nf_data=Nf_data,
            Nt_data=Nt_data,
            N_data=N_data,
            symIdx_data=symIdx_data,
            symIdx_dmrs=symIdx_dmrs,
            numDmrsCdmGrpsNoData=numDmrsCdmGrpsNoData,
            isDataPresent=isDataPresent,
            enableTfPrcd=enableTfPrcd,
            enablePrcdBf=enablePrcdBf,
            PM_W=PM_W,
        )
    del portIdx, n_scid, Nt_data, isDataPresent
    np = _import_numpy()
    Qams = np.asarray(Qams, dtype=np.complex128)
    if lm_flag:
        Qams = Qams.reshape(int(nl), int(N_data), order="F").reshape(-1, order="F")
    else:
        Qams = Qams.reshape(int(N_data), int(nl), order="F")
    antIdx = list(range(nl))
    freqIdx_data = 12 * (startPrb - 1) + np.arange(Nf_data)
    QamsIdx = 0
    symAll = range(
        min(symIdx_data[0], symIdx_dmrs[0]), max(symIdx_data[-1], symIdx_dmrs[-1]) + 1
    )
    if enablePrcdBf:
        return _embed_precoded_numpy_pusch_qams(
            xTF,
            Qams,
            PM_W,
            numpy=np,
            layers=nl,
            symbol_range=symAll,
            frequency_indices=freqIdx_data,
            data_subcarrier_count=Nf_data,
            dmrs_symbols=symIdx_dmrs,
            dmrs_cdm_groups_without_data=numDmrsCdmGrpsNoData,
            transform_precoding=enableTfPrcd,
        )
    from aerial_lls.runtime.configuration_context import SimCtrl

    layer_scale = (
        1 / np.sqrt(nl)
        if SimCtrl is not None
        and int(getattr(SimCtrl, "normalize_pusch_tx_power_over_layers", 0))
        else 1.0
    )
    for symIdx in symAll:
        if symIdx in symIdx_dmrs and numDmrsCdmGrpsNoData == 1:
            thisQams = layer_scale * Qams[QamsIdx : QamsIdx + Nf_data // 2, :]
            if enableTfPrcd:
                thisQams = (2 / Nf_data) ** 0.5 * np.fft.fft(thisQams, axis=0)
            xTF[np.ix_(freqIdx_data[1::2], [symIdx - 1], antIdx)] = thisQams.reshape(
                Nf_data // 2, 1, nl
            )
            QamsIdx = QamsIdx + Nf_data // 2
        elif symIdx not in symIdx_dmrs:
            thisQams = layer_scale * Qams[QamsIdx : QamsIdx + Nf_data, :]
            if enableTfPrcd:
                thisQams = (1 / Nf_data) ** 0.5 * np.fft.fft(thisQams, axis=0)
            xTF[np.ix_(freqIdx_data, [symIdx - 1], antIdx)] = thisQams.reshape(
                Nf_data, 1, nl
            )
            QamsIdx = QamsIdx + Nf_data
    return xTF


def embed_qams_UL_torch(
    xTF: Any,
    Qams: Any,
    lm_flag: int,
    nl: int,
    portIdx: list[int],
    n_scid: int,
    nPrb: int,
    startPrb: int,
    Nf_data: int,
    Nt_data: int,
    N_data: int,
    symIdx_data: list[int],
    symIdx_dmrs: list[int],
    numDmrsCdmGrpsNoData: int,
    isDataPresent: int,
    enableTfPrcd: bool,
    enablePrcdBf: int,
    PM_W: Any,
) -> torch.Tensor:
    """Embed PUSCH data without crossing the Torch/NumPy boundary."""

    del portIdx, n_scid, nPrb, Nt_data, isDataPresent
    device = xTF.device if isinstance(xTF, torch.Tensor) else resolve_device()
    dtype = (
        xTF.dtype if isinstance(xTF, torch.Tensor) else active_dtype_policy().complex
    )
    grid = torch.as_tensor(xTF, dtype=dtype, device=device)
    qams = torch.as_tensor(Qams, dtype=dtype, device=device)

    if lm_flag:
        qams = reshape_fortran(qams, (int(nl), int(N_data)))
        qams = reshape_fortran(qams, (int(N_data), int(nl)))
    else:
        qams = reshape_fortran(qams, (int(N_data), int(nl)))

    frequency = 12 * (int(startPrb) - 1) + torch.arange(
        int(Nf_data), dtype=torch.int64, device=device
    )
    data_symbols = [int(value) for value in symIdx_data]
    dmrs_symbols = {int(value) for value in symIdx_dmrs}
    symbol_range = range(
        min(data_symbols[0], min(dmrs_symbols)),
        max(data_symbols[-1], max(dmrs_symbols)) + 1,
    )

    if int(enablePrcdBf):
        weights = torch.as_tensor(PM_W, dtype=dtype, device=device)
        qams = qams @ weights.transpose(0, 1)
        antenna_indices = torch.arange(weights.shape[0], device=device)
    else:
        from aerial_lls.runtime.configuration_context import SimCtrl

        normalize = SimCtrl is not None and int(
            getattr(SimCtrl, "normalize_pusch_tx_power_over_layers", 0)
        )
        if normalize:
            qams = qams / float(nl) ** 0.5
        antenna_indices = torch.arange(int(nl), device=device)

    qam_index = 0
    for symbol in symbol_range:
        if symbol in dmrs_symbols and int(numDmrsCdmGrpsNoData) == 1:
            count = int(Nf_data) // 2
            symbol_frequency = frequency[1::2]
            scale = (2.0 / int(Nf_data)) ** 0.5
        elif symbol not in dmrs_symbols:
            count = int(Nf_data)
            symbol_frequency = frequency
            scale = (1.0 / int(Nf_data)) ** 0.5
        else:
            continue

        values = qams[qam_index : qam_index + count, :]
        if enableTfPrcd:
            # cuFFT complex64 accumulation is not sufficiently close to the
            # MATLAB/5G Toolbox DFT-s-OFDM waveform for the compliance gate.
            # Compute the transform in complex128 and cast only the completed
            # resource-mapped values back to the fast-mode grid dtype.
            values = (scale * torch.fft.fft(values.to(torch.complex128), dim=0)).to(
                dtype
            )
        grid[
            symbol_frequency[:, None],
            int(symbol) - 1,
            antenna_indices[None, :],
        ] = values
        qam_index += count
    return grid


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PUSCH QAM embedding") from exc
    return np


__all__ = ["embed_qams_UL", "embed_qams_UL_torch"]
