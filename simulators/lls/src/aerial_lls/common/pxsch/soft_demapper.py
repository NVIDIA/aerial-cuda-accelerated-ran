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

"""Shared PDSCH/PUSCH soft demapping implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from aerial_lls.runtime.numerical_policy import active_dtype_policy, resolve_device


@dataclass(frozen=True)
class PreparedSoftDemapperState:
    mode: int
    fp_flag: int
    fp_flag_out: int
    spacing: torch.Tensor
    lookup: torch.Tensor | None
    two: torch.Tensor
    levels: tuple[torch.Tensor, ...]

    def to(self, device):
        target = torch.device(device)
        return PreparedSoftDemapperState(
            mode=self.mode,
            fp_flag=self.fp_flag,
            fp_flag_out=self.fp_flag_out,
            spacing=self.spacing.to(target),
            lookup=None if self.lookup is None else self.lookup.to(target),
            two=self.two.to(target),
            levels=tuple(level.to(target) for level in self.levels),
        )


def prepare_soft_demapper_state(table, qam, *, device=None, real_dtype=None):
    target = resolve_device(device)
    dtype = real_dtype or active_dtype_policy().real
    sim_ctrl = getattr(table, "SimCtrl", None)
    mode = (
        int(getattr(sim_ctrl, "useCuphySoftDemapper", 0)) if sim_ctrl is not None else 0
    )
    lookup = None
    if mode == 1:
        lookup = _qam_llr_table_torch(
            table=table, qam=int(qam), dtype=dtype, device=target
        )
    spacing = _qam_spacing_torch(table=table, qam=int(qam), dtype=dtype, device=target)
    return PreparedSoftDemapperState(
        mode=mode,
        fp_flag=int(getattr(sim_ctrl, "fp_flag_pusch_demapper", 0))
        if sim_ctrl is not None
        else 0,
        fp_flag_out=int(getattr(sim_ctrl, "fp_flag_pusch_demapper_out_llr", 0))
        if sim_ctrl is not None
        else 0,
        spacing=spacing,
        lookup=lookup,
        two=torch.full((), 2.0, dtype=dtype, device=target),
        levels=tuple(
            torch.full((), float(level), dtype=dtype, device=target)
            for level in {8: (8, 4, 2), 6: (4, 2), 4: (2,), 2: (), 1: ()}[int(qam)]
        ),
    )


def _validate_numpy_demapper_covariance(
    Ree: Any, TdiMode: int, dmrsIdx: Any, np: Any, nSym_data: int
) -> Any:
    """Normalize the covariance time axis and enforce the selected TDI coverage."""
    if Ree.ndim == 2:
        Ree = Ree[:, :, np.newaxis]
    elif Ree.ndim != 3:
        raise ValueError(
            "Ree must have shape (layers, subcarriers) or (layers, subcarriers, time positions)"
        )
    if TdiMode == 1:
        required_time_positions = len(dmrsIdx)
    elif TdiMode == 2:
        required_time_positions = nSym_data
    else:
        required_time_positions = 1
    if Ree.shape[2] < required_time_positions:
        raise ValueError(
            f"TdiMode={TdiMode} requires {required_time_positions} Ree time positions, but received {Ree.shape[2]}"
        )
    return Ree


def _select_numpy_demapper_noise_grid(
    TdiMode: int,
    Ree: Any,
    dmrsIdx: Any,
    layer: int,
    freqIdx: Any,
    np: Any,
    x_grid: Any,
    symAll: list[int],
    nSym_data: int,
) -> Any:
    """Select the noise grid for the current layer and TDI mode."""
    if TdiMode == 0:
        noise_freq = Ree[layer, freqIdx, 0]
        N0_grid = np.broadcast_to(noise_freq[:, None], x_grid.shape)
    elif TdiMode == 1:
        dmrs_ends = np.asarray(
            [np.asarray(item).reshape(-1, order="F")[-1] for item in dmrsIdx],
            dtype=np.int64,
        )
        dmrs_pos = np.searchsorted(dmrs_ends, symAll, side="left")
        dmrs_pos = np.minimum(dmrs_pos, max(dmrs_ends.size - 1, 0))
        N0_grid = Ree[layer, freqIdx[:, None], dmrs_pos[None, :]]
    elif TdiMode == 2:
        N0_grid = Ree[
            layer, freqIdx[:, None], np.arange(nSym_data, dtype=np.int64)[None, :]
        ]
    else:
        raise ValueError("TdiMode is not supported")
    return N0_grid


def _formula_soft_demap_numpy(
    qam_s: int,
    np: Any,
    x_grid: Any,
    N0_grid: Any,
    d: float,
    pam: int,
    Nf_data: int,
    nSym_data: int,
) -> Any:
    """Compute the formula-based NumPy LLR grid for one layer."""
    if qam_s == 1:
        llr_grid = np.real(x_grid)[None, :, :]
    else:
        llr_real = _max_pam_LLR(y=np.real(x_grid), N0=N0_grid, d=d, m=pam)
        llr_imag = _max_pam_LLR(y=np.imag(x_grid), N0=N0_grid, d=d, m=pam)
        llr_grid = np.empty((qam_s, Nf_data, nSym_data), dtype=np.float64)
        llr_grid[0::2] = llr_real
        llr_grid[1::2] = llr_imag
    return llr_grid


def _neural_soft_demap_numpy(
    np: Any, qam_s: int, Nf_data: int, nSym_data: int, x_grid: Any, T: Any, N0_grid: Any
) -> Any:
    """Apply the neural demapper to each NumPy grid position in order."""
    from aerial_lls.common.pxsch.neural_demapping import llrNetSoftDemapper

    llr_grid = np.empty((qam_s, Nf_data, nSym_data), dtype=np.float64)
    for f in range(Nf_data):
        for t in range(nSym_data):
            llr_grid[:, f, t] = np.asarray(
                llrNetSoftDemapper(
                    in_value=x_grid[f, t],
                    T=T,
                    QAM_bits=qam_s,
                    QAM_noise_var=N0_grid[f, t],
                ),
                dtype=np.float64,
            ).reshape(-1)
    return llr_grid


def _select_torch_demapper_noise_grid(
    TdiMode: int,
    dmrsIdx: Any,
    ree: torch.Tensor,
    layer: int,
    freq: torch.Tensor,
    x_grid: torch.Tensor,
    target: torch.device,
    all_symbols: list[int],
    n_data_symbols: int,
) -> torch.Tensor:
    """Select device-resident covariance values for the current TDI mode."""
    if TdiMode == 0:
        noise = ree[layer].index_select(0, freq)[:, 0, None].expand_as(x_grid.real)
    elif TdiMode == 1:
        ends = torch.tensor(
            [int(torch.as_tensor(item).reshape(-1)[-1]) for item in dmrsIdx],
            dtype=torch.int64,
            device=target,
        )
        symbol_tensor = torch.tensor(all_symbols, dtype=torch.int64, device=target)
        positions = torch.searchsorted(ends, symbol_tensor, right=False).clamp(
            max=max(ends.numel() - 1, 0)
        )
        noise = ree[layer].index_select(0, freq).index_select(1, positions)
    elif TdiMode == 2:
        noise = ree[layer].index_select(0, freq)[:, :n_data_symbols]
    else:
        raise ValueError("TdiMode is not supported")
    return noise


def _demap_prepared_torch_grid(
    qam: int,
    mode: int,
    x_grid: torch.Tensor,
    noise: torch.Tensor,
    prepared: PreparedSoftDemapperState,
    fp_flag: int,
    fp_flag_out: int,
    n_freq_data: int,
    n_data_symbols: int,
) -> torch.Tensor:
    """Apply the selected prepared Torch demapper to one layer grid."""
    if mode == 0:
        llr_grid = _formula_soft_demap_torch(
            values=x_grid, noise=noise, d=prepared.spacing, qam=qam
        )
    elif mode == 1:
        assert prepared.lookup is not None
        llr_grid = _table_soft_demap_torch(
            values=x_grid, table=prepared.lookup, qam=qam, noise=noise
        )
    elif mode == 2:
        flattened = _simplified_soft_demap_torch(
            values=x_grid.reshape(-1),
            qam=qam,
            noise=noise.reshape(-1),
            fp_flag=fp_flag,
            fp_flag_out=fp_flag_out,
            amplitude=prepared.spacing,
            two=prepared.two,
            levels=prepared.levels,
        )
        llr_grid = flattened.reshape(n_freq_data, n_data_symbols, qam).permute(2, 0, 1)
    elif mode == 3:
        llr_grid = _llr_net_soft_demap_torch(x_grid, noise, qam)
    else:
        raise ValueError(f"useCuphySoftDemapper={mode} is undefined")
    return llr_grid


def _numpy_soft_demapper_control_flags(SimCtrl: Any) -> tuple[int, int, int]:
    """Read NumPy demapper selection and precision flags in their original order."""
    useCuphySoftDemapper = (
        int(getattr(SimCtrl, "useCuphySoftDemapper", 0)) if SimCtrl is not None else 0
    )
    fp_flag_pusch_demapper = (
        int(getattr(SimCtrl, "fp_flag_pusch_demapper", 0)) if SimCtrl is not None else 0
    )
    fp_flag_pusch_demapper_out_llr = (
        int(getattr(SimCtrl, "fp_flag_pusch_demapper_out_llr", 0))
        if SimCtrl is not None
        else 0
    )
    return (
        useCuphySoftDemapper,
        fp_flag_pusch_demapper,
        fp_flag_pusch_demapper_out_llr,
    )


def _validate_torch_demapper_covariance(
    TdiMode: int, dmrsIdx: Any, n_data_symbols: int, ree: torch.Tensor
) -> torch.Tensor:
    """Normalize the Torch covariance time axis and enforce TDI coverage."""
    if ree.ndim == 2:
        ree = ree.unsqueeze(2)
    elif ree.ndim != 3:
        raise ValueError(
            "Ree must have shape (layers, subcarriers) or (layers, subcarriers, time positions)"
        )
    required = len(dmrsIdx) if TdiMode == 1 else n_data_symbols if TdiMode == 2 else 1
    if ree.shape[2] < required:
        raise ValueError(
            f"TdiMode={TdiMode} requires {required} Ree time positions, but received {ree.shape[2]}"
        )
    return ree


def softDemapper(
    X_est: Any,
    Ree: Any,
    table: Any,
    nl: int,
    Nt_data: int,
    Nf: int,
    nPrb: int,
    startPrb: int,
    nl_offset: int,
    qam: int,
    n_scid: int,
    TdiMode: int,
    symIdx_data: Any,
    symIdx_dmrs: Any,
    dmrsIdx: Any,
    numDmrsCdmGrpsNoData: int,
    isDataPresent: int,
):
    if isinstance(X_est, torch.Tensor) or isinstance(Ree, torch.Tensor):
        return softDemapper_torch(
            X_est=X_est,
            Ree=Ree,
            table=table,
            nl=nl,
            Nt_data=Nt_data,
            Nf=Nf,
            nPrb=nPrb,
            startPrb=startPrb,
            nl_offset=nl_offset,
            qam=qam,
            n_scid=n_scid,
            TdiMode=TdiMode,
            symIdx_data=symIdx_data,
            symIdx_dmrs=symIdx_dmrs,
            dmrsIdx=dmrsIdx,
            numDmrsCdmGrpsNoData=numDmrsCdmGrpsNoData,
            isDataPresent=isDataPresent,
        )
    np = _import_numpy()
    del n_scid, isDataPresent
    X_est = np.asarray(X_est, dtype=np.complex128)
    Ree = np.asarray(np.real(Ree), dtype=np.float64)
    nl = int(nl)
    Nt_data = int(Nt_data)
    Nf = int(Nf)
    nPrb = int(nPrb)
    startPrb = int(startPrb)
    nl_offset = int(nl_offset)
    qam = int(qam)
    TdiMode = int(TdiMode)
    symIdx_data = [int(v) for v in np.asarray(symIdx_data).reshape(-1, order="F")]
    symIdx_dmrs = [int(v) for v in np.asarray(symIdx_dmrs).reshape(-1, order="F")]
    SimCtrl = getattr(table, "SimCtrl", None)
    useCuphySoftDemapper, fp_flag_pusch_demapper, fp_flag_pusch_demapper_out_llr = (
        _numpy_soft_demapper_control_flags(SimCtrl)
    )

    L_UE = nl
    if int(numDmrsCdmGrpsNoData) == 1:
        symAll = list(
            range(
                min(symIdx_data[0], symIdx_dmrs[0]),
                max(symIdx_data[-1], symIdx_dmrs[-1]) + 1,
            )
        )
        nSym_data = len(symAll)
    else:
        symAll = symIdx_data
        nSym_data = Nt_data

    # MATLAB permits a two-dimensional array to be indexed through an
    # implicit trailing singleton dimension (for example, ``Ree(:,:,1)``).
    # NumPy does not, so preserve the MATLAB shape contract explicitly for
    # one-DMRS allocations before the TDI selectors index the time axis.
    Ree = _validate_numpy_demapper_covariance(
        Ree=Ree, TdiMode=TdiMode, dmrsIdx=dmrsIdx, np=np, nSym_data=nSym_data
    )

    LLR = np.zeros((8, L_UE, Nf, nSym_data), dtype=np.float64)

    Nf_data = 12 * nPrb
    layerQam = [qam] * nl
    freqIdx = 12 * (startPrb - 1) + np.arange(Nf_data)

    for s in range(nl):
        qam_s = int(layerQam[s])
        d = _qam_spacing(table, qam_s, np)

        if useCuphySoftDemapper:
            from aerial_lls.fronthaul.fp16 import fp16nv

            T = _qam_llr_table(table, qam_s)
            T = np.asarray(
                fp16nv(T, int(getattr(SimCtrl, "fp16AlgoSel", 2))),
                dtype=np.float64,
            )

        pam = qam_s // 2
        layer = s + nl_offset
        x_grid = X_est[freqIdx, :nSym_data, layer].copy()
        if qam_s == 1:
            rotations = np.where(
                np.arange(Nf_data) % 2,
                np.exp(-1j * 3 * np.pi / 4),
                np.exp(-1j * np.pi / 4),
            )
            x_grid *= rotations[:, None]

        N0_grid = _select_numpy_demapper_noise_grid(
            TdiMode=TdiMode,
            Ree=Ree,
            dmrsIdx=dmrsIdx,
            layer=layer,
            freqIdx=freqIdx,
            np=np,
            x_grid=x_grid,
            symAll=symAll,
            nSym_data=nSym_data,
        )

        if useCuphySoftDemapper == 0:
            llr_grid = _formula_soft_demap_numpy(
                qam_s=qam_s,
                np=np,
                x_grid=x_grid,
                N0_grid=N0_grid,
                d=d,
                pam=pam,
                Nf_data=Nf_data,
                nSym_data=nSym_data,
            )
        elif useCuphySoftDemapper == 1:
            llr_grid = _table_soft_demap_pointwise(
                values=x_grid, table=T, qam=qam_s, noise=N0_grid
            )
        elif useCuphySoftDemapper == 2:
            llr_cuphy = _cuPhySimplifiedSoftDemapper_Varray(
                in_values=x_grid.reshape(-1, 1, order="C"),
                QAM_bits=qam_s,
                QAM_noise_var=N0_grid.reshape(-1, 1, order="C"),
                fp_flag=fp_flag_pusch_demapper,
                fp_flag_out_llr=fp_flag_pusch_demapper_out_llr,
            )
            llr_grid = np.transpose(
                llr_cuphy.reshape(qam_s, nSym_data, Nf_data, order="F"),
                (0, 2, 1),
            )
        elif useCuphySoftDemapper == 3:
            llr_grid = _neural_soft_demap_numpy(
                np=np,
                qam_s=qam_s,
                Nf_data=Nf_data,
                nSym_data=nSym_data,
                x_grid=x_grid,
                T=T,
                N0_grid=N0_grid,
            )
        else:
            raise ValueError(
                f"useCuphySoftDemapper={useCuphySoftDemapper} is undefined"
            )

        if qam_s == 1 and useCuphySoftDemapper != 2:
            llr_grid = np.real(x_grid)[None, :, :]
        llr_grid[np.isnan(llr_grid)] = 1
        LLR[:qam_s, s, freqIdx, :] = llr_grid

    freqIdx = 12 * (startPrb - 1) + np.arange(12 * nPrb)
    LLR_demap = LLR[:qam, :, freqIdx, :]
    LLRseq = LLR_demap.reshape(-1, 1, order="F")
    return LLRseq, LLR_demap


def softDemapper_torch(
    X_est: Any,
    Ree: Any,
    table: Any,
    nl: int,
    Nt_data: int,
    Nf: int,
    nPrb: int,
    startPrb: int,
    nl_offset: int,
    qam: int,
    n_scid: int,
    TdiMode: int,
    symIdx_data: Any,
    symIdx_dmrs: Any,
    dmrsIdx: Any,
    numDmrsCdmGrpsNoData: int,
    isDataPresent: int,
    *,
    device: torch.device | str | None = None,
    real_dtype: torch.dtype | None = None,
    prepared: PreparedSoftDemapperState | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Device-resident PUSCH demapper matching the legacy MATLAB layout."""

    del n_scid, isDataPresent
    target = (
        X_est.device
        if isinstance(X_est, torch.Tensor) and device is None
        else resolve_device(device)
    )
    dtype = real_dtype or active_dtype_policy().real
    complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    x_est = torch.as_tensor(X_est, dtype=complex_dtype, device=target)
    ree = torch.real(torch.as_tensor(Ree, device=target)).to(dtype)
    nl, Nt_data, Nf = int(nl), int(Nt_data), int(Nf)
    nPrb, startPrb = int(nPrb), int(startPrb)
    nl_offset, qam, TdiMode = int(nl_offset), int(qam), int(TdiMode)
    data_symbols = [int(v) for v in torch.as_tensor(symIdx_data).reshape(-1).tolist()]
    dmrs_symbols = [int(v) for v in torch.as_tensor(symIdx_dmrs).reshape(-1).tolist()]
    if prepared is None:
        prepared = prepare_soft_demapper_state(
            table, qam, device=target, real_dtype=dtype
        )
    elif prepared.spacing.device != target:
        prepared = prepared.to(target)
    mode, fp_flag, fp_flag_out = prepared.mode, prepared.fp_flag, prepared.fp_flag_out

    if int(numDmrsCdmGrpsNoData) == 1:
        all_symbols = list(
            range(
                min(data_symbols[0], dmrs_symbols[0]),
                max(data_symbols[-1], dmrs_symbols[-1]) + 1,
            )
        )
        n_data_symbols = len(all_symbols)
    else:
        all_symbols = data_symbols
        n_data_symbols = Nt_data

    ree = _validate_torch_demapper_covariance(
        TdiMode=TdiMode, dmrsIdx=dmrsIdx, n_data_symbols=n_data_symbols, ree=ree
    )

    llr = torch.zeros((8, nl, Nf, n_data_symbols), dtype=dtype, device=target)
    n_freq_data = 12 * nPrb
    freq = 12 * (startPrb - 1) + torch.arange(n_freq_data, device=target)
    for layer_local in range(nl):
        layer = layer_local + nl_offset
        x_grid = x_est.index_select(0, freq)[:, :n_data_symbols, layer].clone()
        if qam == 1:
            positions = torch.arange(n_freq_data, device=target)
            phases = torch.where(
                positions % 2 == 1,
                torch.full(
                    (n_freq_data,), -3 * torch.pi / 4, dtype=dtype, device=target
                ),
                torch.full((n_freq_data,), -torch.pi / 4, dtype=dtype, device=target),
            )
            x_grid = x_grid * torch.exp(1j * phases)[:, None]

        noise = _select_torch_demapper_noise_grid(
            TdiMode=TdiMode,
            dmrsIdx=dmrsIdx,
            ree=ree,
            layer=layer,
            freq=freq,
            x_grid=x_grid,
            target=target,
            all_symbols=all_symbols,
            n_data_symbols=n_data_symbols,
        )

        llr_grid = _demap_prepared_torch_grid(
            qam=qam,
            mode=mode,
            x_grid=x_grid,
            noise=noise,
            prepared=prepared,
            fp_flag=fp_flag,
            fp_flag_out=fp_flag_out,
            n_freq_data=n_freq_data,
            n_data_symbols=n_data_symbols,
        )

        if qam == 1 and mode != 2:
            llr_grid = x_grid.real.unsqueeze(0)
        llr_grid = torch.nan_to_num(llr_grid, nan=1.0)
        llr[:qam, layer_local].index_copy_(1, freq, llr_grid)

    selected = llr[:qam].index_select(2, freq)
    # MATLAB/NumPy order='F': dimension zero changes fastest.
    sequence = selected.permute(3, 2, 1, 0).reshape(-1, 1)
    return sequence, selected


def _qam_spacing_torch(
    table: Any, qam: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    import math

    value = {
        # pi/2-BPSK uses unit amplitude in the simplified demapper.  The
        # formula/table paths replace its LLR with the real component, so this
        # value only affects the prepared mode-2 execution state.
        1: 1.0,
        2: getattr(table, "d_qpsk", math.sqrt(0.5)),
        4: getattr(table, "d_qam16", math.sqrt(0.1)),
        6: getattr(table, "d_qam64", math.sqrt(1 / 42)),
        8: getattr(table, "d_qam256", math.sqrt(1 / 170)),
    }.get(qam)
    if value is None:
        raise ValueError("qam is not supported")
    return torch.as_tensor(value, dtype=dtype, device=device)


def _qam_llr_table_torch(
    table: Any, qam: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    from aerial_lls.fronthaul.fp16 import fp16nv

    value = _qam_llr_table(table, qam)
    sim_ctrl = getattr(table, "SimCtrl", None)
    value = fp16nv(value, int(getattr(sim_ctrl, "fp16AlgoSel", 2)))
    return torch.as_tensor(value, dtype=dtype, device=device)


def _max_pam_llr_torch(
    y: torch.Tensor, noise: torch.Tensor, d: torch.Tensor, m: int
) -> torch.Tensor:
    values = [y]
    for index in range(m - 1):
        values.append(d * 2 ** (m - index - 1) - torch.abs(values[-1]))
    soft = torch.stack(values)
    min1 = (d + torch.abs(soft)) ** 2
    min2 = (torch.abs(soft[-1]) - d) ** 2
    return torch.where(soft >= 0, (min1 - min2) / noise, (min2 - min1) / noise)


def _formula_soft_demap_torch(
    values: torch.Tensor, noise: torch.Tensor, d: torch.Tensor, qam: int
) -> torch.Tensor:
    if qam == 1:
        return values.real.unsqueeze(0)
    pam = qam // 2
    real = _max_pam_llr_torch(y=values.real, noise=noise, d=d, m=pam)
    imag = _max_pam_llr_torch(y=values.imag, noise=noise, d=d, m=pam)
    result = torch.empty(
        (qam,) + tuple(values.shape), dtype=noise.dtype, device=values.device
    )
    result[0::2] = real
    result[1::2] = imag
    return result


def _table_soft_demap_torch(
    values: torch.Tensor, table: torch.Tensor, qam: int, noise: torch.Tensor
) -> torch.Tensor:
    result = torch.empty(
        (qam,) + tuple(values.shape), dtype=noise.dtype, device=values.device
    )
    x = table[:, 0].contiguous()
    for index in range(qam // 2):
        y = table[:, index + 1]
        for output, component in (
            (2 * index, values.real),
            (2 * index + 1, values.imag),
        ):
            upper = torch.searchsorted(x, component.contiguous(), right=True).clamp(
                1, x.numel() - 1
            )
            lower = upper - 1
            result[output] = (y[upper] - y[lower]) / (x[upper] - x[lower]) * (
                component - x[lower]
            ) + y[lower]
    return result / (noise.unsqueeze(0) / 2)


def _quantize_fp_torch(values: torch.Tensor, fp_flag: int) -> torch.Tensor:
    if fp_flag == 0:
        return values
    if fp_flag == 1:
        target = torch.complex64 if values.is_complex() else torch.float32
        return values.to(target).to(values.dtype)
    exponent, mantissa = {2: (8, 10), 3: (5, 10), 4: (8, 7), 5: (4, 3), 6: (5, 2)}[
        fp_flag
    ]
    if values.is_complex():
        return torch.complex(
            _quantize_real_fp_torch(values.real, exponent, mantissa),
            _quantize_real_fp_torch(values.imag, exponent, mantissa),
        )
    return _quantize_real_fp_torch(values, exponent, mantissa)


def _quantize_real_fp_torch(
    values: torch.Tensor, exponent: int, mantissa: int
) -> torch.Tensor:
    emax = 2 ** (exponent - 1) - 1
    emin = 1 - emax
    smallest = 2.0 ** (emin - mantissa)
    largest_subnormal = 2.0**emin * (1.0 - 2.0 ** (-mantissa))
    largest = 2.0**emax * (2.0 - 2.0 ** (-mantissa))
    absolute = torch.abs(values)
    step = torch.where(
        absolute <= largest_subnormal,
        torch.full_like(values, smallest),
        torch.pow(
            2.0, torch.floor(torch.log2(torch.clamp(absolute, min=smallest))) - mantissa
        ),
    )
    rounded = torch.sign(values) * torch.floor(torch.abs(values / step) + 0.5) * step
    rounded = torch.where(absolute < smallest, torch.zeros_like(rounded), rounded)
    return torch.where(absolute > largest, torch.sign(values) * torch.inf, rounded)


def _simplified_soft_demap_torch(
    values: torch.Tensor,
    qam: int,
    noise: torch.Tensor,
    fp_flag: int,
    fp_flag_out: int,
    *,
    amplitude: torch.Tensor | None = None,
    two: torch.Tensor | None = None,
    levels: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    q = lambda value: _quantize_fp_torch(value, fp_flag)
    values, noise = q(values), q(noise)
    if two is None:
        two = torch.full((), 2.0, dtype=noise.dtype, device=noise.device)
    pam_noise = q(noise / q(two))
    phase, quadrature = q(values.real), q(values.imag)
    llr = torch.zeros((qam, values.numel()), dtype=noise.dtype, device=values.device)
    if amplitude is None:
        amplitude = torch.full(
            (),
            {8: 1 / 170**0.5, 6: 1 / 42**0.5, 4: 1 / 10**0.5, 2: 1 / 2**0.5, 1: 1.0}[
                qam
            ],
            dtype=noise.dtype,
            device=noise.device,
        )
    amplitude = q(amplitude)
    llr[0] = phase
    if qam > 1:
        llr[1] = quadrature
    if levels is None:
        levels = tuple(
            torch.full((), float(level), dtype=noise.dtype, device=noise.device)
            for level in {8: (8, 4, 2), 6: (4, 2), 4: (2,), 2: (), 1: ()}[qam]
        )
    current_real, current_imag = phase, quadrature
    for bit_index, level_value in enumerate(levels, start=1):
        level_value = q(level_value)
        current_real = q(-q(torch.abs(current_real)) + q(level_value * amplitude))
        current_imag = q(-q(torch.abs(current_imag)) + q(level_value * amplitude))
        llr[2 * bit_index] = current_real
        llr[2 * bit_index + 1] = current_imag
    llr = q(q(llr * q(two)) * amplitude)
    inverse = q(q(torch.ones_like(pam_noise)) / pam_noise)
    inverse_interleaved = inverse.unsqueeze(1).expand(-1, qam).reshape(-1)
    output = q(inverse_interleaved * llr.transpose(0, 1).reshape(-1))
    return _quantize_fp_torch(output, fp_flag_out)


def _llr_net_soft_demap_torch(
    values: torch.Tensor, noise: torch.Tensor, qam: int
) -> torch.Tensor:
    if qam < 4:
        raise ValueError("llrNetSoftDemapper requires at least 16QAM")
    weight0 = torch.tensor(
        [
            [0.0058, -0.6743],
            [0.0021, -0.2509],
            [-0.5530, -0.0419],
            [0.5395, 0.0221],
            [0.3179, -0.0273],
            [0.0011, 0.5740],
            [0.0028, -0.1160],
            [-0.3987, 0.0146],
        ],
        dtype=noise.dtype,
        device=values.device,
    )
    bias0 = torch.tensor(
        [-0.2127, 0.1184, 0.3271, -0.4823, 0.2116, -0.2491, -0.2803, -0.3550],
        dtype=noise.dtype,
        device=values.device,
    )
    weight1 = torch.tensor(
        [
            [0.0173, 0.0079, -0.3718, 0.5660, 0.1948, -0.0165, -0.1694, -0.4164],
            [-0.4814, -0.1283, -0.1623, 0.1515, -0.2611, 0.6248, -0.0513, 0.2159],
            [0.0093, -0.0241, -0.0974, -0.3561, -0.1616, 0.0101, -0.0692, -0.4729],
            [-0.3954, 0.0888, 0.1118, -0.1078, 0.1780, -0.4141, -0.1620, -0.1487],
        ],
        dtype=noise.dtype,
        device=values.device,
    )
    bias1 = torch.tensor(
        [0.0972, 0.1598, 0.3587, 0.2990], dtype=noise.dtype, device=values.device
    )
    network_input = torch.stack((values.real * 3, values.imag * 3), dim=-1)
    hidden = torch.relu(network_input @ weight0.T + bias0)
    first_four = (hidden @ weight1.T + bias1) * (1 / (noise / 2)).unsqueeze(-1) * 0.8
    result = torch.zeros(
        (qam,) + tuple(values.shape), dtype=noise.dtype, device=values.device
    )
    result[:4] = first_four.permute(2, 0, 1)
    return result


def _qam_spacing(table: Any, qam: int, np: Any) -> float:
    if qam in (1, 2):
        return float(getattr(table, "d_qpsk", np.sqrt(0.5)))
    if qam == 4:
        return float(getattr(table, "d_qam16", np.sqrt(0.1)))
    if qam == 6:
        return float(getattr(table, "d_qam64", np.sqrt(1 / 42)))
    if qam == 8:
        return float(getattr(table, "d_qam256", np.sqrt(1 / 170)))
    raise ValueError("qam is not supported")


def _qam_llr_table(table: Any, qam: int):
    if qam in (1, 2):
        return getattr(table, "QAM4_LLR")
    if qam == 4:
        return getattr(table, "QAM16_LLR")
    if qam == 6:
        return getattr(table, "QAM64_LLR")
    if qam == 8:
        return getattr(table, "QAM256_LLR")
    raise ValueError("qam is not supported")


def _max_pam_LLR(y: float, N0: float, d: float, m: int):
    np = _import_numpy()
    y = np.asarray(y, dtype=np.float64)
    y_soft = np.empty((m,) + y.shape, dtype=np.float64)
    y_soft[0] = y
    for i in range(m - 1):
        y_soft[i + 1] = d * 2 ** (m - i - 1) - abs(y_soft[i])

    min1_dist = (d + np.abs(y_soft)) ** 2
    min2_dist = (abs(y_soft[-1]) - d) ** 2
    return np.where(
        y_soft >= 0,
        (min1_dist - min2_dist) / N0,
        (min2_dist - min1_dist) / N0,
    )


def _table_soft_demap_pointwise(values: Any, table: Any, qam: int, noise: Any):
    np = _import_numpy()
    values = np.asarray(values)
    table = np.asarray(table)
    pam = qam // 2
    llr = np.empty((qam,) + values.shape, dtype=np.float64)
    x = table[:, 0]
    for index in range(pam):
        y = table[:, index + 1]
        for output, component in (
            (2 * index, values.real),
            (2 * index + 1, values.imag),
        ):
            upper = np.searchsorted(x, component, side="right")
            upper = np.clip(upper, 1, x.size - 1)
            lower = upper - 1
            llr[output] = (y[upper] - y[lower]) / (x[upper] - x[lower]) * (
                component - x[lower]
            ) + y[lower]
    return llr / (np.asarray(noise, dtype=np.float64)[None, :, :] / 2)


def _cuPhySimplifiedSoftDemapper_Varray(
    in_values: Any,
    QAM_bits: int,
    QAM_noise_var: Any,
    fp_flag: int,
    fp_flag_out_llr: int,
):
    from aerial_lls.common.pxsch.fixed_demapping import (
        cuPhySimplifiedSoftDemapper_Varray,
    )

    return cuPhySimplifiedSoftDemapper_Varray(
        in_values=in_values,
        QAM_bits=QAM_bits,
        QAM_noise_var=QAM_noise_var,
        fp_flag=fp_flag,
        fp_flag_out_llr=fp_flag_out_llr,
    )


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PUSCH soft demapping") from exc
    return np


__all__ = [
    "PreparedSoftDemapperState",
    "prepare_soft_demapper_state",
    "softDemapper",
    "softDemapper_torch",
]
