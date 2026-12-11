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

"""Line-by-line translation seed for ``nr_matlab/pxsch/LDPC_decode.m``."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import torch

from aerial_lls.fec.crc import CRC_decode, CRC_decode_torch
from aerial_lls.interop.matlab.structure import struct
from aerial_lls.runtime.numerical_policy import active_fidelity_mode, resolve_device
from aerial_lls.runtime.resources import active_runtime_resources

from .checks import compute_check
from .tables import load_Tanner

_LDPC_GRAPH_CACHE_LIMIT = 32
_LDPC_GRAPH_CACHE = OrderedDict()
_LDPC_GRAPH_FAILURES = set()


def reset_ldpc_cuda_graph_cache() -> None:
    """Drop process-local LDPC CUDA graphs and remembered capture failures.

    This lifecycle hook is intended for test and worker teardown, after any
    outstanding CUDA work has been synchronized by the caller.  Normal decode
    paths retain the cache across calls for performance.
    """

    _LDPC_GRAPH_CACHE.clear()
    _LDPC_GRAPH_FAILURES.clear()


def LDPC_decode(
    LLR: Any,
    nV_parity: int,
    puschTable: Any,
    Zc: int,
    C: int,
    BGN: int,
    i_LS: int,
    K_prime: int,
    CRCstr: str,
    maxNumItr_CBs: Any,
    *,
    prepared: PreparedLdpcState | None = None,
    decoder_options: LdpcDecoderOptions | None = None,
):
    if isinstance(LLR, torch.Tensor):
        return LDPC_decode_torch(
            LLR=LLR,
            nV_parity=nV_parity,
            puschTable=puschTable,
            Zc=Zc,
            C=C,
            BGN=BGN,
            i_LS=i_LS,
            K_prime=K_prime,
            CRCstr=CRCstr,
            maxNumItr_CBs=maxNumItr_CBs,
            prepared=prepared,
            decoder_options=decoder_options,
        )
    np = _import_numpy()
    LLR = np.asarray(LLR, dtype=np.float64)
    nV_parity = int(nV_parity)
    Zc = int(Zc)
    C = int(C)
    BGN = int(BGN)
    i_LS = int(i_LS)
    K_prime = int(K_prime)

    SimCtrl = getattr(puschTable, "SimCtrl", struct())
    alg = getattr(SimCtrl, "alg", struct())
    LDPCpar = struct()
    LDPCpar.earlyTerm = getattr(alg, "LDPC_enableEarlyTerm", 0)
    LDPCpar.earlyTermAlg = getattr(alg, "LDPC_earlyTermAlg", "PCE")
    LDPCpar.NBF_num_consecutive_itr = getattr(
        alg, "LDPC_earlyTerm_NBF_num_consecutive_itr", 2
    )
    LDPCpar.SAFEET_badItrThres = getattr(alg, "LDPC_earlyTerm_SAFEET_badItrThres", 2)
    LDPCpar.numCWs = C
    LDPCpar.K_prime = K_prime
    LDPCpar.puschTable = puschTable
    LDPCpar.BGN = BGN
    LDPCpar.CRCstr = CRCstr

    maxNumItr_CBs = np.asarray(maxNumItr_CBs, dtype=np.int64).reshape(-1)
    if len(maxNumItr_CBs) == 1:
        maxNumItr_CBs = np.full(C, int(maxNumItr_CBs[0]), dtype=np.int64)

    TannerPar = load_Tanner(BGN=BGN, i_LS=i_LS, Zc=Zc, table=puschTable)
    nV_sym = TannerPar.nV_sym
    nV = nV_sym + nV_parity
    nC = nV_parity

    LDPCpar.alpha = _set_LDPC_normalization(nV_parity, BGN)

    LLR = np.vstack((np.zeros((2 * Zc, C), dtype=np.float64), LLR[: Zc * (nV - 2), :]))
    LLR = LLR.reshape(Zc, nV, C, order="F")

    TbCbs_est = np.zeros((Zc, nV, C), dtype=np.int16)
    numItr = np.zeros((C, 1), dtype=np.int64)
    badItrCnt = np.zeros((C, 1), dtype=np.int64)

    for c in range(C):
        LDPCpar.maxItr = int(maxNumItr_CBs[c])
        TbCbs_est[:, :, c], numItr[c, 0], badItrCnt[c, 0] = _MSA_layering(
            LLR=LLR[:, :, c], nC=nC, Zc=Zc, LDPCpar=LDPCpar, TannerPar=TannerPar
        )

    if BGN == 1:
        TbCbs_est = TbCbs_est[:, :22, :]
        TbCbs_est = TbCbs_est.reshape(22 * Zc, C, order="F")
    else:
        TbCbs_est = TbCbs_est[:, :10, :]
        TbCbs_est = TbCbs_est.reshape(10 * Zc, C, order="F")

    return TbCbs_est, numItr, badItrCnt


@dataclass(frozen=True)
class PreparedLdpcState:
    neighbor_indices: tuple[torch.Tensor, ...]
    shifts: tuple[torch.Tensor, ...]
    roll_forward: tuple[torch.Tensor, ...]
    roll_backward: tuple[torch.Tensor, ...]
    n_v_sym: int
    n_v: int
    n_c: int
    lifting_size: int

    def to(self, device) -> "PreparedLdpcState":
        target = torch.device(device)
        move = lambda items: tuple(item.to(target) for item in items)
        return PreparedLdpcState(
            neighbor_indices=move(self.neighbor_indices),
            shifts=move(self.shifts),
            roll_forward=move(self.roll_forward),
            roll_backward=move(self.roll_backward),
            n_v_sym=self.n_v_sym,
            n_v=self.n_v,
            n_c=self.n_c,
            lifting_size=self.lifting_size,
        )


@dataclass(frozen=True)
class LdpcDecoderOptions:
    early_term: int
    early_algorithm: str
    consecutive_iterations: int
    safeet_bad_threshold: int


def _validate_ldpc_options(options: LdpcDecoderOptions) -> None:
    if options.early_term not in (0, 1):
        raise ValueError("LDPC early termination enable must be 0 or 1")
    if not options.early_term:
        return
    if options.early_algorithm not in ("PCE", "CRC", "NBF", "CPCE", "SAFEET"):
        raise ValueError("Undefined LDPC early termination algorithm")
    if (
        not isinstance(options.consecutive_iterations, int)
        or not isinstance(options.safeet_bad_threshold, int)
        or options.consecutive_iterations < 1
        or options.safeet_bad_threshold < 0
    ):
        raise ValueError(
            "LDPC stopping counts must be positive and SAFEET threshold nonnegative"
        )


def prepare_ldpc_decoder_options(table):
    sim_ctrl = getattr(table, "SimCtrl", struct())
    alg = getattr(sim_ctrl, "alg", struct())
    return LdpcDecoderOptions(
        early_term=int(getattr(alg, "LDPC_enableEarlyTerm", 0)),
        early_algorithm=getattr(alg, "LDPC_earlyTermAlg", "PCE"),
        consecutive_iterations=int(
            getattr(alg, "LDPC_earlyTerm_NBF_num_consecutive_itr", 2)
        ),
        safeet_bad_threshold=int(getattr(alg, "LDPC_earlyTerm_SAFEET_badItrThres", 2)),
    )


def prepare_ldpc_state(BGN, i_LS, Zc, table=None, *, device=None):
    target = resolve_device(device)
    tanner = load_Tanner(BGN=int(BGN), i_LS=int(i_LS), Zc=int(Zc), table=table)
    base = torch.arange(int(Zc), dtype=torch.int64, device=target)[:, None]
    indices, shifts, forward, backward = [], [], [], []
    for check in range(tanner.nC):
        count = int(tanner.numNeighbors[check])
        idx = (
            torch.as_tensor(
                tanner.NeighborIdx[check], dtype=torch.int64, device=target
            )[:count]
            - 1
        )
        shift = torch.as_tensor(
            tanner.NeighborShift[check], dtype=torch.int64, device=target
        )[:count]
        indices.append(idx)
        shifts.append(shift)
        forward.append((base - shift[None, :]) % int(Zc))
        backward.append((base + shift[None, :]) % int(Zc))
    return PreparedLdpcState(
        neighbor_indices=tuple(indices),
        shifts=tuple(shifts),
        roll_forward=tuple(forward),
        roll_backward=tuple(backward),
        n_v_sym=tanner.nV_sym,
        n_v=tanner.nV,
        n_c=tanner.nC,
        lifting_size=int(Zc),
    )


def _normalize_layered_ldpc_iteration_limits(
    maxNumItr_CBs: Any, blocks: int
) -> tuple[int, ...]:
    """Normalize the accepted scalar and per-block iteration-limit representations."""
    if isinstance(maxNumItr_CBs, torch.Tensor):
        raw_iterations = maxNumItr_CBs.detach().cpu().reshape(-1).tolist()
    elif hasattr(maxNumItr_CBs, "reshape"):
        raw_iterations = maxNumItr_CBs.reshape(-1).tolist()
    elif isinstance(maxNumItr_CBs, (list, tuple)):
        raw_iterations = list(maxNumItr_CBs)
    else:
        raw_iterations = [maxNumItr_CBs]
    max_iterations = tuple((int(value) for value in raw_iterations))
    if len(max_iterations) == 1:
        max_iterations = max_iterations * blocks
    return max_iterations


def _decode_layered_ldpc_uniform_batches(
    llr_grid: torch.Tensor,
    prepared: PreparedLdpcState,
    blocks: int,
    n_c: int,
    alpha: float,
    max_iterations: tuple[int, ...],
    estimates: torch.Tensor,
) -> None:
    """Decode bounded groups with the existing eager or fast CUDA-graph backend."""
    batch_size = _ldpc_decode_batch_size(llr_grid, prepared)
    for start in range(0, blocks, batch_size):
        stop = min(start + batch_size, blocks)
        batch_llrs = llr_grid[:, :, start:stop]
        estimate = (
            _msa_layering_batch_cuda_graph(
                llr=batch_llrs,
                n_c=n_c,
                alpha=alpha,
                max_iterations=max_iterations[0],
                state=prepared,
            )
            if active_fidelity_mode() == "fast" and batch_llrs.is_cuda
            else _msa_layering_batch_torch(
                llr=batch_llrs,
                n_c=n_c,
                alpha=alpha,
                max_iterations=max_iterations[0],
                state=prepared,
            )
        )
        estimates[:, :, start:stop] = estimate


def _check_layered_ldpc_crc_torch(
    app: torch.Tensor, llr: torch.Tensor, bgn: int, k_prime: int, crc_name: str
) -> bool:
    """Check systematic tensor hard decisions with the existing block CRC."""
    bits = (app <= 0).to(torch.int16)
    systematic = 22 if bgn == 1 else 10
    code_block = bits[:, :systematic].transpose(0, 1).reshape(-1, 1)
    (_payload, error) = CRC_decode_torch(
        code_block[:k_prime], crc_name, device=llr.device
    )
    passed = error == 0
    return passed


def _check_layered_ldpc_bit_stability_torch(
    app: torch.Tensor,
    history: list[torch.Tensor],
    completed: int,
    consecutive: int,
    passed: bool,
) -> bool:
    """Append tensor sign decisions and test the configured NBF stability window."""
    history.append((app.transpose(0, 1).reshape(-1) <= 0).to(torch.int16))
    if completed >= consecutive:
        total = torch.stack(history[-consecutive:]).sum(dim=0)
        passed = int(torch.remainder(total, consecutive).sum().item()) == 0
    return passed


def _update_layered_ldpc_safeet_stop_torch(
    passed: bool,
    failures: int,
    previous_failure_count: int,
    failure_count: int,
    completed: int,
    bad_threshold: int,
) -> tuple[int, int, bool]:
    """Update the SAFEET failure history and tensor-decoder stop decision."""
    if completed > 1 and failure_count > previous_failure_count:
        failures += 1
    previous_failure_count = failure_count
    passed = passed or failures > bad_threshold
    return (failures, previous_failure_count, passed)


def LDPC_decode_torch(
    LLR: Any,
    nV_parity: int,
    puschTable: Any,
    Zc: int,
    C: int,
    BGN: int,
    i_LS: int,
    K_prime: int,
    CRCstr: str,
    maxNumItr_CBs: Any,
    *,
    device=None,
    prepared: PreparedLdpcState | None = None,
    decoder_options: LdpcDecoderOptions | None = None,
):
    target = (
        LLR.device
        if isinstance(LLR, torch.Tensor) and device is None
        else resolve_device(device)
    )
    llrs = torch.as_tensor(LLR, device=target)
    if not llrs.is_floating_point():
        llrs = llrs.to(torch.float64)
    zc, blocks, bgn = int(Zc), int(C), int(BGN)
    if prepared is None:
        prepared = prepare_ldpc_state(
            BGN=bgn, i_LS=i_LS, Zc=zc, table=puschTable, device=target
        )
    elif prepared.neighbor_indices[0].device != target:
        prepared = prepared.to(target)

    options = decoder_options or prepare_ldpc_decoder_options(puschTable)
    _validate_ldpc_options(options)
    early_term = options.early_term
    if early_term and llrs.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("LDPC early termination requires eager execution")
    early_algorithm = options.early_algorithm
    consecutive = options.consecutive_iterations
    bad_threshold = options.safeet_bad_threshold
    max_iterations = _normalize_layered_ldpc_iteration_limits(maxNumItr_CBs, blocks)

    n_v = prepared.n_v_sym + int(nV_parity)
    n_c = int(nV_parity)
    alpha = _set_LDPC_normalization(n_c, bgn)
    stacked = torch.cat(
        (
            torch.zeros((2 * zc, blocks), dtype=llrs.dtype, device=target),
            llrs[: zc * (n_v - 2)],
        ),
        dim=0,
    )
    llr_grid = stacked.transpose(0, 1).reshape(blocks, n_v, zc).permute(2, 1, 0)
    estimates = torch.zeros((zc, n_v, blocks), dtype=torch.int16, device=target)
    iterations = torch.zeros((blocks, 1), dtype=torch.int64, device=target)
    bad_counts = torch.zeros((blocks, 1), dtype=torch.int64, device=target)
    crc_name = "24B" if blocks > 1 else CRCstr
    if not early_term and len(set(max_iterations)) == 1:
        # The TV/performance default disables early termination and assigns the
        # same iteration limit to every code block.  Decode bounded groups
        # together so each Tanner layer launches once per group instead of once
        # per code block.  The bound keeps four-worker GPU memory predictable
        # for the largest lifting sizes and transport blocks.
        _decode_layered_ldpc_uniform_batches(
            llr_grid=llr_grid,
            prepared=prepared,
            blocks=blocks,
            n_c=n_c,
            alpha=alpha,
            max_iterations=max_iterations,
            estimates=estimates,
        )
        iterations.fill_(max_iterations[0])
    else:
        for block in range(blocks):
            estimate, iteration, bad = _msa_layering_torch(
                llr=llr_grid[:, :, block],
                n_c=n_c,
                alpha=alpha,
                max_iterations=max_iterations[block],
                state=prepared,
                early_term=early_term,
                early_algorithm=early_algorithm,
                consecutive=consecutive,
                bad_threshold=bad_threshold,
                k_prime=int(K_prime),
                bgn=bgn,
                crc_name=crc_name,
            )
            estimates[:, :, block] = estimate
            # ``iteration`` and the non-early-termination ``bad`` value are Python
            # scalars.  Scalar assignment materializes a CPU tensor and invalidates
            # CUDA graph capture; fill_ emits the value directly on the device.
            iterations[block, 0].fill_(iteration)
            if isinstance(bad, torch.Tensor):
                bad_counts[block, 0].copy_(bad.to(torch.int64))
            else:
                bad_counts[block, 0].fill_(bad)
    systematic = 22 if bgn == 1 else 10
    result = (
        estimates[:, :systematic].permute(2, 1, 0).reshape(blocks, -1).transpose(0, 1)
    )
    return result, iterations, bad_counts


def _ldpc_decode_batch_size(llr_grid, state) -> int:
    """Limit temporary layered-decoder storage to roughly 128 MiB."""

    bytes_per_value = int(llr_grid.element_size())
    message_bytes = int(state.lifting_size) * int(state.n_c) * 19 * bytes_per_value
    # The check update holds c2v plus several gathered/sign/minimum tensors.
    estimated_bytes_per_block = max(1, 4 * message_bytes)
    return max(1, min(16, (128 * 1024**2) // estimated_bytes_per_block))


@dataclass
class _LdpcCudaGraphRunner:
    graph: torch.cuda.CUDAGraph
    static_input: torch.Tensor
    static_output: torch.Tensor
    # The cache key uses ``id(state)``.  Keep the state alive as long as its
    # captured graph is cached so Python cannot reuse that identity for a
    # different Tanner topology after the caller's shared cache is released.
    state: PreparedLdpcState

    def run(self, values: torch.Tensor) -> torch.Tensor:
        # Worker affinity may select a nonzero GPU without changing PyTorch's
        # process-wide current device.  Replay in the captured tensor context.
        with torch.cuda.device(values.device):
            self.static_input.copy_(values)
            self.graph.replay()
        return self.static_output


def _msa_layering_batch_cuda_graph(llr, n_c, alpha, max_iterations, state):
    """Replay a fixed-shape fast LDPC batch without per-layer host launches."""

    # CUDA does not permit replaying a child graph while another stream capture
    # is active.  Keep the decoder composable with caller-owned CUDA graphs by
    # letting the outer graph capture the tensor implementation directly.
    if torch.cuda.is_current_stream_capturing():
        return _msa_layering_batch_torch(
            llr=llr, n_c=n_c, alpha=alpha, max_iterations=max_iterations, state=state
        )

    key = (
        str(llr.device),
        str(llr.dtype),
        tuple(llr.shape),
        int(n_c),
        float(alpha),
        int(max_iterations),
        id(state),
    )
    runner = _LDPC_GRAPH_CACHE.get(key)
    if key in _LDPC_GRAPH_FAILURES:
        return _msa_layering_batch_torch(
            llr=llr, n_c=n_c, alpha=alpha, max_iterations=max_iterations, state=state
        )
    resources = active_runtime_resources()
    if resources is not None:
        try:
            runner = resources.get_or_create(
                f"ldpc:decoder-graph:{key!r}",
                lambda: _build_decoder_graph_runner(
                    llr=llr,
                    n_c=n_c,
                    alpha=alpha,
                    max_iterations=max_iterations,
                    state=state,
                ),
                kind="cuda-graph",
                family="ldpc",
                estimated_peak_bytes=(int(llr.numel() * llr.element_size()) * 8),
            )
        except RuntimeError:
            _LDPC_GRAPH_FAILURES.add(key)
            return _msa_layering_batch_torch(
                llr=llr,
                n_c=n_c,
                alpha=alpha,
                max_iterations=max_iterations,
                state=state,
            )
        return runner.run(llr)
    if runner is None:
        try:
            # The scoped runtime can resolve tensors onto GPU N without
            # mutating PyTorch's current device. Capture must explicitly
            # enter N's context or a worker pinned to N>0 can produce an empty
            # graph on the process-default GPU 0.
            runner = _build_decoder_graph_runner(
                llr=llr,
                n_c=n_c,
                alpha=alpha,
                max_iterations=max_iterations,
                state=state,
            )
        except RuntimeError:
            _LDPC_GRAPH_FAILURES.add(key)
            return _msa_layering_batch_torch(
                llr=llr,
                n_c=n_c,
                alpha=alpha,
                max_iterations=max_iterations,
                state=state,
            )
        _LDPC_GRAPH_CACHE[key] = runner
        _LDPC_GRAPH_CACHE.move_to_end(key)
        while len(_LDPC_GRAPH_CACHE) > _LDPC_GRAPH_CACHE_LIMIT:
            _LDPC_GRAPH_CACHE.popitem(last=False)
    else:
        _LDPC_GRAPH_CACHE.move_to_end(key)
    return runner.run(llr)


def _build_decoder_graph_runner(
    llr,
    n_c,
    alpha,
    max_iterations,
    state,
):
    with torch.cuda.device(llr.device):
        static_input = torch.empty_like(llr)
        static_input.copy_(llr)
        resources = active_runtime_resources()
        warmup_stream = (
            resources.get_or_create(
                f"ldpc:warmup-stream:{llr.device}",
                lambda: torch.cuda.Stream(device=llr.device),
                kind="preparation-stream",
                family="ldpc",
            )
            if resources is not None
            else torch.cuda.Stream(device=llr.device)
        )
        warmup_stream.wait_stream(torch.cuda.current_stream(llr.device))
        with torch.cuda.stream(warmup_stream):
            for _ in range(2):
                _msa_layering_batch_torch(
                    llr=static_input,
                    n_c=n_c,
                    alpha=alpha,
                    max_iterations=max_iterations,
                    state=state,
                )
        torch.cuda.current_stream(llr.device).wait_stream(warmup_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            static_output = _msa_layering_batch_torch(
                llr=static_input,
                n_c=n_c,
                alpha=alpha,
                max_iterations=max_iterations,
                state=state,
            )
    return _LdpcCudaGraphRunner(
        graph=graph, static_input=static_input, static_output=static_output, state=state
    )


def _msa_layering_batch_torch(llr, n_c, alpha, max_iterations, state):
    """Layered min-sum decode for a bounded group of independent code blocks."""

    app = llr.clone()
    blocks = int(llr.shape[2])
    c2v = torch.zeros(
        (state.lifting_size, n_c, 19, blocks),
        dtype=llr.dtype,
        device=llr.device,
    )
    neighbor_columns = tuple(
        torch.arange(indices.numel(), device=llr.device)[None, :]
        for indices in state.neighbor_indices[:n_c]
    )
    neighbor_numbers = tuple(columns[:, :, None] for columns in neighbor_columns)
    fast_minima = active_fidelity_mode() == "fast"
    for _iteration in range(max_iterations):
        for check in range(n_c):
            indices = state.neighbor_indices[check]
            count = int(indices.numel())
            columns = neighbor_columns[check]
            values = app.index_select(1, indices) - alpha * c2v[:, check, :count, :]
            rolled = values[state.roll_backward[check], columns]
            magnitudes = torch.abs(rolled)
            signs = torch.where(
                rolled < 0, -torch.ones_like(rolled), torch.ones_like(rolled)
            )
            if fast_minima:
                minima, minima_indices = torch.topk(
                    magnitudes, 2, dim=1, largest=False, sorted=True
                )
                minimum = minima[:, 0, :]
                second = minima[:, 1, :]
                minimum_index = minima_indices[:, 0, :]
            else:
                minimum, minimum_index = torch.min(magnitudes, dim=1)
                masked = magnitudes.clone()
                masked.scatter_(1, minimum_index[:, None, :], torch.inf)
                second = torch.min(masked, dim=1).values
            sign_product = torch.prod(signs, dim=1)
            out_magnitude = torch.where(
                minimum_index[:, None, :] == neighbor_numbers[check],
                second[:, None, :],
                minimum[:, None, :],
            )
            messages = out_magnitude * sign_product[:, None, :] * signs
            updated = messages[state.roll_forward[check], columns]
            c2v[:, check, :count, :] = updated
            variable_messages = magnitudes * signs
            app[:, indices, :] = (
                variable_messages[state.roll_forward[check], columns] + alpha * updated
            )
    return (app <= 0).to(torch.int16)


def _msa_layering_torch(
    llr,
    n_c,
    alpha,
    max_iterations,
    state,
    early_term,
    early_algorithm,
    consecutive,
    bad_threshold,
    k_prime,
    bgn,
    crc_name,
):
    app = llr.clone()
    c2v = torch.zeros((state.lifting_size, n_c, 19), dtype=llr.dtype, device=llr.device)
    history: list[torch.Tensor] = []
    failures = 0
    previous_failure_count = 0
    completed = 0
    for iteration in range(max_iterations):
        completed = iteration + 1
        for check in range(n_c):
            indices = state.neighbor_indices[check]
            count = indices.numel()
            values = app.index_select(1, indices) - alpha * c2v[:, check, :count]
            columns = torch.arange(count, device=llr.device)[None, :]
            rolled = values[state.roll_backward[check], columns]
            magnitudes = torch.abs(rolled)
            signs = torch.where(
                rolled < 0, -torch.ones_like(rolled), torch.ones_like(rolled)
            )
            minimum, minimum_index = torch.min(magnitudes, dim=1)
            masked = magnitudes.clone()
            masked.scatter_(1, minimum_index[:, None], torch.inf)
            second = torch.min(masked, dim=1).values
            sign_product = torch.prod(signs, dim=1)
            neighbor_numbers = torch.arange(count, device=llr.device)[None, :]
            out_magnitude = torch.where(
                minimum_index[:, None] == neighbor_numbers,
                second[:, None],
                minimum[:, None],
            )
            messages = out_magnitude * sign_product[:, None] * signs
            updated = messages[state.roll_forward[check], columns]
            c2v[:, check, :count] = updated
            variable_messages = magnitudes * signs
            app[:, indices] = (
                variable_messages[state.roll_forward[check], columns] + alpha * updated
            )

        if early_term:
            passed = False
            failure_count = 0
            if early_algorithm == "PCE":
                passed, failure_count = _syndrome_check_torch(app, n_c, state)
            elif early_algorithm == "CRC":
                passed = _check_layered_ldpc_crc_torch(
                    app=app, llr=llr, bgn=bgn, k_prime=k_prime, crc_name=crc_name
                )
            elif early_algorithm == "NBF":
                passed = _check_layered_ldpc_bit_stability_torch(
                    app=app,
                    history=history,
                    completed=completed,
                    consecutive=consecutive,
                    passed=passed,
                )
            elif early_algorithm == "CPCE":
                passed, failure_count = _syndrome_check_torch(app, min(4, n_c), state)
            elif early_algorithm == "SAFEET":
                passed, failure_count = _syndrome_check_torch(app, min(4, n_c), state)
                (failures, previous_failure_count, passed) = (
                    _update_layered_ldpc_safeet_stop_torch(
                        passed=passed,
                        failures=failures,
                        previous_failure_count=previous_failure_count,
                        failure_count=failure_count,
                        completed=completed,
                        bad_threshold=bad_threshold,
                    )
                )
            else:
                raise ValueError("Undefined LDPC early termination algorithm!")
            if passed:
                break
    return (app <= 0).to(torch.int16), completed, failures


def _syndrome_check_torch(app, n_c, state):
    hard = (app <= 0).to(torch.int16)
    failures = torch.zeros((), dtype=torch.int64, device=app.device)
    rows = torch.arange(state.lifting_size, device=app.device)[:, None]
    for check in range(n_c):
        indices = state.neighbor_indices[check]
        values = hard.index_select(1, indices)
        shifted_rows = (rows + state.shifts[check][None, :]) % state.lifting_size
        syndrome = torch.remainder(values.gather(0, shifted_rows).sum(dim=1), 2)
        failures = failures + syndrome.sum()
    count = int(failures.item())
    return count == 0, count


def _set_LDPC_normalization(nV_parity: int, BGN: int) -> float:
    g_min_sum_norm_BG1_Z384 = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.79,
        0.77,
        0.75,
        0.73,
        0.75,
        0.70,
        0.67,
        0.68,
        0.67,
        0.67,
        0.68,
        0.66,
        0.65,
        0.66,
        0.64,
        0.65,
        0.65,
        0.65,
        0.65,
        0.66,
        0.66,
        0.66,
        0.66,
        0.66,
        0.66,
        0.67,
        0.66,
        0.65,
        0.64,
        0.63,
        0.63,
        0.63,
        0.63,
        0.63,
        0.62,
        0.63,
        0.63,
        0.64,
        0.63,
        0.63,
        0.63,
        0.62,
        0.63,
    ]

    g_min_sum_norm_BG2_Z384 = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.86,
        0.84,
        0.80,
        0.77,
        0.75,
        0.75,
        0.74,
        0.74,
        0.74,
        0.73,
        0.73,
        0.73,
        0.73,
        0.72,
        0.70,
        0.71,
        0.71,
        0.71,
        0.71,
        0.70,
        0.69,
        0.70,
        0.70,
        0.70,
        0.70,
        0.70,
        0.70,
        0.70,
        0.70,
        0.68,
        0.67,
        0.67,
        0.68,
        0.69,
        0.69,
        0.69,
        0.69,
        0.69,
        0.69,
    ]

    if BGN == 1:
        return g_min_sum_norm_BG1_Z384[nV_parity]
    if BGN == 2:
        return g_min_sum_norm_BG2_Z384[nV_parity]
    raise ValueError("unsupported BGN. Most be 1 or 2")


def _check_layered_ldpc_crc(
    APP: Any, Zc: int, BGN: int, K_prime: int, CRCstr: str, puschTable: Any
) -> int:
    """Check the systematic hard decisions with the existing code-block CRC."""
    np = _import_numpy()
    tmp_Cbs_est = np.zeros_like(APP, dtype=np.int16)
    tmp_Cbs_est[APP > 0] = 0
    tmp_Cbs_est[APP <= 0] = 1
    if BGN == 1:
        Cbs_est = tmp_Cbs_est[:, :22].reshape(22 * Zc, 1, order="F")
    else:
        Cbs_est = tmp_Cbs_est[:, :10].reshape(10 * Zc, 1, order="F")
    (_x, cbErr) = CRC_decode(Cbs_est[:K_prime], CRCstr, puschTable)
    p = int(not cbErr)
    return p


def _check_layered_ldpc_bit_stability(
    APP: Any, APP_history: Any, itr0: int, itr: int, LDPCpar: Any
) -> int:
    """Record sign decisions and test the configured NBF stability window."""
    np = _import_numpy()
    assert APP_history is not None
    APP_history[:, itr0] = (APP.reshape(-1, order="F") <= 0).astype(np.int16)
    p = 0
    if itr >= int(LDPCpar.NBF_num_consecutive_itr):
        tmp = np.sum(
            APP_history[:, itr - int(LDPCpar.NBF_num_consecutive_itr) : itr], axis=1
        )
        if np.sum(np.mod(tmp, int(LDPCpar.NBF_num_consecutive_itr))) == 0:
            p = 1
    return p


def _update_layered_ldpc_safeet_stop(
    p: int, badItrCnt: int, nPceFail: Any, itr0: int, itr: int, LDPCpar: Any
) -> tuple[int, int]:
    """Update the increasing-syndrome counter and existing SAFEET stop decision."""
    if itr > 1 and nPceFail[itr0] > nPceFail[itr0 - 1]:
        badItrCnt = badItrCnt + 1
    p = int(p or badItrCnt > int(LDPCpar.SAFEET_badItrThres))
    return (p, badItrCnt)


def _prepare_numpy_ldpc_roll_indices(
    nC: int, Zc: int, TannerPar: Any
) -> tuple[list[Any], list[Any], list[Any]]:
    """Prepare per-check neighbor columns and forward/backward lifting indices."""
    np = _import_numpy()
    neighbor_indices = []
    roll_forward = []
    roll_backward = []
    base_rows = np.arange(Zc, dtype=np.int64)[:, None]
    for check in range(nC):
        count = int(TannerPar.numNeighbors[check])
        indices = np.asarray(TannerPar.NeighborIdx[check], dtype=np.int64)[:count] - 1
        shifts = np.asarray(TannerPar.NeighborShift[check], dtype=np.int64)[:count]
        neighbor_indices.append(indices)
        roll_forward.append((base_rows - shifts[None, :]) % Zc)
        roll_backward.append((base_rows + shifts[None, :]) % Zc)
    return (neighbor_indices, roll_forward, roll_backward)


def _MSA_layering(LLR: Any, nC: int, Zc: int, LDPCpar: Any, TannerPar: Any):
    np = _import_numpy()
    maxItr = int(LDPCpar.maxItr)
    alpha = float(LDPCpar.alpha)
    earlyTerm = int(LDPCpar.earlyTerm)
    earlyTermAlg = LDPCpar.earlyTermAlg
    numCWs = int(LDPCpar.numCWs)
    K_prime = int(LDPCpar.K_prime)
    puschTable = LDPCpar.puschTable
    BGN = int(LDPCpar.BGN)
    if numCWs > 1:
        CRCstr = "24B"
    else:
        CRCstr = LDPCpar.CRCstr
    LLR_len = LLR.size
    APP_history = (
        np.zeros((LLR_len, maxItr), dtype=np.int16)
        if earlyTerm and earlyTermAlg == "NBF"
        else None
    )
    APP = np.asarray(LLR, dtype=np.float64).copy()
    C2V = np.zeros((Zc, nC, 19), dtype=np.float64)
    (neighbor_indices, roll_forward, roll_backward) = _prepare_numpy_ldpc_roll_indices(
        nC, Zc, TannerPar
    )
    nPceFail = np.zeros(maxItr, dtype=np.int64)
    badItrCnt = 0
    itr = 0
    for itr0 in range(maxItr):
        itr = itr0 + 1
        for c in range(nC):
            indices = neighbor_indices[c]
            V2C = _compute_V2C(
                c=c,
                APP=APP,
                C2V=C2V,
                alpha=alpha,
                NeighborIdx=indices,
                roll_rows=roll_backward[c],
            )
            cC2V = _compute_cC2V(V2C)
            C2V = _update_C2V(
                c=c, cC2V=cC2V, C2V=C2V, V2C=V2C, roll_rows=roll_forward[c]
            )
            APP = _update_APP(
                c=c,
                APP=APP,
                C2V=C2V,
                V2C=V2C,
                alpha=alpha,
                NeighborIdx=indices,
                roll_rows=roll_forward[c],
            )
        if earlyTerm:
            if earlyTermAlg == "PCE":
                (p, _nFail) = _syndrome_check(
                    APP=APP, nC=nC, Zc=Zc, TannerPar=TannerPar
                )
            elif earlyTermAlg == "CRC":
                p = _check_layered_ldpc_crc(
                    APP=APP,
                    Zc=Zc,
                    BGN=BGN,
                    K_prime=K_prime,
                    CRCstr=CRCstr,
                    puschTable=puschTable,
                )
            elif earlyTermAlg == "NBF":
                p = _check_layered_ldpc_bit_stability(
                    APP=APP,
                    APP_history=APP_history,
                    itr0=itr0,
                    itr=itr,
                    LDPCpar=LDPCpar,
                )
            elif earlyTermAlg == "CPCE":
                (p, _nFail) = _syndrome_check(
                    APP=APP, nC=min(4, nC), Zc=Zc, TannerPar=TannerPar
                )
            elif earlyTermAlg == "SAFEET":
                (p, nPceFail[itr0]) = _syndrome_check(
                    APP=APP, nC=min(4, nC), Zc=Zc, TannerPar=TannerPar
                )
                (p, badItrCnt) = _update_layered_ldpc_safeet_stop(
                    p=p,
                    badItrCnt=badItrCnt,
                    nPceFail=nPceFail,
                    itr0=itr0,
                    itr=itr,
                    LDPCpar=LDPCpar,
                )
            else:
                raise ValueError("Undefined LDPC early termination algorithm!")
            if p == 1:
                break
    TbCbs_est = np.zeros_like(APP, dtype=np.int16)
    TbCbs_est[APP > 0] = 0
    TbCbs_est[APP <= 0] = 1
    return (TbCbs_est, itr, badItrCnt)


def _compute_V2C(
    c: int, APP: Any, C2V: Any, alpha: float, NeighborIdx: Any, roll_rows: Any
):
    np = _import_numpy()
    numNeighbors = len(NeighborIdx)
    values = APP[:, NeighborIdx] - alpha * C2V[:, c, :numNeighbors]
    v2c = _gather_rolled_columns(values, roll_rows)
    V2C = np.empty((values.shape[0], numNeighbors, 2), dtype=np.float64)
    V2C[:, :, 0] = np.abs(v2c)
    V2C[:, :, 1] = np.where(v2c < 0, -1.0, 1.0)
    return V2C


def _compute_cC2V(V2C: Any):
    np = _import_numpy()
    Zc, nNeighbors, _ = V2C.shape
    cC2V = np.zeros((4, Zc), dtype=np.float64)
    V2C1 = V2C[:, :nNeighbors, 0].T.copy()
    V2C2 = V2C[:, :nNeighbors, 1].T
    min1_idx = np.argmin(V2C1, axis=0)
    min1 = V2C1[min1_idx, np.arange(Zc)]
    V2C1[min1_idx, np.arange(Zc)] = np.inf
    min2 = np.min(V2C1, axis=0)
    sgnPrb = np.prod(V2C2, axis=0)
    cC2V[0, :] = min1
    cC2V[1, :] = min2
    cC2V[2, :] = sgnPrb
    cC2V[3, :] = min1_idx + 1
    return cC2V.T


def _update_C2V(c: int, cC2V: Any, C2V: Any, V2C: Any, roll_rows: Any):
    np = _import_numpy()
    nNeighbors = V2C.shape[1]

    neighbor_numbers = np.arange(1, nNeighbors + 1, dtype=np.int64)
    c2v_abs = np.where(
        cC2V[:, 3, None] == neighbor_numbers[None, :],
        cC2V[:, 1, None],
        cC2V[:, 0, None],
    )
    c2v_sgn = cC2V[:, 2, None] * V2C[:, :nNeighbors, 1]
    C2V[:, c, :nNeighbors] = _gather_rolled_columns(
        c2v_abs * c2v_sgn,
        roll_rows,
    )
    return C2V


def _update_APP(
    c: int, APP: Any, C2V: Any, V2C: Any, alpha: float, NeighborIdx: Any, roll_rows: Any
):
    numNeighbors = len(NeighborIdx)
    messages = V2C[:, :numNeighbors, 0] * V2C[:, :numNeighbors, 1]
    APP[:, NeighborIdx] = (
        _gather_rolled_columns(
            messages,
            roll_rows,
        )
        + alpha * C2V[:, c, :numNeighbors]
    )
    return APP


def _gather_rolled_columns(values: Any, rows: Any):
    """Apply precomputed independent column rolls without Python loops."""

    np = _import_numpy()
    values = np.asarray(values)
    columns = np.arange(values.shape[1], dtype=np.int64)[None, :]
    return values[rows, columns]


def _syndrome_check(APP: Any, nC: int, Zc: int, TannerPar: Any):
    np = _import_numpy()
    x_est = np.zeros_like(APP, dtype=np.int16)
    x_est[APP <= 0] = 1

    Chk = np.zeros((Zc, nC), dtype=np.int16)
    for i in range(nC):
        Chk[:, i] = compute_check(i=i + 1, Zc=Zc, cb=x_est, TannerPar=TannerPar)
    Chk = np.mod(Chk, 2)
    nFail = int(np.sum(Chk.reshape(-1, order="F")))
    passed = int(nFail == 0)
    return passed, nFail


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install numpy to run native PUSCH LDPC decode") from exc
    return np


__all__ = [
    "LDPC_decode",
    "LDPC_decode_torch",
    "LdpcDecoderOptions",
    "PreparedLdpcState",
    "prepare_ldpc_decoder_options",
    "prepare_ldpc_state",
]
