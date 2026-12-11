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

"""Batched MMSE-IRC post-combining SINR kernel.

``h`` has shape ``(P, num_rx, num_streams)``, ``r`` has shape
``(P, num_rx, num_rx)``, and the linear-SINR output is ``(P, num_streams)``.
Native complex solves avoid expanding each matrix to a ``2N x 2N`` real system.
"""

from __future__ import annotations

import torch

__all__ = ["mmse_irc"]


_SMALL_COV = 8


def _mmse_irc_torch(h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Run batched MMSE-IRC at a stable solve precision.

    Small ``complex64`` covariance matrices are promoted to ``complex128`` to
    avoid false singularities. Covariances supplied in complex128 stay in that
    precision even when the effective channel uses complex64.
    """
    num_streams = h.shape[-1]
    out_dtype = h.dtype
    solve_dtype = (
        torch.complex128
        if out_dtype == torch.complex64
        and (r.shape[-1] <= _SMALL_COV or r.dtype == torch.complex128)
        else out_dtype
    )
    h_s = h.to(solve_dtype)
    r_s = r.to(solve_dtype)
    ir = torch.linalg.inv(r_s)
    hrh = h_s.conj().transpose(-2, -1) @ ir @ h_s
    eye = torch.eye(num_streams, dtype=hrh.dtype, device=hrh.device)
    ihrh = torch.linalg.inv(hrh + eye)
    diag = ihrh.diagonal(dim1=-2, dim2=-1)  # (P, num_streams)
    sinr = 1.0 / diag.real - 1.0
    return sinr.to(torch.float32 if out_dtype == torch.complex64 else torch.float64)


def mmse_irc(h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Per-stream MMSE-IRC post-combining SINR (linear), batched over the stacked matrices.

    Args:
        h: ``(P, num_rx, num_streams)`` complex effective (beamformed) channel.
        r: ``(P, num_rx, num_rx)`` complex interference+noise covariance.
            A complex128 covariance retains its precision when ``h`` is complex64.

    Returns:
        ``(P, num_streams)`` real linear post-processing SINR.
    """
    return _mmse_irc_torch(h, r)
