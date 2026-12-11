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

from __future__ import annotations

import torch

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.pusch.pusch_frontend_torch import (
    _mmse_main_torch,
    _mmse_prg_batch_torch,
)


def test_small_prg_mmse_batch_matches_independent_filters() -> None:
    generator = torch.Generator().manual_seed(17)
    h_ls = torch.complex(
        torch.randn((72, 1, 2), generator=generator),
        torch.randn((72, 1, 2), generator=generator),
    )
    weights = torch.complex(
        torch.randn((25, 12), generator=generator),
        torch.randn((25, 12), generator=generator),
    )
    table = struct(
        W1=weights[:13, :6],
        W2=weights,
        W3=torch.zeros((37, 18), dtype=torch.complex64),
        shiftSeq4=torch.ones(24, dtype=torch.complex64),
        unShiftSeq4=torch.ones(49, dtype=torch.complex64),
    )
    expected = torch.zeros((2, 1, 72), dtype=torch.complex64)
    for start_prb in (1, 3, 5):
        expected += _mmse_main_torch(
            h_ls=h_ls,
            table=table,
            nl=1,
            port_idx=(1,),
            n_prb=2,
            start_prb=start_prb,
            cdm_groups=2,
        )

    actual = _mmse_prg_batch_torch(
        h_ls=h_ls,
        table=table,
        nl=1,
        port_idx=(1,),
        prb_counts=(2, 2, 2),
        start_prb=1,
        cdm_groups=2,
    )

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=3e-6)
