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


"""Stopping checks must inspect the same hard decisions returned to callers."""

from __future__ import annotations

import pytest
import torch

from aerial_lls.fec.ldpc.decoder import (
    _check_layered_ldpc_bit_stability_torch,
    _msa_layering_torch,
    prepare_ldpc_state,
)


@pytest.mark.parametrize("base_graph,checks", [(1, 46), (2, 42)])
def test_zero_llrs_do_not_pass_full_syndrome_with_returned_one_ties(
    base_graph: int, checks: int
) -> None:
    # Full BG1/BG2 have odd-degree checks. All-one decisions violate those
    # checks; four-check BG2 probes miss this because its first four degrees are even.
    zc = 2
    systematic = 22 if base_graph == 1 else 10
    state = prepare_ldpc_state(base_graph, 1, zc, device="cpu")
    llrs = torch.zeros((zc, systematic + checks), dtype=torch.float64)
    budget = 3
    selected, iterations, _ = _msa_layering_torch(
        llrs,
        checks,
        0.75,
        budget,
        state,
        1,
        "PCE",
        2,
        2,
        systematic * zc,
        base_graph,
        "16",
    )
    fixed, fixed_iterations, _ = _msa_layering_torch(
        llrs,
        checks,
        0.75,
        budget,
        state,
        0,
        "PCE",
        2,
        2,
        systematic * zc,
        base_graph,
        "16",
    )
    # Independently gather returned bits through the lifting permutation,
    # rather than call the syndrome helper whose tie handling is under test.
    syndrome = torch.stack(
        [
            selected[(torch.arange(zc)[:, None] + shifts[None, :]) % zc, indices]
            .sum(dim=1)
            .remainder(2)
            for indices, shifts in zip(
                state.neighbor_indices, state.shifts, strict=True
            )
        ]
    )
    assert torch.any(syndrome != 0)
    assert torch.all(selected == 1)  # Preserve the established <= 0 return rule.
    assert torch.equal(selected, fixed)
    assert fixed_iterations == budget
    assert iterations == budget  # Invalid parity cannot claim early convergence.


def test_nbf_zero_to_positive_transition_changes_returned_decision() -> None:
    history = []
    assert not _check_layered_ldpc_bit_stability_torch(
        torch.zeros((1, 1)), history, 1, 2, False
    )
    # Returned hard bits change from one (tie) to zero (positive); not stable.
    assert not _check_layered_ldpc_bit_stability_torch(
        torch.ones((1, 1)), history, 2, 2, False
    )


@pytest.mark.parametrize("base_graph,checks", [(1, 46), (2, 42)])
def test_numpy_syndrome_uses_returned_one_ties(base_graph: int, checks: int) -> None:
    import numpy as np

    from aerial_lls.fec.ldpc.decoder import _syndrome_check
    from aerial_lls.fec.ldpc.tables import load_Tanner

    systematic = 22 if base_graph == 1 else 10
    graph = load_Tanner(BGN=base_graph, i_LS=1, Zc=2)
    passed, failures = _syndrome_check(
        np.zeros((2, systematic + checks)), checks, 2, graph
    )
    # The returned all-one codeword violates odd-degree full-graph checks.
    assert not passed
    assert failures > 0
