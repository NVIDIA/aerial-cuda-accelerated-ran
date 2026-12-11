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


"""The FAPI maximum must describe the authored native decoder budget."""

import h5py
import pytest
import torch

from aerial_lls.artifacts.pusch_fapi import write_pusch_fapi_core
from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.pusch.workflow import PuschCasePlan
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.runtime.numerical_policy import RuntimeConfig


@pytest.mark.parametrize("enabled", [False, True])
def test_nondefault_fixed_ldpc_budget_is_serialized(tmp_path, enabled):
    manifest = gentv_manifest(7208)
    manifest["configuration"]["simulation"]["alg"].update(
        LDPC_DMI_method=0,
        LDPC_maxItr=3,
        LDPC_enableEarlyTerm=int(enabled),
        LDPC_earlyTermAlg="PCE",
    )
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    policy = ExecutionPolicy(device="cpu", precision="fp64", mode="eager")
    with RuntimeConfig.create(device="cpu", backend="prepared").activated():
        plan = PuschCasePlan(config, policy)
        try:
            result = plan.run(None)
            path = write_pusch_fapi_core(tmp_path / "fapi.h5", config, result)
            iterations = result.receiver.trace["ldpc_iterations"]
            assert torch.all((iterations >= 1) & (iterations <= 3))
            if not enabled:
                assert torch.all(iterations == 3)
        finally:
            plan.close()
    with h5py.File(path) as artifact:
        assert artifact["Alg_Config"][0]["LDPC_maxItr"] == 3
        assert artifact["Alg_Config"][0]["LDPC_enableEarlyTerm"] == enabled
