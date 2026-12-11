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


"""Runtime weight export: deploy bundle -> ``params.bin``, ``params.idx``, ``hc_numerics.json`` (docs/EXPORT.md)."""
from quant.bundle import DeployBundle, load_bundle, write_bundle
from quant.calibrate import CalibrationBatch, CalibrationConfig, CalibrationResult, calibrate_network
from quant.chain import QuantizedChain
from quant.fold import folded_parameters
from quant.params import runtime_params
from quant.writer import export_runtime_weights, hc_numerics, write_params

__all__ = [
    "CalibrationBatch", "CalibrationConfig", "CalibrationResult", "DeployBundle", "QuantizedChain", "calibrate_network",
    "folded_parameters", "load_bundle", "write_bundle", "runtime_params", "export_runtime_weights", "hc_numerics",
    "write_params",
]
