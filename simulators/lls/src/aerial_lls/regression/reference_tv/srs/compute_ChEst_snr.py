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

"""Compute standalone SRS channel-estimate SNR."""

import numpy as np


def compute_ChEst_snr(channel, estimate) -> float:
    n_prb = np.asarray(channel).shape[2] // 12
    frequency = np.arange(12, n_prb * 12, 24)
    truth = np.asarray(channel).transpose(2, 1, 0, 3)[frequency, :, :, :]
    signal = np.abs(truth) ** 2
    error = np.abs(truth - np.asarray(estimate)) ** 2
    result = 10 * np.log10(np.mean(signal) / np.mean(error))
    print(f"ChEst_snr = {result:.6g}")
    return float(result)


__all__ = ["compute_ChEst_snr"]
