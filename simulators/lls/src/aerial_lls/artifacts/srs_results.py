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

"""Select accepted or strict-reference SRS products for serialization."""

from __future__ import annotations

from typing import Any


def srs_artifact_outputs(
    result: Any,
    *,
    ulmix_case_id: int | None = None,
    force_accepted: bool = False,
) -> tuple[object, ...]:
    """Select accepted products without entering numerical processing."""

    del ulmix_case_id
    if force_accepted or result.artifact_cuphy_outputs is None:
        return result.cuphy_outputs
    return result.artifact_cuphy_outputs


__all__ = ["srs_artifact_outputs"]
