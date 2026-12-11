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

"""Authored ULMIX configuration filename policy."""

from __future__ import annotations

from pathlib import Path


def ulmix_configuration_path(root: Path, case_id: int) -> Path:
    """Use the donor's direct-case or mixed-case YAML name."""

    name = (
        f"Cfg_{case_id:04d}.yaml" if case_id < 1000 else f"Cfg_ULMIX_{case_id:04d}.yaml"
    )
    return root / name


__all__ = ["ulmix_configuration_path"]
