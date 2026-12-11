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

"""Regression-owned ULMIX artifact and disposition recipe."""

from __future__ import annotations

from pathlib import Path

from aerial_lls.artifacts.config_yaml import write_config_document
from aerial_lls.artifacts.ulmix import (
    ulmix_artifact_inventory,
    write_ulmix_artifacts,
)
from aerial_lls.catalogs.mixed_uplink.naming import ulmix_configuration_path
from aerial_lls.runtime import ResolvedGentvConfiguration
from aerial_lls.runtime.gentv import (
    GentvObserverRole,
    artifact_metrics,
    detection_metrics,
    emit_projected_artifacts,
    gentv_disposition_projection,
    lifecycle_observer,
    workflow_projection_adapter,
)


def complete_ulmix_case(accepted_case, result, config, output_root: Path):
    """Materialize one already-accepted ULMIX result exactly once."""

    if config.configuration_provenance is None:
        raise ValueError("catalog ULMIX configuration has no authored provenance")
    materialization = ResolvedGentvConfiguration(
        config, config.configuration_provenance
    )
    inventory = ulmix_artifact_inventory(output_root, result)
    observers = (
        lifecycle_observer(
            "artifacts",
            GentvObserverRole.ARTIFACT,
            emit_projected_artifacts,
            project_metrics=lambda _value: artifact_metrics(
                cuphy=int(result.config.emit_cuphy),
                fapi=int(result.config.emit_fapi),
            ),
        ),
        lifecycle_observer(
            "detection",
            GentvObserverRole.DISPOSITION,
            lambda value: bool(gentv_disposition_projection(value)),
            project_metrics=detection_metrics,
        ),
    )
    return accepted_case.complete(
        observers,
        host_snapshot_factory=workflow_projection_adapter(
            case_id=int(result.case_id),
            resolved=materialization,
            inventory=inventory,
            include_artifacts=True,
            renderer=lambda _execution, accepted: (
                write_config_document(
                    ulmix_configuration_path(output_root, accepted.case_id),
                    accepted.config.yaml_configuration,
                )
                if accepted.config.yaml_configuration is not None
                else None,
                write_ulmix_artifacts(output_root, accepted),
            ),
            disposition_projector=lambda _execution, accepted: bool(accepted.passed),
            summary_projector=lambda _execution, accepted: (
                int(accepted.case_id),
                bool(accepted.passed),
                bool(accepted.config.emit_cuphy),
                bool(accepted.config.emit_fapi),
            ),
        ),
    )


__all__ = ["complete_ulmix_case"]
