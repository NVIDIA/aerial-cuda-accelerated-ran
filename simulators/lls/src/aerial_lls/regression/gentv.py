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

"""Public GenTV lifecycle facade.

The implementation is channel-neutral and lives in :mod:`aerial_lls.runtime.gentv`
so numerical slot packages can use workflow adapters without importing the
regression layer.
"""

from aerial_lls.runtime.gentv import (
    CatalogGentvExecutionSource as CatalogGentvExecutionSource,
)
from aerial_lls.runtime.gentv import (
    DeferredComplianceResult as DeferredComplianceResult,
)
from aerial_lls.runtime.gentv import GentvAcceptedCase as GentvAcceptedCase
from aerial_lls.runtime.gentv import GentvCampaignOutcome as GentvCampaignOutcome
from aerial_lls.runtime.gentv import GentvCaseContract as GentvCaseContract
from aerial_lls.runtime.gentv import GentvCaseMetrics as GentvCaseMetrics
from aerial_lls.runtime.gentv import GentvCaseOutcome as GentvCaseOutcome
from aerial_lls.runtime.gentv import (
    GentvCatalogCaseContract as GentvCatalogCaseContract,
)
from aerial_lls.runtime.gentv import GentvExecutionSource as GentvExecutionSource
from aerial_lls.runtime.gentv import GentvLifecycleObserver as GentvLifecycleObserver
from aerial_lls.runtime.gentv import (
    GentvObservationPipeline as GentvObservationPipeline,
)
from aerial_lls.runtime.gentv import GentvObservationResult as GentvObservationResult
from aerial_lls.runtime.gentv import GentvObserverRole as GentvObserverRole
from aerial_lls.runtime.gentv import GentvOutcomeReceipt as GentvOutcomeReceipt
from aerial_lls.runtime.gentv import GentvWorkflowExecution as GentvWorkflowExecution
from aerial_lls.runtime.gentv import (
    WorkflowGentvExecutionSource as WorkflowGentvExecutionSource,
)
from aerial_lls.runtime.gentv import __all__ as __all__
from aerial_lls.runtime.gentv import aggregate_gentv_counts as aggregate_gentv_counts
from aerial_lls.runtime.gentv import (
    aggregate_mixed_gentv_counts as aggregate_mixed_gentv_counts,
)
from aerial_lls.runtime.gentv import artifact_metrics as artifact_metrics
from aerial_lls.runtime.gentv import (
    catalog_projection_adapter as catalog_projection_adapter,
)
from aerial_lls.runtime.gentv import compliance_metrics as compliance_metrics
from aerial_lls.runtime.gentv import defer_gentv_observation as defer_gentv_observation
from aerial_lls.runtime.gentv import detection_metrics as detection_metrics
from aerial_lls.runtime.gentv import (
    emit_projected_artifacts as emit_projected_artifacts,
)
from aerial_lls.runtime.gentv import execute_gentv_case as execute_gentv_case
from aerial_lls.runtime.gentv import execute_gentv_source as execute_gentv_source
from aerial_lls.runtime.gentv import (
    gentv_compliance_projection as gentv_compliance_projection,
)
from aerial_lls.runtime.gentv import (
    gentv_disposition_projection as gentv_disposition_projection,
)
from aerial_lls.runtime.gentv import gentv_host_projection as gentv_host_projection
from aerial_lls.runtime.gentv import (
    gentv_summary_projection as gentv_summary_projection,
)
from aerial_lls.runtime.gentv import lifecycle_observer as lifecycle_observer
from aerial_lls.runtime.gentv import (
    workflow_projection_adapter as workflow_projection_adapter,
)
