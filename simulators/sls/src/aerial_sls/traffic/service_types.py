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

"""Value types for recorded service outcomes and explanations."""

from typing import Literal

type TransmissionOutcome = Literal["pending", "retry", "ack", "drop"]
type QueueWaitReason = Literal[
    "not_eligible",
    "candidate_limit",
    "deferred_harq",
    "harq_process_unavailable",
    "no_supported_rank_estimate",
    "no_supported_su_range",
    "no_usable_final_tb",
    "no_accepted_allocation",
]
type RetryDeferralReason = Literal[
    "invalid_retry_layout_or_estimate",
    "resource_or_layer_constraints",
    "offered_retry_limit",
    "not_scheduled",
]
type PendingState = Literal["retry_not_yet_due", "retry_due", "awaiting_retry_date"]
type QueuedState = Literal["at_queue_head", "waiting_behind_queued_payload"]
