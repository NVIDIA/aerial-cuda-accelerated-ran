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

"""Shared checks connect packet accounting to live HARQ processes and receiver totals."""

from __future__ import annotations

from aerial_sls.harq.transmission import transmission_identity
from aerial_sls.sim import DownlinkSlotRuntime
from aerial_sls.traffic.payload import FilePayloadState, PayloadBalance


def _assert_payload_balance(runtime: DownlinkSlotRuntime, arrived_bits: float) -> PayloadBalance:
    """Compare queue accounting with offered bits, live TB payload, and reception totals."""
    link = runtime.link
    owner = link.traffic.payload_state
    assert isinstance(owner, FilePayloadState)
    balance = owner.balance()
    pending_bits = sum(
        owner.payload_for(transmission_identity(link.harq, ue, process)).payload_bits
        for ue, process in link.harq.process_occupied.nonzero().tolist()
    )
    assert balance.arrived_bits == arrived_bits
    assert balance.in_flight_bits == pending_bits
    assert balance.arrived_bits == (
        balance.queued_bits + pending_bits + balance.delivered_bits + balance.discarded_bits
    )
    assert runtime.user_tbs.sum() == balance.delivered_bits
    return balance
