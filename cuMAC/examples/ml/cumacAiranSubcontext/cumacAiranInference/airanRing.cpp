/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "airanRing.h"

#include <algorithm>
#include <cstring>
#include <new>

#include "airanUtil.h"

namespace cumac_ml::airan {

namespace {

[[nodiscard]] uint64_t alignedBytes(uint64_t bytes) noexcept
{
    return (bytes + 7U) / 8U * 8U;
}

/// Begins the lifetime of the ABI records of an entry's metadata blocks and result cache, so the typed views refer to
/// live objects; the byte layout stays the arena's.
void constructRecords(RingEntry& entry, uint32_t rowCapacity, std::size_t numInputs) noexcept
{
    const uint64_t m0   = entry.io.metadata.offsetBytes;
    const auto     meta = [m0](uint8_t* block, const Span& span) { return block + (span.offsetBytes - m0); };
    entry.hostHeader    = new (meta(entry.hostMetadata, entry.io.header)) SlotHeader{};
    entry.hostRows      = new (meta(entry.hostMetadata, entry.io.rows)) RowRecord[rowCapacity]{};
    entry.hostTensors   = new (meta(entry.hostMetadata, entry.io.tensors)) TensorView[numInputs]{};
    entry.frozenHeader  = new (meta(entry.frozenMetadata, entry.io.header)) SlotHeader{};
    entry.frozenRows    = new (meta(entry.frozenMetadata, entry.io.rows)) RowRecord[rowCapacity]{};
    entry.frozenTensors = new (meta(entry.frozenMetadata, entry.io.tensors)) TensorView[numInputs]{};
    const uint64_t r0      = entry.io.results.offsetBytes;
    entry.hostResultHeader = new (entry.hostResults) ResultHeader{};
    entry.hostResultRows   = new (entry.hostResults + (entry.io.resultRows.offsetBytes - r0)) RowResult[rowCapacity]{};
}

}  // namespace

const char* slotStateName(SlotState state) noexcept
{
    switch (state) {
    case SlotState::FREE: return "FREE";
    case SlotState::WRITING: return "WRITING";
    case SlotState::READY: return "READY";
    case SlotState::IN_FLIGHT: return "IN_FLIGHT";
    case SlotState::COMPLETE: return "COMPLETE";
    case SlotState::RETIRING: return "RETIRING";
    case SlotState::QUARANTINED: return "QUARANTINED";
    }
    return "UNKNOWN";
}

SlotRing::~SlotRing()
{
    if (isInitialized() && shutdown(false) != Status::OK) {
        AIRAN_LOGE("slot ring destroyed with {} entries not drained; leaking their completion events", occupied());
    }
}

Status SlotRing::initialize(const IoPlan& plan, const std::vector<TensorSpec>& inputs, bool createEvents)
{
    if (isInitialized()) {
        return Status::INVALID_STATE;
    }
    if (plan.entries.empty() || plan.numInputs != inputs.size()) {
        return Status::INVALID_INPUT;
    }
    try {
        const uint64_t metaBytes   = alignedBytes(plan.entries[0].metadata.lengthBytes);
        const uint64_t resultBytes = alignedBytes(plan.entries[0].results.lengthBytes);
        const uint64_t perEntry    = 2U * metaBytes + resultBytes;
        storageBytes_ = perEntry * plan.entries.size();
        storage_      = std::make_unique<std::byte[]>(storageBytes_);  // zero-filled, aligned for every record
        inputs_      = inputs;
        rowCapacity_ = plan.rowCapacity;
        entries_.resize(plan.entries.size());
        for (std::size_t e = 0; e < entries_.size(); ++e) {
            RingEntry& entry = entries_[e];
            entry.index = static_cast<uint32_t>(e);
            entry.io    = plan.entries[e];
            std::byte* base = storage_.get() + e * perEntry;
            entry.hostMetadata   = reinterpret_cast<uint8_t*>(base);
            entry.frozenMetadata = reinterpret_cast<uint8_t*>(base + metaBytes);
            entry.hostResults    = reinterpret_cast<uint8_t*>(base + 2U * metaBytes);
            constructRecords(entry, rowCapacity_, inputs_.size());
            if (createEvents && cuEventCreate(&entry.done, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
                entry.done = nullptr;
                (void)shutdown(true);
                return Status::CUDA_ERROR;
            }
        }
    } catch (const std::bad_alloc&) {
        (void)shutdown(true);  // no event exists yet: every allocation precedes the first event
        return Status::INVALID_INPUT;
    }
    return Status::OK;
}

Status SlotRing::shutdown(bool drained) noexcept
{
    if (!drained) {
        const bool quarantined = std::any_of(entries_.begin(), entries_.end(),
                                             [](const RingEntry& e) { return e.state == SlotState::QUARANTINED; });
        if (quarantined) {
            return Status::RECOVERY_REQUIRED;
        }
        if (occupied() != 0) {
            return Status::BUSY;
        }
    }
    for (RingEntry& entry : entries_) {
        if (entry.done != nullptr) {
            (void)cuEventDestroy(entry.done);
            entry.done = nullptr;
        }
    }
    // Swapped with empty vectors, which releases their storage; clear() would keep the capacity.
    std::vector<RingEntry>().swap(entries_);
    std::vector<TensorSpec>().swap(inputs_);
    storage_.reset();
    storageBytes_ = 0;
    cursor_       = 0;
    return Status::OK;
}

void SlotRing::prefill(RingEntry& entry) noexcept
{
    std::memset(entry.hostMetadata, 0, entry.io.metadata.lengthBytes);
    SlotHeader& h  = *entry.hostHeader;
    h.abiVersion   = ABI_VERSION;
    h.headerBytes  = sizeof(SlotHeader);
    h.slotId       = entry.slotId;
    h.generation   = entry.generation;
    h.modelVersion = entry.modelVersion;
    h.rowCapacity  = rowCapacity_;
    h.numTensors   = static_cast<uint32_t>(inputs_.size());
    h.rowRecords   = entry.io.rows;
    h.tensorViews  = entry.io.tensors;
    h.inputPayload = entry.io.input;
    h.results      = entry.io.results;
    for (std::size_t i = 0; i < inputs_.size(); ++i) {
        TensorView& t    = entry.hostTensors[i];
        const uint32_t b = scalarBytes(inputs_[i].type);
        t.tensorId       = static_cast<uint32_t>(i);
        t.scalarType     = static_cast<uint32_t>(inputs_[i].type);
        t.rank           = 2;
        t.extent[0]      = 0;  // the slot's numRows, set by the caller
        t.extent[1]      = inputs_[i].width;
        t.strideBytes[0] = static_cast<uint64_t>(inputs_[i].width) * b;
        t.strideBytes[1] = b;
        t.payload        = entry.io.inputTensors[i];
    }
}

void SlotRing::resetEntry(RingEntry& entry) noexcept
{
    entry.state          = SlotState::FREE;
    entry.slotId         = 0;
    entry.modelVersion   = 0;
    entry.deadlineMonoNs = 0;
    entry.eventArmed     = false;
    entry.inferenceDone  = false;
    entry.expired        = false;
    entry.resultCached   = false;
    entry.resultAccepted = false;
}

Status SlotRing::acquire(uint64_t slotId, uint64_t modelVersion, Lease* lease)
{
    if (lease == nullptr) {
        return Status::INVALID_INPUT;
    }
    *lease = Lease{};
    if (!isInitialized() || lastGeneration_ == UINT64_MAX) {
        return Status::INVALID_STATE;
    }
    const uint32_t n = depth();
    for (uint32_t k = 0; k < n; ++k) {
        RingEntry& entry = entries_[(cursor_ + k) % n];
        if (entry.state != SlotState::FREE) {
            continue;
        }
        resetEntry(entry);
        entry.state        = SlotState::WRITING;
        entry.generation   = ++lastGeneration_;
        entry.slotId       = slotId;
        entry.modelVersion = modelVersion;
        prefill(entry);
        cursor_ = (entry.index + 1U) % n;
        *lease  = Lease{entry.index, entry.generation};
        return Status::OK;
    }
    return Status::BUSY;
}

Status SlotRing::checkLease(const Lease& lease, SlotState expected, RingEntry** out)
{
    if (lease.ringIndex >= depth() || lease.generation == 0 || entries_[lease.ringIndex].generation != lease.generation) {
        return Status::INVALID_TICKET;
    }
    RingEntry& entry = entries_[lease.ringIndex];
    if (entry.state != expected) {
        return Status::INVALID_STATE;
    }
    *out = &entry;
    return Status::OK;
}

Status SlotRing::markReady(const Lease& lease)
{
    RingEntry* entry = nullptr;
    const Status st = checkLease(lease, SlotState::WRITING, &entry);
    if (st == Status::OK) {
        entry->state = SlotState::READY;
    }
    return st;
}

Status SlotRing::cancel(const Lease& lease)
{
    RingEntry* entry = nullptr;
    Status st = checkLease(lease, SlotState::WRITING, &entry);
    if (st == Status::INVALID_STATE) {
        st = checkLease(lease, SlotState::READY, &entry);
    }
    if (st == Status::OK) {
        resetEntry(*entry);
    }
    return st;
}

Status SlotRing::beginEnqueue(const Lease& lease)
{
    RingEntry* entry = nullptr;
    const Status st = checkLease(lease, SlotState::READY, &entry);
    if (st == Status::OK) {
        entry->state = SlotState::IN_FLIGHT;
    }
    return st;
}

Status SlotRing::undoEnqueue(const Lease& lease)
{
    RingEntry* entry = nullptr;
    const Status st = checkLease(lease, SlotState::IN_FLIGHT, &entry);
    if (st != Status::OK) {
        return st;
    }
    if (entry->eventArmed) {
        return Status::INVALID_STATE;
    }
    entry->state = SlotState::READY;
    return Status::OK;
}

Status SlotRing::armEvent(const Lease& lease)
{
    RingEntry* entry = nullptr;
    const Status st = checkLease(lease, SlotState::IN_FLIGHT, &entry);
    if (st == Status::OK) {
        entry->eventArmed = true;
    }
    return st;
}

Status SlotRing::setDeadline(const Lease& lease, uint64_t deadlineMonoNs)
{
    RingEntry* entry = nullptr;
    const Status st = checkLease(lease, SlotState::READY, &entry);
    if (st == Status::OK) {
        entry->deadlineMonoNs = deadlineMonoNs;
    }
    return st;
}

Status SlotRing::makeTicket(const Lease& lease, Ticket* ticket) const
{
    if (ticket == nullptr || lease.ringIndex >= depth() || lease.generation == 0) {
        return Status::INVALID_INPUT;
    }
    const RingEntry& entry = entries_[lease.ringIndex];
    if (entry.generation != lease.generation || entry.state != SlotState::IN_FLIGHT || !entry.eventArmed) {
        return Status::INVALID_STATE;
    }
    *ticket = Ticket{entry.index, entry.generation, entry.slotId, entry.modelVersion};
    return Status::OK;
}

RingEntry* SlotRing::liveEntry(const Ticket& ticket, SlotState a, SlotState b) noexcept
{
    if (ticket.ringIndex >= depth() || ticket.generation == 0) {
        return nullptr;
    }
    RingEntry& entry = entries_[ticket.ringIndex];
    if (entry.generation != ticket.generation || entry.slotId != ticket.slotId ||
        entry.modelVersion != ticket.modelVersion || (entry.state != a && entry.state != b)) {
        return nullptr;
    }
    return &entry;
}

const RingEntry* SlotRing::findLive(const Ticket& ticket) const noexcept
{
    if (ticket.ringIndex >= depth() || ticket.generation == 0) {
        return nullptr;
    }
    const RingEntry& entry = entries_[ticket.ringIndex];
    const bool live = entry.state == SlotState::IN_FLIGHT || entry.state == SlotState::COMPLETE ||
                      entry.state == SlotState::RETIRING || entry.state == SlotState::QUARANTINED;
    if (!live || entry.generation != ticket.generation || entry.slotId != ticket.slotId ||
        entry.modelVersion != ticket.modelVersion) {
        return nullptr;
    }
    return &entry;
}

Status SlotRing::markComplete(const Ticket& ticket)
{
    RingEntry* entry = liveEntry(ticket, SlotState::IN_FLIGHT, SlotState::IN_FLIGHT);
    if (entry == nullptr) {
        return Status::INVALID_TICKET;
    }
    entry->state         = SlotState::COMPLETE;
    entry->inferenceDone = true;
    return Status::OK;
}

Status SlotRing::markResultCached(const Ticket& ticket)
{
    RingEntry* entry = liveEntry(ticket, SlotState::COMPLETE, SlotState::COMPLETE);
    if (entry == nullptr) {
        return Status::INVALID_TICKET;
    }
    entry->resultCached = true;
    return Status::OK;
}

Status SlotRing::markResultAccepted(const Ticket& ticket)
{
    RingEntry* entry = liveEntry(ticket, SlotState::COMPLETE, SlotState::COMPLETE);
    if (entry == nullptr || !entry->resultCached) {
        return entry == nullptr ? Status::INVALID_TICKET : Status::INVALID_STATE;
    }
    entry->resultAccepted = true;
    return Status::OK;
}

Status SlotRing::retire(const Ticket& ticket, bool expired)
{
    RingEntry* entry = liveEntry(ticket, SlotState::IN_FLIGHT, SlotState::COMPLETE);
    if (entry == nullptr) {
        return Status::INVALID_TICKET;
    }
    entry->expired = entry->expired || expired;
    if (entry->state == SlotState::COMPLETE) {
        resetEntry(*entry);  // its work completed: nothing left to wait for
        return Status::OK;
    }
    entry->state = SlotState::RETIRING;
    return Status::OK;
}

Status SlotRing::release(const Ticket& ticket)
{
    if (const RingEntry* live = findLive(ticket); live != nullptr && live->state != SlotState::COMPLETE) {
        return live->state == SlotState::QUARANTINED ? Status::RECOVERY_REQUIRED : Status::BUSY;
    }
    RingEntry* entry = liveEntry(ticket, SlotState::COMPLETE, SlotState::COMPLETE);
    if (entry == nullptr) {
        return Status::INVALID_TICKET;
    }
    resetEntry(*entry);
    return Status::OK;
}

Status SlotRing::markInferenceDone(uint32_t ringIndex) noexcept
{
    if (ringIndex >= depth() || entries_[ringIndex].state != SlotState::RETIRING) {
        return Status::INVALID_STATE;
    }
    entries_[ringIndex].inferenceDone = true;
    return Status::OK;
}

Status SlotRing::reap(uint32_t ringIndex) noexcept
{
    if (ringIndex >= depth() || entries_[ringIndex].state != SlotState::RETIRING) {
        return Status::INVALID_STATE;
    }
    if (!entries_[ringIndex].inferenceDone) {
        return Status::BUSY;
    }
    resetEntry(entries_[ringIndex]);
    return Status::OK;
}

Status SlotRing::quarantine(uint32_t ringIndex, uint64_t generation) noexcept
{
    if (ringIndex >= depth()) {
        return Status::INVALID_INPUT;
    }
    RingEntry& entry = entries_[ringIndex];
    if (entry.generation != generation || !isLegalTransition(entry.state, SlotState::QUARANTINED)) {
        return Status::INVALID_STATE;
    }
    entry.state = SlotState::QUARANTINED;
    return Status::OK;
}

uint32_t SlotRing::recoverQuarantined(bool drained) noexcept
{
    if (!drained) {
        return 0;
    }
    uint32_t count = 0;
    for (RingEntry& entry : entries_) {
        if (entry.state == SlotState::QUARANTINED) {
            resetEntry(entry);
            ++count;
        }
    }
    return count;
}

uint32_t SlotRing::cancelNeverEnqueued() noexcept
{
    uint32_t count = 0;
    for (RingEntry& entry : entries_) {
        if (entry.state == SlotState::WRITING || entry.state == SlotState::READY) {
            resetEntry(entry);
            ++count;
        }
    }
    return count;
}

const RingEntry* SlotRing::entry(uint32_t ringIndex) const noexcept
{
    return ringIndex < depth() ? &entries_[ringIndex] : nullptr;
}

HostSlotView SlotRing::hostView(const Lease& lease) const noexcept
{
    HostSlotView view;
    if (lease.ringIndex >= depth() || entries_[lease.ringIndex].generation != lease.generation ||
        entries_[lease.ringIndex].state != SlotState::WRITING) {
        return view;
    }
    const RingEntry& entry = entries_[lease.ringIndex];
    view.lease   = lease;
    view.header  = entry.hostHeader;
    view.rows    = entry.hostRows;
    view.tensors = entry.hostTensors;
    for (std::size_t i = 0; i < inputs_.size(); ++i) {
        view.inputs[i] = entry.io.inputTensors[i];
    }
    return view;
}

HostResultView SlotRing::hostResultView(const Ticket& ticket) const noexcept
{
    HostResultView   view;
    const RingEntry* entry = findLive(ticket);
    if (entry == nullptr || entry->state != SlotState::COMPLETE || !entry->resultAccepted) {
        return view;
    }
    view.header = entry->hostResultHeader;
    view.rows   = entry->hostResultRows;
    const uint64_t r0 = entry->io.results.offsetBytes;
    for (std::size_t i = 0; i < MAX_TENSORS; ++i) {
        if (entry->io.outputTensors[i].lengthBytes != 0) {
            view.outputs[i] = entry->hostResults + (entry->io.outputTensors[i].offsetBytes - r0);
        }
    }
    return view;
}

uint32_t SlotRing::occupied() const noexcept
{
    uint32_t count = 0;
    for (const RingEntry& entry : entries_) {
        count += entry.state != SlotState::FREE ? 1U : 0U;
    }
    return count;
}

uint64_t SlotRing::hostBytes() const noexcept
{
    return storageBytes_ + entries_.size() * sizeof(RingEntry);
}

}  // namespace cumac_ml::airan
