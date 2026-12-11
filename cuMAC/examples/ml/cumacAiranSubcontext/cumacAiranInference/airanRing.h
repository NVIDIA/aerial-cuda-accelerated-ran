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

#ifndef CUMAC_AIRAN_INFERENCE_RING_H_
#define CUMAC_AIRAN_INFERENCE_RING_H_

// Ring of in-flight slots of an InferenceSession: the per-entry state machine, generation tickets, the completion events
// and the host metadata and result caches. CPU bookkeeping only (plus the CUDA events); the session drives it.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda.h>

#include "airanIoPlan.h"
#include "airanTypes.h"

namespace cumac_ml::airan {

/// FREE -> WRITING -> READY -> IN_FLIGHT -> COMPLETE -> FREE, with the RETIRING and QUARANTINED branches.
enum class SlotState : uint8_t { FREE, WRITING, READY, IN_FLIGHT, COMPLETE, RETIRING, QUARANTINED };

[[nodiscard]] const char* slotStateName(SlotState state) noexcept;

/// Legal state changes; every state but FREE may enter QUARANTINED.
[[nodiscard]] constexpr bool isLegalTransition(SlotState from, SlotState to) noexcept
{
    if (to == SlotState::QUARANTINED) {
        return from != SlotState::FREE && from != SlotState::QUARANTINED;
    }
    switch (from) {
    case SlotState::FREE: return to == SlotState::WRITING;
    case SlotState::WRITING: return to == SlotState::READY || to == SlotState::FREE;
    case SlotState::READY: return to == SlotState::IN_FLIGHT || to == SlotState::FREE;
    case SlotState::IN_FLIGHT: return to == SlotState::COMPLETE || to == SlotState::RETIRING || to == SlotState::READY;
    case SlotState::COMPLETE: return to == SlotState::FREE || to == SlotState::RETIRING;
    case SlotState::RETIRING: return to == SlotState::FREE;
    case SlotState::QUARANTINED: return to == SlotState::FREE;  // only through recoverQuarantined() after a drain
    }
    return false;
}

/// One ring entry; owned by SlotRing, read by the session.
struct RingEntry {
    uint32_t  index          = 0;
    SlotState state          = SlotState::FREE;
    uint64_t  generation     = 0;
    uint64_t  slotId         = 0;
    uint64_t  modelVersion   = 0;
    uint64_t  deadlineMonoNs = 0;
    bool      eventArmed     = false;
    bool      inferenceDone  = false;
    bool      expired        = false;
    bool      resultCached   = false;
    bool      resultAccepted = false;
    CUevent       done = nullptr;  ///< Completion event (timing disabled).
    EntryIoLayout io{};
    /// Host mirror of the arena metadata block (published with one write) and the frozen copy setup() validated. The
    /// typed views point to the records constructed in these blocks; the byte views are for the transfers.
    uint8_t*          hostMetadata   = nullptr;
    uint8_t*          frozenMetadata = nullptr;
    SlotHeader*       hostHeader     = nullptr;
    RowRecord*        hostRows       = nullptr;
    TensorView*       hostTensors    = nullptr;
    const SlotHeader* frozenHeader   = nullptr;
    const RowRecord*  frozenRows     = nullptr;
    const TensorView* frozenTensors  = nullptr;
    /// Host copy of the arena result block (filled with one read).
    uint8_t*      hostResults      = nullptr;
    ResultHeader* hostResultHeader = nullptr;
    RowResult*    hostResultRows   = nullptr;
};

/// Owner-thread only. Allocates only in initialize().
class SlotRing final {
public:
    SlotRing() = default;
    /// shutdown(false): the completion events of entries still in flight are leaked rather than destroyed.
    ~SlotRing();
    SlotRing(const SlotRing&)            = delete;
    SlotRing& operator=(const SlotRing&) = delete;

    /// Allocates the host caches and creates one completion event per entry (createEvents = false for CPU-only tests).
    [[nodiscard]] Status initialize(const IoPlan& plan, const std::vector<TensorSpec>& inputs, bool createEvents = true);
    /// Destroys the events and frees the host storage; refused (BUSY, or RECOVERY_REQUIRED for a quarantined entry) while
    /// an entry is not FREE, unless `drained` says all GPU work completed.
    [[nodiscard]] Status shutdown(bool drained) noexcept;
    [[nodiscard]] bool isInitialized() const noexcept { return !entries_.empty(); }

    /// FREE -> WRITING on the next free entry; the host metadata is reset to the entry's identity and fixed layout.
    [[nodiscard]] Status acquire(uint64_t slotId, uint64_t modelVersion, Lease* lease);
    [[nodiscard]] Status markReady(const Lease& lease);       ///< WRITING -> READY.
    [[nodiscard]] Status cancel(const Lease& lease);          ///< WRITING or READY -> FREE.
    [[nodiscard]] Status beginEnqueue(const Lease& lease);    ///< READY -> IN_FLIGHT.
    [[nodiscard]] Status undoEnqueue(const Lease& lease);     ///< IN_FLIGHT -> READY before the event is armed.
    [[nodiscard]] Status armEvent(const Lease& lease);        ///< The completion event was recorded.
    [[nodiscard]] Status setDeadline(const Lease& lease, uint64_t deadlineMonoNs);
    [[nodiscard]] Status makeTicket(const Lease& lease, Ticket* ticket) const;

    [[nodiscard]] Status markComplete(const Ticket& ticket);        ///< IN_FLIGHT -> COMPLETE.
    [[nodiscard]] Status markResultCached(const Ticket& ticket);
    [[nodiscard]] Status markResultAccepted(const Ticket& ticket);
    /// IN_FLIGHT or COMPLETE -> RETIRING; a COMPLETE entry is FREE again right away.
    [[nodiscard]] Status retire(const Ticket& ticket, bool expired);
    [[nodiscard]] Status release(const Ticket& ticket);              ///< COMPLETE -> FREE.
    [[nodiscard]] Status markInferenceDone(uint32_t ringIndex) noexcept;  ///< RETIRING: its event completed.
    [[nodiscard]] Status reap(uint32_t ringIndex) noexcept;          ///< RETIRING -> FREE once its work completed.
    [[nodiscard]] Status quarantine(uint32_t ringIndex, uint64_t generation) noexcept;
    /// QUARANTINED -> FREE for every quarantined entry once the caller drained the stream; returns the count.
    uint32_t recoverQuarantined(bool drained) noexcept;
    /// WRITING or READY -> FREE for every entry (leases revoked at close); returns the count.
    uint32_t cancelNeverEnqueued() noexcept;

    /// The entry of a live ticket (IN_FLIGHT, COMPLETE, RETIRING or QUARANTINED); nullptr otherwise.
    [[nodiscard]] const RingEntry* findLive(const Ticket& ticket) const noexcept;
    [[nodiscard]] const RingEntry* entry(uint32_t ringIndex) const noexcept;
    [[nodiscard]] HostSlotView hostView(const Lease& lease) const noexcept;
    [[nodiscard]] HostResultView hostResultView(const Ticket& ticket) const noexcept;
    [[nodiscard]] uint32_t depth() const noexcept { return static_cast<uint32_t>(entries_.size()); }
    [[nodiscard]] uint32_t occupied() const noexcept;
    [[nodiscard]] uint64_t hostBytes() const noexcept;

private:
    [[nodiscard]] Status checkLease(const Lease& lease, SlotState expected, RingEntry** out);
    [[nodiscard]] RingEntry* liveEntry(const Ticket& ticket, SlotState a, SlotState b) noexcept;
    void resetEntry(RingEntry& entry) noexcept;
    void prefill(RingEntry& entry) noexcept;

    std::vector<RingEntry>  entries_;
    std::vector<TensorSpec> inputs_;
    /// Metadata mirrors, frozen copies and result caches: provides the storage of the entries' ABI records.
    std::unique_ptr<std::byte[]> storage_;
    uint64_t                     storageBytes_ = 0;
    uint32_t rowCapacity_ = 0;
    uint32_t cursor_      = 0;
    uint64_t lastGeneration_ = 0;
};

}  // namespace cumac_ml::airan

#endif  // CUMAC_AIRAN_INFERENCE_RING_H_
