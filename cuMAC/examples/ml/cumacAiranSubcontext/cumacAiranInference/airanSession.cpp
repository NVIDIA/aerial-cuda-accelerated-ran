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

#include "airanSession.h"

#include <cstring>

#include "airanIoPlan.h"
#include "airanRing.h"
#include "airanStage.h"
#include "airanUtil.h"

namespace cumac_ml::airan {

namespace {

enum class Phase : uint8_t { NEW, READY, CLOSED };

[[nodiscard]] bool sameSpan(const Span& a, const Span& b) noexcept
{
    return a.offsetBytes == b.offsetBytes && a.lengthBytes == b.lengthBytes;
}

[[nodiscard]] bool validTensors(const std::vector<TensorSpec>& tensors) noexcept
{
    if (tensors.empty() || tensors.size() > MAX_TENSORS) {
        return false;
    }
    for (const TensorSpec& t : tensors) {
        if (scalarBytes(t.type) == 0 || t.width == 0 || t.width > MAX_TENSOR_WIDTH) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] Status validateConfig(const SessionConfig& c, const ModelSpec& spec)
{
    const auto reject = [](const char* what) {
        AIRAN_LOGE("session configuration rejected: {}", what);
        return Status::INVALID_INPUT;
    };
    if (c.cudaDeviceOrdinal < 0) {
        return reject("no CUDA device ordinal");
    }
    if (c.rowCapacity == 0 || c.rowCapacity > MAX_ROWS || c.ringDepth == 0 || c.ringDepth > MAX_RING_DEPTH) {
        return reject("row capacity or ring depth");
    }
    if (c.ioMode != IoMode::GdrCopy && c.ioMode != IoMode::PinnedHost && c.ioMode != IoMode::Device) {
        return reject("I/O mode");
    }
    const bool callerOwned = c.streamMode == StreamMode::CallerOwned;
    if ((c.streamMode != StreamMode::ModuleOwned && !callerOwned) || callerOwned != c.callerStream.has_value()) {
        return reject("stream mode and caller stream");
    }
    if (callerOwned && (*c.callerStream == nullptr || *c.callerStream == CU_STREAM_LEGACY ||
                        *c.callerStream == CU_STREAM_PER_THREAD)) {
        return reject("the caller stream must be an explicit stream, not a default stream");
    }
    if (c.launchMode != LaunchMode::Direct && c.launchMode != LaunchMode::PrebuiltGraph) {
        return reject("launch mode");
    }
    if (spec.backend != Backend::CudaKernel && spec.backend != Backend::TensorRt) {
        return reject("model backend");
    }
    if (spec.modelPath.empty() || !validTensors(spec.inputs) || !validTensors(spec.outputs)) {
        return reject("model path or tensors");
    }
    if (spec.argmaxOutput != NO_ARGMAX_OUTPUT &&
        (spec.argmaxOutput >= spec.outputs.size() || spec.outputs[spec.argmaxOutput].width > MAX_ARGMAX_WIDTH)) {
        return reject("argmax output");
    }
    return Status::OK;
}

}  // namespace

struct InferenceSession::Impl {
    Phase           phase     = Phase::NEW;
    bool            accepting = false;
    SessionConfig   cfg{};
    ModelSpec       spec{};
    SessionPlatform platform{};
    CUstream        stream      = nullptr;
    bool            ownsStream  = false;
    IoPlan          plan;
    std::unique_ptr<IoArena> arena;
    SlotRing        ring;
    InferenceStage  stage;
    uint64_t        modelVersion = 0;
    SessionStats    stats{};

    [[nodiscard]] uint64_t nowNs() const noexcept
    {
        return platform.monotonicNs != nullptr ? platform.monotonicNs() : monotonicNs();
    }

    void quarantine(uint32_t index, uint64_t generation) noexcept
    {
        accepting = false;
        if (ring.quarantine(index, generation) == Status::OK) {
            ++stats.quarantined;
        }
    }

    /// RETIRING entries whose work completed become FREE.
    void reapRetired() noexcept
    {
        for (uint32_t i = 0; i < ring.depth(); ++i) {
            const RingEntry* e = ring.entry(i);
            if (e == nullptr || e->state != SlotState::RETIRING) {
                continue;
            }
            if (!e->inferenceDone) {
                if (!e->eventArmed) {
                    quarantine(i, e->generation);
                    continue;
                }
                const CUresult q = cuEventQuery(e->done);
                if (q == CUDA_ERROR_NOT_READY) {
                    continue;
                }
                if (q != CUDA_SUCCESS) {
                    AIRAN_LOGE_LIMITED("ring entry {}: querying its completion event failed: {}", i, cuResultName(q));
                    quarantine(i, e->generation);
                    continue;
                }
                (void)ring.markInferenceDone(i);
            }
            (void)ring.reap(i);
        }
    }

    [[nodiscard]] Status validateMetadata(const RingEntry& e) const noexcept
    {
        const SlotHeader& h     = *e.frozenHeader;
        const RowRecord*  rows  = e.frozenRows;
        const TensorView* views = e.frozenTensors;
        const auto reject = [&e](Status status, const char* what) {
            AIRAN_LOGE_LIMITED("slot {} metadata rejected: {}", e.slotId, what);
            return status;
        };
        if (h.abiVersion != ABI_VERSION || h.headerBytes != sizeof(SlotHeader)) {
            return reject(Status::INVALID_ABI, "ABI version or header size");
        }
        if (h.slotId != e.slotId || h.generation != e.generation || h.modelVersion != e.modelVersion ||
            h.rowCapacity != plan.rowCapacity || h.numTensors != plan.numInputs || h.reserved != 0 ||
            !sameSpan(h.rowRecords, e.io.rows) || !sameSpan(h.tensorViews, e.io.tensors) ||
            !sameSpan(h.inputPayload, e.io.input) || !sameSpan(h.results, e.io.results)) {
            return reject(Status::INVALID_INPUT, "identity, capacity or regions were altered");
        }
        if (h.numRows == 0 || h.numRows > plan.rowCapacity) {
            return reject(Status::INVALID_INPUT, "row count");
        }
        for (uint32_t r = 0; r < h.numRows; ++r) {
            if ((rows[r].flags & ~ROW_FLAG_KNOWN) != 0) {
                return reject(Status::INVALID_INPUT, "unknown row flags");
            }
        }
        for (uint32_t i = 0; i < plan.numInputs; ++i) {
            const TensorView& t = views[i];
            const TensorSpec& s = spec.inputs[i];
            const uint64_t    b = scalarBytes(s.type);
            if (t.tensorId != i || t.scalarType != static_cast<uint32_t>(s.type) || t.rank != 2 || t.flags != 0 ||
                t.extent[0] != h.numRows || t.extent[1] != s.width || t.extent[2] != 0 || t.extent[3] != 0 ||
                t.strideBytes[0] != s.width * b || t.strideBytes[1] != b || t.strideBytes[2] != 0 || t.strideBytes[3] != 0 ||
                !sameSpan(t.payload, e.io.inputTensors[i])) {
                return reject(Status::INVALID_INPUT, "tensor view (the inputs have a fixed layout)");
            }
        }
        return Status::OK;
    }

    [[nodiscard]] Status validateResult(const RingEntry& e, const Ticket& ticket) const noexcept
    {
        const SlotHeader&   in   = *e.frozenHeader;
        const RowRecord*    recs = e.frozenRows;
        const ResultHeader& h    = *e.hostResultHeader;
        if (h.abiVersion != ABI_VERSION || h.status != 0 || h.reserved != 0 || h.rowCount != in.numRows ||
            h.slotId != ticket.slotId || h.generation != ticket.generation || h.modelVersion != ticket.modelVersion) {
            return Status::INVALID_INPUT;
        }
        const bool    hasArgmax = spec.argmaxOutput != NO_ARGMAX_OUTPUT;
        const int32_t width = hasArgmax ? static_cast<int32_t>(spec.outputs[spec.argmaxOutput].width) : 0;
        for (uint32_t r = 0; r < h.rowCount; ++r) {
            const RowResult& row = e.hostResultRows[r];
            const RowRecord& rec = recs[r];
            if (row.contextId != rec.contextId || row.generation != rec.generation || row.groupId != rec.groupId ||
                row.status >= ROW_STATUS_COUNT) {
                return Status::INVALID_INPUT;
            }
            const bool active = (rec.flags & ROW_FLAG_ACTIVE) != 0;
            const auto status = static_cast<RowStatus>(row.status);
            if (active == (status == RowStatus::Inactive)) {
                return Status::INVALID_INPUT;
            }
            const bool argmaxValid = row.argmax >= 0 && static_cast<int32_t>(row.argmax) < width;
            if ((status == RowStatus::Ok && hasArgmax) ? !argmaxValid : row.argmax != NO_ARGMAX) {
                return Status::INVALID_INPUT;
            }
        }
        return Status::OK;
    }

    /// Frees everything after the stream was drained (or never used); returns the status of the I/O arena's close().
    [[nodiscard]] Status releaseResources() noexcept
    {
        stage.release();
        (void)ring.shutdown(true);
        Status arenaStatus = Status::OK;
        if (arena != nullptr) {
            arenaStatus = arena->close();
            if (arenaStatus != Status::OK) {
                AIRAN_LOGE("session: closing the I/O arena was incomplete ({})", statusName(arenaStatus));
            }
            arena.reset();
        }
        if (ownsStream && stream != nullptr) {
            (void)cuStreamDestroy(stream);
        }
        stream       = nullptr;
        ownsStream   = false;
        plan         = IoPlan{};
        modelVersion = 0;
        return arenaStatus;
    }

    /// Ends the session when its stream could not be drained: nothing the GPU may still use is freed. The engine and the
    /// arena are leaked, and the ring keeps the completion events of entries still in flight.
    void abandonResources() noexcept
    {
        AIRAN_LOGE("session: the GPU work did not drain; leaking the engine and the I/O arena it may still use");
        stage.abandon();
        arena.reset();  // an arena that still holds memory logs and leaks it
        (void)ring.shutdown(false);
        if (ownsStream && stream != nullptr) {
            (void)cuStreamDestroy(stream);  // CUDA releases the stream once its work completed
        }
        stream       = nullptr;
        ownsStream   = false;
        plan         = IoPlan{};
        modelVersion = 0;
    }

    /// After a failed initialize(): drains what it enqueued, then frees everything (abandons it when the drain fails).
    void unwind() noexcept
    {
        if (stream != nullptr && cuStreamSynchronize(stream) != CUDA_SUCCESS) {
            abandonResources();
        } else {
            (void)releaseResources();  // initialize() reports its own failure
        }
        phase = Phase::CLOSED;
    }
};

InferenceSession::InferenceSession() : p_(std::make_unique<Impl>()) {}

InferenceSession::~InferenceSession() noexcept
{
    if (p_ != nullptr && p_->phase == Phase::READY) {
        (void)close();
        if (p_->phase == Phase::READY) {  // the drain failed and close() kept everything
            p_->abandonResources();
        }
    }
}

void InferenceSession::setPlatformForTesting(const SessionPlatform& platform) noexcept
{
    if (p_->phase != Phase::READY) {
        p_->platform = platform;
    }
}

Status InferenceSession::initialize(const SessionConfig& config, const ModelSpec& spec)
{
    Impl& s = *p_;
    if (s.phase == Phase::READY) {
        return Status::INVALID_STATE;
    }
    const Status valid = validateConfig(config, spec);
    if (valid != Status::OK) {
        return valid;
    }
    // A current context of the device (for example a Green Context) stays current.
    if (makeDeviceCurrent(config.cudaDeviceOrdinal) != Status::OK) {
        AIRAN_LOGE("session: CUDA device {} cannot be selected", config.cudaDeviceOrdinal);
        return Status::UNSUPPORTED_PROFILE;
    }
    try {
        s.cfg   = config;
        s.spec  = spec;
        s.stats = SessionStats{};
        const auto fail = [&s](Status status, const char* what) {
            AIRAN_LOGE("session initialize: {} ({})", what, statusName(status));
            s.unwind();
            return status;
        };
        if (config.streamMode == StreamMode::CallerOwned) {
            s.stream = *config.callerStream;
        } else {
            if (cuStreamCreate(&s.stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
                s.stream = nullptr;
                return fail(Status::CUDA_ERROR, "creating the stream failed");
            }
            s.ownsStream = true;
        }
        IoPlanRequest request;
        request.rowCapacity = config.rowCapacity;
        request.ringDepth   = config.ringDepth;
        request.inputs      = spec.inputs;
        request.outputs     = spec.outputs;
        Status st = computeIoPlan(request, &s.plan);
        if (st != Status::OK) {
            return fail(st, "the I/O plan");
        }
        st = createArena(config.ioMode, ArenaRequest{s.plan.mappedBytes, config.gpuIoBudgetBytes, config.hostIoBudgetBytes},
                         s.platform.arena, &s.arena);
        if (st != Status::OK) {
            return fail(st, "the I/O arena");
        }
        st = s.ring.initialize(s.plan, spec.inputs);
        if (st != Status::OK) {
            return fail(st, "the ring");
        }
        st = s.stage.prepare(s.stream, s.plan, s.arena->deviceBase(), s.arena->hostAliasDeviceBase(), spec,
                             config.launchMode);
        if (st != Status::OK) {
            return fail(st, "preparing the model stage");
        }
        if (cuStreamSynchronize(s.stream) != CUDA_SUCCESS) {
            return fail(Status::CUDA_ERROR, "the stage's preparation did not complete");
        }
        if (config.deviceBudgetBytes != 0 && s.stage.deviceBytes() > config.deviceBudgetBytes) {
            AIRAN_LOGE("session: the engine holds {} B, over the device budget of {} B", s.stage.deviceBytes(),
                       config.deviceBudgetBytes);
            return fail(Status::INVALID_INPUT, "the device budget");
        }
        s.modelVersion = s.stage.modelVersion();
    } catch (const std::bad_alloc&) {
        s.unwind();
        return Status::INVALID_INPUT;
    }
    s.phase     = Phase::READY;
    s.accepting = true;
    const std::string variant = *s.stage.engineVariant() != '\0' ? fmt::format(" ({})", s.stage.engineVariant()) : "";
    AIRAN_LOGI("session: {} backend{}, {} rows x {} ring entries, I/O mode {}, {}, model version {:016x}",
               backendName(spec.backend), variant, config.rowCapacity, config.ringDepth, ioModeName(config.ioMode),
               s.stage.usesGraphs() ? "CUDA graphs" : "direct launches", s.modelVersion);
    return Status::OK;
}

Status InferenceSession::acquire(uint64_t slotId, HostSlotView* view)
{
    Impl& s = *p_;
    if (view == nullptr) {
        return Status::INVALID_INPUT;
    }
    *view = HostSlotView{};
    if (s.phase != Phase::READY) {
        return Status::INVALID_STATE;
    }
    s.reapRetired();
    if (!s.accepting) {
        return Status::RECOVERY_REQUIRED;
    }
    Lease        lease;
    const Status st = s.ring.acquire(slotId, s.modelVersion, &lease);
    if (st == Status::BUSY) {
        ++s.stats.busy;
        return st;
    }
    if (st != Status::OK) {
        return st;
    }
    *view = s.ring.hostView(lease);
    return Status::OK;
}

Status InferenceSession::writeInput(const Lease& lease, Span dst, const void* src, uint64_t bytes)
{
    Impl&            s = *p_;
    const RingEntry* e = s.ring.entry(lease.ringIndex);
    if (s.phase != Phase::READY || e == nullptr || lease.generation == 0 || e->generation != lease.generation) {
        return Status::INVALID_TICKET;
    }
    if (e->state != SlotState::WRITING) {
        return Status::INVALID_STATE;
    }
    const Span& input = e->io.input;
    if (src == nullptr || bytes == 0 || bytes > dst.lengthBytes || dst.offsetBytes < input.offsetBytes ||
        dst.offsetBytes - input.offsetBytes > input.lengthBytes ||
        dst.lengthBytes > input.lengthBytes - (dst.offsetBytes - input.offsetBytes)) {
        AIRAN_LOGE_LIMITED("writeInput outside the leased input region: offset={} len={} bytes={}", dst.offsetBytes,
                           dst.lengthBytes, bytes);
        return Status::INVALID_INPUT;
    }
    return s.arena->writeToGpu(dst.offsetBytes, src, bytes);
}

Status InferenceSession::setup(const Lease& lease)
{
    Impl&            s = *p_;
    const RingEntry* e = s.ring.entry(lease.ringIndex);
    if (s.phase != Phase::READY || e == nullptr || lease.generation == 0 || e->generation != lease.generation) {
        return Status::INVALID_TICKET;
    }
    if (e->state != SlotState::WRITING) {
        return Status::INVALID_STATE;
    }
    // Freeze first, validate the frozen copy: later changes to the writable mirror cannot reach the GPU.
    std::memcpy(e->frozenMetadata, e->hostMetadata, e->io.metadata.lengthBytes);
    const Status valid = s.validateMetadata(*e);
    if (valid != Status::OK) {
        return valid;
    }
    return s.ring.markReady(lease);
}

SubmitResult InferenceSession::run(const Lease& lease)
{
    Impl&            s      = *p_;
    const auto       refuse = [](Status status) { return SubmitResult{SubmitKind::Rejected, status, Ticket{}}; };
    const RingEntry* e      = s.ring.entry(lease.ringIndex);
    if (e == nullptr || lease.generation == 0 || e->generation != lease.generation) {
        return refuse(Status::INVALID_TICKET);
    }
    if (s.phase != Phase::READY || e->state != SlotState::READY) {
        return refuse(Status::INVALID_STATE);
    }
    const auto reject = [&s, &refuse](Status status) {
        ++s.stats.rejected;
        return refuse(status);
    };
    if (!s.accepting) {
        return reject(Status::RECOVERY_REQUIRED);
    }
    const uint64_t deadline = e->frozenHeader->deadlineMonoNs;
    if (deadline != 0) {
        const uint64_t now = s.nowNs();
        if (now >= deadline || deadline - now < s.cfg.minServiceBudgetNs) {
            return reject(Status::INVALID_INPUT);  // too late to be useful
        }
        if (s.cfg.maxDeadlineHorizonNs != 0 && deadline - now > s.cfg.maxDeadlineHorizonNs) {
            return reject(Status::INVALID_INPUT);
        }
    }
    if (s.ring.setDeadline(lease, deadline) != Status::OK) {
        return refuse(Status::INVALID_STATE);
    }
    if (s.arena->writeToGpu(e->io.metadata.offsetBytes, e->frozenMetadata, e->io.metadata.lengthBytes) != Status::OK) {
        return reject(Status::IO_ERROR);
    }
    // From here the GPU may be running: the entry must not look FREE again until its work completed.
    if (s.ring.beginEnqueue(lease) != Status::OK) {
        return refuse(Status::INVALID_STATE);
    }
    if (s.stage.enqueue(lease.ringIndex, s.stream) != Status::OK || cuEventRecord(e->done, s.stream) != CUDA_SUCCESS) {
        AIRAN_LOGE_LIMITED("slot {}: launch or event record failed; quarantining ring entry {}", e->slotId, lease.ringIndex);
        s.quarantine(lease.ringIndex, lease.generation);
        ++s.stats.failed;
        return SubmitResult{SubmitKind::Quarantined, Status::CUDA_ERROR, Ticket{}};
    }
    Ticket ticket;
    if (s.ring.armEvent(lease) != Status::OK || s.ring.makeTicket(lease, &ticket) != Status::OK) {
        s.quarantine(lease.ringIndex, lease.generation);
        return SubmitResult{SubmitKind::Quarantined, Status::INVALID_STATE, Ticket{}};
    }
    ++s.stats.accepted;
    return SubmitResult{SubmitKind::Accepted, Status::OK, ticket};
}

Status InferenceSession::cancel(const Lease& lease)
{
    Impl&        s  = *p_;
    const Status st = s.ring.cancel(lease);
    if (st == Status::OK) {
        ++s.stats.rejected;
    }
    return st;
}

CollectResult InferenceSession::collect(const Ticket& ticket, HostResultView* view)
{
    Impl&      s      = *p_;
    const auto result = [](CollectKind kind, Status reason = Status::OK) { return CollectResult{kind, reason}; };
    if (view == nullptr) {
        return result(CollectKind::FAILED, Status::INVALID_INPUT);
    }
    *view = HostResultView{};
    const RingEntry* e = s.ring.findLive(ticket);
    if (s.phase != Phase::READY || e == nullptr) {
        return result(CollectKind::FAILED, Status::INVALID_TICKET);
    }
    if (e->state == SlotState::QUARANTINED) {
        return result(CollectKind::FAILED, Status::CUDA_ERROR);
    }
    if (e->state == SlotState::RETIRING || e->expired) {
        s.reapRetired();
        return result(CollectKind::EXPIRED);
    }
    const auto expireNow = [&]() {
        if (s.ring.retire(ticket, true) == Status::OK) {
            ++s.stats.expired;
        }
        s.reapRetired();
        return result(CollectKind::EXPIRED);
    };
    if (e->deadlineMonoNs != 0 && !e->resultAccepted && s.nowNs() >= e->deadlineMonoNs) {
        return expireNow();
    }
    if (!e->inferenceDone) {
        const CUresult q = cuEventQuery(e->done);
        if (q == CUDA_ERROR_NOT_READY) {
            return result(CollectKind::NOT_READY);
        }
        if (q != CUDA_SUCCESS) {
            AIRAN_LOGE_LIMITED("slot {}: querying its completion event failed: {}", e->slotId, cuResultName(q));
            s.quarantine(e->index, e->generation);
            ++s.stats.failed;
            return result(CollectKind::FAILED, Status::CUDA_ERROR);
        }
        if (s.ring.markComplete(ticket) != Status::OK) {
            return result(CollectKind::FAILED, Status::INVALID_STATE);
        }
    }
    if (e->resultAccepted) {  // collected again after READY: the same validated view
        *view = s.ring.hostResultView(ticket);
        return result(CollectKind::READY);
    }
    if (!e->resultCached) {
        if (s.arena->readFromGpu(e->io.results.offsetBytes, e->hostResults, e->io.results.lengthBytes) != Status::OK) {
            ++s.stats.failed;
            return result(CollectKind::FAILED, Status::IO_ERROR);
        }
        if (s.ring.markResultCached(ticket) != Status::OK) {
            return result(CollectKind::FAILED, Status::INVALID_STATE);
        }
    }
    if (s.validateResult(*e, ticket) != Status::OK) {
        AIRAN_LOGE_LIMITED("slot {}: the result failed validation", ticket.slotId);
        ++s.stats.failed;
        return result(CollectKind::FAILED, Status::INVALID_INPUT);
    }
    // The event query, the read and the validation take time: a result that is late by now is not accepted.
    if (e->deadlineMonoNs != 0 && s.nowNs() >= e->deadlineMonoNs) {
        return expireNow();
    }
    if (s.ring.markResultAccepted(ticket) != Status::OK) {
        return result(CollectKind::FAILED, Status::INVALID_STATE);
    }
    ++s.stats.ready;
    for (uint32_t r = 0; r < e->hostResultHeader->rowCount; ++r) {
        ++s.stats.rows[e->hostResultRows[r].status];
    }
    *view = s.ring.hostResultView(ticket);
    return result(CollectKind::READY);
}

Status InferenceSession::expire(const Ticket& ticket)
{
    Impl&            s = *p_;
    const RingEntry* e = s.ring.findLive(ticket);
    if (s.phase != Phase::READY || e == nullptr) {
        return Status::INVALID_TICKET;
    }
    if (e->state == SlotState::QUARANTINED) {
        return Status::RECOVERY_REQUIRED;
    }
    if (e->state == SlotState::RETIRING) {
        return Status::OK;
    }
    const Status st = s.ring.retire(ticket, true);
    if (st == Status::OK) {
        ++s.stats.expired;
    }
    return st;
}

Status InferenceSession::release(const Ticket& ticket)
{
    Impl&            s = *p_;
    const RingEntry* e = s.ring.findLive(ticket);
    if (s.phase != Phase::READY || e == nullptr) {
        return Status::INVALID_TICKET;
    }
    if (e->state == SlotState::COMPLETE && !e->resultAccepted) {
        return Status::INVALID_STATE;  // collect() it first, or expire() it
    }
    return s.ring.release(ticket);
}

Status InferenceSession::close()
{
    Impl& s = *p_;
    if (s.phase != Phase::READY) {
        return Status::OK;
    }
    s.accepting = false;
    (void)s.ring.cancelNeverEnqueued();
    if (s.stream != nullptr && cuStreamSynchronize(s.stream) != CUDA_SUCCESS) {
        AIRAN_LOGE("session close: draining the stream failed; keeping every resource for a retry");
        return Status::CUDA_ERROR;
    }
    (void)s.ring.recoverQuarantined(true);
    const Status released = s.releaseResources();
    s.phase               = Phase::CLOSED;
    return released;
}

SessionStats InferenceSession::getStats() const
{
    return p_->stats;
}

SessionMemoryInfo InferenceSession::getMemoryInfo() const
{
    const Impl&       s = *p_;
    SessionMemoryInfo i;
    if (s.phase != Phase::READY || s.arena == nullptr) {
        return i;
    }
    i.initialized       = true;
    i.ioMode            = s.cfg.ioMode;
    i.ringDepth         = s.cfg.ringDepth;
    i.rowCapacity       = s.cfg.rowCapacity;
    i.entryStrideBytes  = s.plan.entryStrideBytes;
    i.arenaBytes        = s.arena->sizeBytes();
    i.arenaDeviceBytes  = s.arena->allocatedBytes();
    i.hostPinnedBytes   = s.arena->hostPinnedBytes();
    i.engineDeviceBytes = s.stage.deviceBytes();
    i.hostControlBytes  = s.ring.hostBytes();
    return i;
}

CUstream InferenceSession::stream() const noexcept
{
    return p_->phase == Phase::READY ? p_->stream : nullptr;
}

uint64_t InferenceSession::modelVersion() const noexcept
{
    return p_->phase == Phase::READY ? p_->modelVersion : 0U;
}

}  // namespace cumac_ml::airan
