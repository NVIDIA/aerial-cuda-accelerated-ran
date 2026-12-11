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

#ifndef CUMAC_AIRAN_INFERENCE_SESSION_H_
#define CUMAC_AIRAN_INFERENCE_SESSION_H_

// cumac_ml::airan::InferenceSession: slot-based model inference with a bounded ring of slots in flight. Per slot the
// caller leases a ring entry, fills its metadata and writes its input tensors into the I/O arena, the session validates and
// freezes the metadata, launches the slot's GPU work (one CUDA graph) and records its completion event; collect() polls the
// event without blocking and validates the result.
//
//   initialize(config, spec)                   once: arena, ring, engine, graphs
//   per slot: acquire(slotId, &view)           lease a ring entry; BUSY when the ring is full
//             fill view.header->numRows, deadlineMonoNs, view.rows[], view.tensors[i].extent[0] = numRows
//             writeInput(lease, view.inputs[i], src, bytes)   per input tensor
//             setup(lease)                     validate and freeze the metadata
//             run(lease)                       Accepted -> ticket; Rejected -> cancel(lease);
//                                              Quarantined -> no ticket: close() and initialize() again
//             collect(ticket, &result)         NOT_READY / READY / EXPIRED / FAILED; in IoMode::Device the result
//                                              transfer after the event fired blocks
//             release(ticket) | expire(ticket)
//   close()
//
// Threading: one owner thread makes every call; the class is not thread-safe. initialize() makes a context of the device
// current on the calling thread (a current context of the device, for example a Green Context, stays current; otherwise
// the device's primary context); the thread must keep it current. Calls never wait for the GPU's queued work except
// initialize() and close(); in IoMode::Device writeInput(), run() and collect() use CUDA copies that complete before they
// return. Nothing aborts: every call returns a typed status.
//
// The slot calls are not Rule 3.1 critical-phase calls: run() records a CUDA event (cuEventRecord()) and, with
// LaunchMode::Direct, launches kernels one by one; collect() queries the event (cuEventQuery()).

#include <cstdint>
#include <memory>

#include <cuda.h>

#include "airanArena.h"
#include "airanTypes.h"

namespace cumac_ml::airan {

/// Platform services of a session; null members select the real ones. For tests.
struct SessionPlatform {
    ArenaPlatform arena{};
    uint64_t (*monotonicNs)() noexcept = nullptr;
};

class InferenceSession final {
public:
    InferenceSession();
    ~InferenceSession() noexcept;  ///< close() when still open; when its drain fails, leaks what the GPU may still use.
    InferenceSession(const InferenceSession&)            = delete;
    InferenceSession& operator=(const InferenceSession&) = delete;

    /** Replaces the platform services; ignored unless the session is new or closed. */
    void setPlatformForTesting(const SessionPlatform& platform) noexcept;

    /**
     * Validates the configuration and the model, then builds everything the slot path needs: the I/O arena, the ring, the
     * engine and the per-entry graphs. Blocks while it prepares.
     *
     * @return OK; INVALID_INPUT; INVALID_STATE when open already; UNSUPPORTED_PROFILE; IO_ERROR; CUDA_ERROR
     */
    [[nodiscard]] Status initialize(const SessionConfig& config, const ModelSpec& spec);

    /** FREE -> WRITING: leases a ring entry and lends its host metadata. BUSY when the ring is full. */
    [[nodiscard]] Status acquire(uint64_t slotId, HostSlotView* view);
    /** Writes input bytes into the leased entry's input region (`dst` inside it, `bytes` at most dst.lengthBytes). */
    [[nodiscard]] Status writeInput(const Lease& lease, Span dst, const void* src, uint64_t bytes);
    /** Validates the published metadata and freezes it: WRITING -> READY. After a failure the lease stays writable. */
    [[nodiscard]] Status setup(const Lease& lease);
    /**
     * Admission (deadline), metadata push, launch and completion event. Rejected enqueued nothing: cancel() the lease.
     * Quarantined means that the launch or the event record failed after the enqueue began: there is no ticket, the entry
     * is kept, and every later acquire() returns RECOVERY_REQUIRED; close() the session and initialize() it again before
     * submitting more slots.
     */
    [[nodiscard]] SubmitResult run(const Lease& lease);
    /** Releases a lease that was never enqueued. */
    [[nodiscard]] Status cancel(const Lease& lease);
    /**
     * Polls the slot's completion event without waiting for its GPU work (NOT_READY while it runs). Once the event fired,
     * the result block is read and validated: a CPU copy in IoMode::GdrCopy and IoMode::PinnedHost, a CUDA copy that
     * blocks until it completed in IoMode::Device. READY exposes the validated result in `view`.
     */
    [[nodiscard]] CollectResult collect(const Ticket& ticket, HostResultView* view);
    /** Discards a ticket; its entry is reused once its work completed. */
    [[nodiscard]] Status expire(const Ticket& ticket);
    /** Ends host use of an accepted result. */
    [[nodiscard]] Status release(const Ticket& ticket);
    /**
     * Stops admission, drains the stream and frees everything. Idempotent; blocks. When the drain fails nothing is freed
     * and CUDA_ERROR is returned: the session admits no slot and a later close() retries.
     *
     * @return OK; CUDA_ERROR when the drain failed; otherwise the I/O arena's teardown status (IO_ERROR or CUDA_ERROR when
     *         it could not free everything; the session is closed and the rest is leaked)
     */
    [[nodiscard]] Status close();

    [[nodiscard]] SessionStats getStats() const;
    [[nodiscard]] SessionMemoryInfo getMemoryInfo() const;
    /** The stream the slots run on (the caller's in StreamMode::CallerOwned); null when not open. */
    [[nodiscard]] CUstream stream() const noexcept;
    /** Version of the loaded model (from its SHA-256), echoed in every slot and result; 0 when not open. */
    [[nodiscard]] uint64_t modelVersion() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace cumac_ml::airan

#endif  // CUMAC_AIRAN_INFERENCE_SESSION_H_
