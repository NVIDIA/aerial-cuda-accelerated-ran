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

#ifndef CUBB_TIMELINE_EVENTS_HPP_INCLUDED_
#define CUBB_TIMELINE_EVENTS_HPP_INCLUDED_

#include <cuda.h>

#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace cubb::timeline
{

/** Own imported CUDA events, including rollback of a partially opened set.
 *
 * Use from one host thread at a time. The CUDA context must outlive this object.
 * Explicit close() drains its owner context before the peer releases exports;
 * destruction provides non-throwing cleanup if initialization or a frame fails.
 */
class ImportedEvents final
{
public:
    ImportedEvents() = default;
    ImportedEvents(const ImportedEvents&) = delete;
    ImportedEvents& operator=(const ImportedEvents&) = delete;
    ImportedEvents(ImportedEvents&&) noexcept = default;
    ImportedEvents& operator=(ImportedEvents&&) noexcept = default;
    ~ImportedEvents() = default;

    /** Import in the current context; an exception releases every opened handle.
     * @param[in] handles Exported event handles from the peer.
     * @return An owning event set.
     * @throws std::runtime_error If context lookup or event import fails.
     */
    [[nodiscard]] static ImportedEvents open(std::span<const CUipcEventHandle> handles)
    {
        ImportedEvents result;
        if(handles.empty())
        {
            return result;
        }
        check(cuCtxGetCurrent(&result.context_));
        if(result.context_ == nullptr)
        {
            throw std::runtime_error("timeline event import requires a current CUDA context");
        }
        result.events_.reserve(handles.size());
        for(const auto& handle : handles)
        {
            CUevent event{};
            check(cuIpcOpenEventHandle(&event, handle));
            EventOwner owner(event, Destroy{result.context_});
            result.events_.push_back(std::move(owner));
        }
        return result;
    }

    /** Drain the owner context and destroy imported events before exporter shutdown.
     * @throws std::runtime_error If context binding, synchronization or destruction fails.
     */
    void close()
    {
        if(empty())
        {
            return;
        }
        ContextScope scope(context_);
        check(cuCtxSynchronize());
        for(auto& event : events_)
        {
            if(event)
            {
                check(cuEventDestroy(event.get()));
                (void)event.release();
            }
        }
        events_.clear();
    }

    /** @return Whether no events are owned. */
    [[nodiscard]] bool empty() const noexcept { return events_.empty(); }
    /** @return Number of imported slot events. */
    [[nodiscard]] std::size_t size() const noexcept { return events_.size(); }
    /** @return Slot-zero event; requires a nonempty set. */
    [[nodiscard]] CUevent front() const noexcept { return events_.front().get(); }
    /** @param[in] index Physical slot index, less than size().
     * @return Borrowed event handle, valid until close() or destruction.
     */
    [[nodiscard]] CUevent operator[](std::size_t index) const noexcept { return events_[index].get(); }

private:
    static void check(CUresult status)
    {
        if(status != CUDA_SUCCESS)
        {
            throw std::runtime_error("timeline CUDA event operation failed: " +
                                     std::to_string(static_cast<int>(status)));
        }
    }

    class ContextScope final
    {
    public:
        explicit ContextScope(CUcontext context) { check(cuCtxPushCurrent(context)); }
        ~ContextScope() noexcept
        {
            CUcontext previous{};
            (void)cuCtxPopCurrent(&previous);
        }
        ContextScope(const ContextScope&) = delete;
        ContextScope& operator=(const ContextScope&) = delete;
        ContextScope(ContextScope&&) = delete;
        ContextScope& operator=(ContextScope&&) = delete;
    };

    struct Destroy final
    {
        CUcontext context{};
        void operator()(CUevent event) const noexcept
        {
            if(cuCtxPushCurrent(context) == CUDA_SUCCESS)
            {
                (void)cuEventDestroy(event);
                CUcontext previous{};
                (void)cuCtxPopCurrent(&previous);
            }
        }
    };
    using EventOwner = std::unique_ptr<std::remove_pointer_t<CUevent>, Destroy>;

    CUcontext context_{};
    std::vector<EventOwner> events_;
};

} // namespace cubb::timeline

#endif // CUBB_TIMELINE_EVENTS_HPP_INCLUDED_
