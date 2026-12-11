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

#include <cstring>
#include <dlfcn.h>
#include <limits>

#include "ml_chest_runtime.h"

extern "C" void mlbasedTestFailSubmission(uint32_t plan);
extern "C" uint64_t mlbasedTestSubmissionCount();
extern "C" const char* mlbasedTestRealRuntimePath();

namespace {

// The test and adapter submit on the same owning host thread.
uint32_t failurePlan = std::numeric_limits<uint32_t>::max();
uint64_t submissionCount{};
using RunFunction = mlbasedStatus_t (*)(mlbasedHandle, cudaStream_t, uint32_t, uint32_t);

class RuntimeLibrary final {
public:
    RuntimeLibrary() : m_library{dlopen(ML_CHEST_REAL_RUNTIME_PATH, RTLD_NOW | RTLD_LOCAL)}
    {
        void* symbol = m_library != nullptr ? dlsym(m_library, "mlbasedRun") : nullptr;
        static_assert(sizeof(m_run) == sizeof(symbol));
        std::memcpy(&m_run, &symbol, sizeof(m_run));
    }
    ~RuntimeLibrary() noexcept
    {
        if (m_library != nullptr) {
            static_cast<void>(dlclose(m_library));
        }
    }
    RuntimeLibrary(const RuntimeLibrary&) = delete;
    RuntimeLibrary& operator=(const RuntimeLibrary&) = delete;

    [[nodiscard]] mlbasedStatus_t run(mlbasedHandle handle, cudaStream_t stream,
                                      uint32_t plan, uint32_t batch) const
    {
        // Retain the real runtime dependency under --as-needed. Its remaining
        // ABI symbols are resolved through this proxy's dependency scope.
        if (m_run == nullptr || mlbasedGetLastError(handle) == nullptr) {
            return MLBASED_STATUS_RUNTIME_ERROR;
        }
        return m_run(handle, stream, plan, batch);
    }

private:
    void* m_library{};
    RunFunction m_run{};
};

} // namespace

extern "C" void mlbasedTestFailSubmission(const uint32_t plan)
{
    failurePlan = plan;
}

extern "C" uint64_t mlbasedTestSubmissionCount()
{
    return submissionCount;
}

extern "C" const char* mlbasedTestRealRuntimePath()
{
    return ML_CHEST_REAL_RUNTIME_PATH;
}

extern "C" mlbasedStatus_t mlbasedRun(mlbasedHandle handle, cudaStream_t stream,
                                     uint32_t plan, uint32_t batch)
{
    // First use occurs during initialization warmup, before failure injection.
    static const RuntimeLibrary runtime;
    ++submissionCount;
    const auto status = runtime.run(handle, stream, plan, batch);
    if (status != MLBASED_STATUS_SUCCESS) return status;
    // Return failure after queuing real model work to exercise partial submission.
    return plan == failurePlan ? MLBASED_STATUS_RUNTIME_ERROR : MLBASED_STATUS_SUCCESS;
}
