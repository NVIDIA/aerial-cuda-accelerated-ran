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

// Verify that SM diagnostics preserve sparse physical IDs and count each
// worker/SM association once, including duplicate samples and large worker IDs.
// Runs on the CPU without CUDA or a GPU.

#include "sm_id_diagnostics.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

/**
 * Fail the current test case when a condition does not hold.
 *
 * @param[in] condition Result of the checked expression.
 * @param[in] message Failure description reported to stderr by main.
 * @throws std::runtime_error If condition is false.
 */
void require(bool condition, const char* message)
{
    if(!condition)
    {
        throw std::runtime_error(message);
    }
}

/**
 * Check that contiguous physical SM IDs keep every worker association.
 *
 * @throws std::runtime_error If an association is missing or wrong.
 */
void checkContiguousIds()
{
    cubb::diagnostics::WorkersPerSm workers;
    const std::array<std::uint32_t, 4> first{0, 1, 2, 3};
    const std::array<std::uint32_t, 2> second{1, 3};
    cubb::diagnostics::addWorkerSmIds(workers, 0, first);
    cubb::diagnostics::addWorkerSmIds(workers, 1, second);
    require(workers.size() == 4, "Contiguous physical IDs must be preserved");
    require(workers.at(0) == std::set<std::size_t>{0}, "SM 0 has the wrong worker");
    require(workers.at(1) == std::set<std::size_t>{0, 1}, "SM 1 must retain both workers");
    require(workers.at(2) == std::set<std::size_t>{0}, "SM 2 has the wrong worker");
    require(workers.at(3) == std::set<std::size_t>{0, 1}, "SM 3 must retain both workers");
}

/**
 * Check that sparse and very large physical SM IDs are stored without remapping.
 *
 * @throws std::runtime_error If an ID is remapped or an association is counted twice.
 */
void checkSparsePartitionIds()
{
    // These physical IDs cannot index an eight-SM client's visible-size vector.
    constexpr auto highestSmId = std::numeric_limits<std::uint32_t>::max();
    const std::array<std::uint32_t, 4> first{74, 79, 74, highestSmId};
    const std::array<std::uint32_t, 3> second{79, 1000000, 79};
    cubb::diagnostics::WorkersPerSm workers;
    cubb::diagnostics::addWorkerSmIds(workers, 0, first);
    cubb::diagnostics::addWorkerSmIds(workers, 1, second);
    cubb::diagnostics::addWorkerSmIds(workers, 0, first);

    require(workers.size() == 4, "Storage must depend on observed IDs, not the largest ID");
    require(workers.begin()->first == 74 && workers.rbegin()->first == highestSmId,
            "Sparse physical IDs must retain their original values and order");
    require(!workers.contains(0), "Partition-local IDs must not replace physical IDs");
    require(workers.at(74) == std::set<std::size_t>{0}, "SM 74 has the wrong worker");
    require(workers.at(79) == std::set<std::size_t>{0, 1}, "Shared SM must retain both workers");
    require(workers.at(1000000) == std::set<std::size_t>{1}, "High SM ID has the wrong worker");
    require(workers.at(highestSmId) == std::set<std::size_t>{0}, "Maximum SM ID must be supported");

    std::array<std::size_t, 2> totals{};
    std::size_t memberships = 0;
    for(const auto& [smId, assignedWorkers] : workers)
    {
        static_cast<void>(smId);
        memberships += assignedWorkers.size();
        for(const auto worker : assignedWorkers)
        {
            ++totals.at(worker);
        }
    }
    require(totals == std::array<std::size_t, 2>{3, 2},
            "Repeated samples must count each worker/SM association only once");
    require(memberships == 5, "Aggregate worker/SM membership count is incorrect");
}

/**
 * Check empty samples and worker indices beyond an integer mask width.
 *
 * @throws std::runtime_error If an empty sample adds entries or a worker index is lost.
 */
void checkEmptyAndLargeWorkerIndices()
{
    cubb::diagnostics::WorkersPerSm workers;
    cubb::diagnostics::addWorkerSmIds(workers, 0, {});
    require(workers.empty(), "An empty sample must not create SM entries");
    const std::array<std::uint32_t, 1> sample{79};
    cubb::diagnostics::addWorkerSmIds(workers, 0, sample);
    cubb::diagnostics::addWorkerSmIds(workers, 64, sample);
    require(workers.at(79) == std::set<std::size_t>{0, 64},
            "Worker indices must not be limited by an integer mask width");
}

} // namespace

/**
 * Run all SM ID diagnostics checks.
 *
 * @return 0 when every check passes, 1 when any check fails.
 */
int main()
{
    try
    {
        checkContiguousIds();
        checkSparsePartitionIds();
        checkEmptyAndLargeWorkerIndices();
        std::cout << "SM ID diagnostics tests passed\n";
        return 0;
    }
    catch(const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
