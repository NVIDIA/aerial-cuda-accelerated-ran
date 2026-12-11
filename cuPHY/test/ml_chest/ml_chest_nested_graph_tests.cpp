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

#include "ch_est/ml_chest/ml_chest_graph_mgr.hpp"
#include "ml_chest_dgl_test_kernel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <cuda.h>
#include <gtest/gtest.h>

namespace {

constexpr unsigned int NESTED_DEPTH = 4;
constexpr unsigned int WRITES_PER_PLAN = 2 * (NESTED_DEPTH + 1);
constexpr std::size_t WORDS_PER_PLAN = WRITES_PER_PLAN + 1;
constexpr std::size_t WORD_COUNT = MLBASED_MODEL_PLAN_COUNT * WORDS_PER_PLAN + 1;
constexpr unsigned int POISON = 0xa5a5a5a5U;

void checkCu(const CUresult status)
{
    if (status != CUDA_SUCCESS) {
        const char* message{};
        static_cast<void>(cuGetErrorString(status, &message));
        throw std::runtime_error(message != nullptr ? message : "CUDA Driver API failure");
    }
}

struct TestGraph final {
    CUgraph graph{};
    CUgraphExec exec{};

    TestGraph() { checkCu(cuGraphCreate(&graph, 0)); }
    TestGraph(const TestGraph&) = delete;
    TestGraph& operator=(const TestGraph&) = delete;
    TestGraph(TestGraph&&) = delete;
    TestGraph& operator=(TestGraph&&) = delete;
    ~TestGraph()
    {
        if (exec != nullptr) {
            static_cast<void>(cuGraphExecDestroy(exec));
        }
        static_cast<void>(cuGraphDestroy(graph));
    }
};

struct NodeSnapshot final {
    CUgraphNode node{};
    CUgraphNodeType type{};
    CUfunction function{};
    std::vector<CUgraphNode> dependencies;
    std::vector<NodeSnapshot> children;

    bool operator==(const NodeSnapshot&) const = default;
};

[[nodiscard]] std::vector<CUgraphNode> graphNodes(const CUgraph graph)
{
    std::size_t count{};
    checkCu(cuGraphGetNodes(graph, nullptr, &count));
    std::vector<CUgraphNode> nodes(count);
    checkCu(cuGraphGetNodes(graph, nodes.data(), &count));
    nodes.resize(count);
    std::sort(nodes.begin(), nodes.end(), std::less<CUgraphNode>{});
    return nodes;
}

[[nodiscard]] std::vector<NodeSnapshot> snapshot(const CUgraph graph)
{
    std::vector<NodeSnapshot> result;
    for (const CUgraphNode node : graphNodes(graph)) {
        NodeSnapshot entry{};
        entry.node = node;
        checkCu(cuGraphNodeGetType(node, &entry.type));
        std::size_t count{};
#if CUDA_VERSION >= 13000
        checkCu(cuGraphNodeGetDependencies(node, nullptr, nullptr, &count));
#else
        checkCu(cuGraphNodeGetDependencies(node, nullptr, &count));
#endif
        entry.dependencies.resize(count);
        if (count != 0) {
#if CUDA_VERSION >= 13000
            checkCu(cuGraphNodeGetDependencies(node, entry.dependencies.data(), nullptr, &count));
#else
            checkCu(cuGraphNodeGetDependencies(node, entry.dependencies.data(), &count));
#endif
            entry.dependencies.resize(count);
            std::sort(entry.dependencies.begin(), entry.dependencies.end(), std::less<CUgraphNode>{});
        }
        if (entry.type == CU_GRAPH_NODE_TYPE_KERNEL) {
            CUDA_KERNEL_NODE_PARAMS params{};
            checkCu(cuGraphKernelNodeGetParams(node, &params));
            entry.function = params.func;
        } else if (entry.type == CU_GRAPH_NODE_TYPE_GRAPH) {
            CUgraph child{};
            checkCu(cuGraphChildGraphNodeGetGraph(node, &child));
            entry.children = snapshot(child);
        }
        result.push_back(std::move(entry));
    }
    return result;
}

[[nodiscard]] CUgraphNode addSentinelNode(const CUgraph graph, const CUfunction function,
                                         CUdeviceptr input, CUdeviceptr output,
                                         const std::vector<CUgraphNode>& dependencies)
{
    void* arguments[] = {&input, &output};
    CUDA_KERNEL_NODE_PARAMS params{};
    params.func = function;
    params.gridDimX = params.gridDimY = params.gridDimZ = 1;
    params.blockDimX = params.blockDimY = params.blockDimZ = 1;
    params.kernelParams = arguments;
    CUgraphNode node{};
    checkCu(cuGraphAddKernelNode(&node, graph, dependencies.data(), dependencies.size(), &params));
    return node;
}

struct PlanFault final {
    CUgraphNodeType type{};
    unsigned int level{};
};

// Five graph levels form an ordered chain of ten writes per plan. Optional
// empty-node forks/joins check that dependency-only topology survives cloning.
void populatePlan(const CUgraph graph, const CUfunction function, const CUdeviceptr base,
                  const unsigned int depth, const bool emptyDependencies,
                  const PlanFault* const fault = nullptr)
{
    const unsigned int first = NESTED_DEPTH - depth + 1;
    CUgraphNode previous = addSentinelNode(graph, function,
        base + (first - 1) * sizeof(unsigned int), base + first * sizeof(unsigned int), {});
    if (emptyDependencies) {
        std::array<CUgraphNode, 2> fork{};
        for (CUgraphNode& node : fork) {
            checkCu(cuGraphAddEmptyNode(&node, graph, &previous, 1));
        }
        checkCu(cuGraphAddEmptyNode(&previous, graph, fork.data(), fork.size()));
    }
    if (fault != nullptr && fault->level == NESTED_DEPTH - depth) {
        // This graph is still owned by populatePlan's caller. Insert the fault
        // before AddChildGraphNode copies it into the parent.
        CUgraphNode faultNode{};
        CUcontext context{};
        checkCu(cuCtxGetCurrent(&context));
        if (fault->type == CU_GRAPH_NODE_TYPE_MEMSET) {
            CUDA_MEMSET_NODE_PARAMS params{};
            params.dst = base;
            params.elementSize = sizeof(unsigned int);
            params.width = params.height = 1;
            checkCu(cuGraphAddMemsetNode(&faultNode, graph, nullptr, 0, &params, context));
        } else if (fault->type == CU_GRAPH_NODE_TYPE_MEMCPY) {
            CUDA_MEMCPY3D params{};
            params.srcMemoryType = params.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            params.srcDevice = base;
            params.dstDevice = base + sizeof(unsigned int);
            params.WidthInBytes = sizeof(unsigned int);
            params.Height = params.Depth = 1;
            checkCu(cuGraphAddMemcpyNode(&faultNode, graph, nullptr, 0, &params, context));
        } else {
            throw std::invalid_argument("unsupported nested graph test fault type");
        }
    }
    if (depth != 0) {
        TestGraph child;
        populatePlan(child.graph, function, base, depth - 1, emptyDependencies, fault);
        CUgraphNode childNode{};
        checkCu(cuGraphAddChildGraphNode(&childNode, graph, &previous, 1, child.graph));
        previous = childNode;
        // AddChildGraphNode copies the child; only this temporary is owned here.
    }
    const unsigned int last = WRITES_PER_PLAN - (NESTED_DEPTH - depth);
    static_cast<void>(addSentinelNode(graph, function,
        base + (last - 1) * sizeof(unsigned int), base + last * sizeof(unsigned int), {previous}));
}

class NestedGraphTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        const CUresult init = cuInit(0);
        if (init == CUDA_ERROR_NO_DEVICE) {
            GTEST_SKIP() << "nested graph contract requires a CUDA device";
        }
        ASSERT_EQ(CUDA_SUCCESS, init);
        int count{};
        ASSERT_EQ(CUDA_SUCCESS, cuDeviceGetCount(&count));
        if (count == 0) {
            GTEST_SKIP() << "nested graph contract requires a CUDA device";
        }
        ASSERT_EQ(CUDA_SUCCESS, cuDeviceGet(&device_, 0));
        unsigned int flags{};
        int active{};
        ASSERT_EQ(CUDA_SUCCESS, cuDevicePrimaryCtxGetState(device_, &flags, &active));
        if (active == 0) {
            ASSERT_EQ(CUDA_SUCCESS, cuDevicePrimaryCtxSetFlags(device_,
                (flags & ~static_cast<unsigned int>(CU_CTX_SCHED_MASK)) | CU_CTX_SCHED_SPIN));
        } else {
            // Runtime kernel resolution may keep the primary context active
            // between tests. Do not reset it or overwrite another owner's flags.
            ASSERT_EQ(CU_CTX_SCHED_SPIN, flags & CU_CTX_SCHED_MASK)
                << "active primary context must already use spin scheduling";
        }
        ASSERT_EQ(CUDA_SUCCESS, cuCtxGetCurrent(&previousContext_));
        CUcontext context{};
        ASSERT_EQ(CUDA_SUCCESS, cuDevicePrimaryCtxRetain(&context, device_));
        retained_ = true;
        ASSERT_EQ(CUDA_SUCCESS, cuCtxSetCurrent(context));
        ASSERT_EQ(CUDA_SUCCESS, cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING));
        ASSERT_EQ(CUDA_SUCCESS, cuMemAlloc(&deviceWords_, WORD_COUNT * sizeof(unsigned int)));
        void* host{};
        ASSERT_EQ(CUDA_SUCCESS, cuMemAllocHost(&host, WORD_COUNT * sizeof(unsigned int)));
        hostWords_ = static_cast<unsigned int*>(host);
        ASSERT_EQ(cudaSuccess, mlbasedGetNestedGraphSentinelKernel(&sentinelFunction_));
    }

    void TearDown() override
    {
        if (retained_) {
            // Test-only: also drains work launched by the fire-and-forget kernel.
            EXPECT_EQ(CUDA_SUCCESS, cuCtxSynchronize());
        }
        if (hostWords_ != nullptr) {
            EXPECT_EQ(CUDA_SUCCESS, cuMemFreeHost(hostWords_));
        }
        if (deviceWords_ != 0) {
            EXPECT_EQ(CUDA_SUCCESS, cuMemFree(deviceWords_));
        }
        if (stream_ != nullptr) {
            EXPECT_EQ(CUDA_SUCCESS, cuStreamDestroy(stream_));
        }
        if (retained_) {
            EXPECT_EQ(CUDA_SUCCESS, cuCtxSetCurrent(previousContext_));
            EXPECT_EQ(CUDA_SUCCESS, cuDevicePrimaryCtxRelease(device_));
        }
    }

    [[nodiscard]] CUdeviceptr planBase(const std::size_t plan) const
    {
        return deviceWords_ + plan * WORDS_PER_PLAN * sizeof(unsigned int);
    }

    CUdevice device_{};
    CUcontext previousContext_{};
    bool retained_{};
    CUstream stream_{};
    CUdeviceptr deviceWords_{};
    unsigned int* hostWords_{};
    CUfunction sentinelFunction_{};
};

class NestedGraphReplayTest : public NestedGraphTest,
                              public ::testing::WithParamInterface<std::tuple<bool, bool, bool>> {};

struct ConstructorCase final {
    std::size_t capacity;
    std::size_t spanSize;
};

class NestedGraphConstructorTest : public NestedGraphTest,
    public ::testing::WithParamInterface<ConstructorCase> {};

TEST_P(NestedGraphConstructorTest, RejectsInvalidCapacityOrSpanWithValidPlans)
{
    std::array<TestGraph, MLBASED_MODEL_PLAN_COUNT> plans;
    std::array<CUgraph, MLBASED_MODEL_PLAN_COUNT> handles{};
    std::array<std::vector<NodeSnapshot>, MLBASED_MODEL_PLAN_COUNT> original{};
    for (std::size_t plan = 0; plan < plans.size(); ++plan) {
        CUdeviceptr input = planBase(plan);
        CUdeviceptr output = input + sizeof(unsigned int);
        void* arguments[] = {&input, &output};
        ASSERT_EQ(CUDA_SUCCESS, cuStreamBeginCapture(stream_, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        const CUresult launch = cuLaunchKernel(sentinelFunction_, 1, 1, 1, 1, 1, 1, 0,
                                              stream_, arguments, nullptr);
        CUgraph captured{};
        const CUresult capture = cuStreamEndCapture(stream_, &captured);
        const auto cleanup = gsl_lite::finally([&] {
            if (captured != nullptr) {
                EXPECT_EQ(CUDA_SUCCESS, cuGraphDestroy(captured));
            }
        });
        ASSERT_EQ(CUDA_SUCCESS, launch);
        ASSERT_EQ(CUDA_SUCCESS, capture);
        ASSERT_NE(nullptr, captured);
        // Transfer the capture to the owner; cleanup releases its old empty graph.
        std::swap(plans[plan].graph, captured);
        handles[plan] = plans[plan].graph;
        original[plan] = snapshot(handles[plan]);
    }
    // Backing storage and borrowed graph handles outlive every constructor.
    std::array<cuphyPuschRxChEstLaunchCfgs_t, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST + 1> configs{};
    const gsl_lite::span<cuphyPuschRxChEstLaunchCfgs_t> validConfigs{
        configs.data(), CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST};
    constexpr std::size_t MAX_CAPACITY = CUPHY_PUSCH_RX_CH_EST_ALL_ALGS_N_MAX_HET_CFGS;
    for (const std::size_t capacity : {std::size_t{1}, MAX_CAPACITY}) {
        ASSERT_NO_THROW((ch_est::MlBasedChestGraphMgr{capacity, handles}));
        ASSERT_NO_THROW((ch_est::MlBasedChestGraphNodes{validConfigs, capacity, handles}));
    }

    const auto [capacity, spanSize] = GetParam();
    const gsl_lite::span<cuphyPuschRxChEstLaunchCfgs_t> invalidConfigs{configs.data(), spanSize};
    EXPECT_THROW((ch_est::MlBasedChestGraphNodes{invalidConfigs, capacity, handles}), std::invalid_argument);
    if (spanSize == validConfigs.size()) {
        EXPECT_THROW((ch_est::MlBasedChestGraphMgr{capacity, handles}), std::invalid_argument);
    }
    EXPECT_NO_THROW((ch_est::MlBasedChestGraphNodes{validConfigs, 1, handles}));
    EXPECT_NO_THROW((ch_est::MlBasedChestGraphMgr{1, handles}));
    for (std::size_t plan = 0; plan < plans.size(); ++plan) {
        EXPECT_EQ(original[plan], snapshot(handles[plan]));
    }
}

INSTANTIATE_TEST_SUITE_P(CapacityAndSpanBounds, NestedGraphConstructorTest,
    ::testing::Values(
        ConstructorCase{0, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST},
        ConstructorCase{CUPHY_PUSCH_RX_CH_EST_ALL_ALGS_N_MAX_HET_CFGS + 1,
                        CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST},
        ConstructorCase{1, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST - 1},
        ConstructorCase{1, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST + 1}));

TEST_P(NestedGraphReplayTest, EnabledDisabledReenabledPreservesNestedTopologyAndWrites)
{
    const auto [deviceLaunch, emptyDependencies, firstOccasion] = GetParam();
    std::array<TestGraph, MLBASED_MODEL_PLAN_COUNT> plans;
    std::array<CUgraph, MLBASED_MODEL_PLAN_COUNT> planHandles{};
    std::array<std::vector<NodeSnapshot>, MLBASED_MODEL_PLAN_COUNT> original{};
    for (std::size_t plan = 0; plan < plans.size(); ++plan) {
        populatePlan(plans[plan].graph, sentinelFunction_, planBase(plan), NESTED_DEPTH, emptyDependencies);
        planHandles[plan] = plans[plan].graph;
        original[plan] = snapshot(planHandles[plan]);
    }
    {
        std::array<cuphyPuschRxChEstLaunchCfgs_t, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST> configs{};
        const std::size_t occasions = firstOccasion ? 1U : configs.size();
        ch_est::MlBasedChestGraphNodes nodes({configs.data(), occasions}, 1, planHandles);
        nodes.init();
        nodes.fullSlotPreLaunchIdx() = 0;
        TestGraph parent;
        CUDA_KERNEL_NODE_PARAMS emptyParams{};
        ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphySetEmptyKernelNodeParams(&emptyParams));
        std::vector<CUgraphNode> current, next;
        nodes.addKernelNodeToGraph(parent.graph, current, next, emptyParams);
        ASSERT_EQ(MLBASED_MODEL_PLAN_COUNT, next.size());
        EXPECT_EQ(occasions, current.size()); // One MMSE bank per ready occasion.
        for (const CUgraphNode branch : next) {
            const auto entries = snapshot(parent.graph);
            const auto found = std::find_if(entries.begin(), entries.end(),
                [branch](const NodeSnapshot& entry) { return entry.node == branch; });
            ASSERT_NE(found, entries.end());
            auto dependencies = current;
            std::sort(dependencies.begin(), dependencies.end(), std::less<CUgraphNode>{});
            EXPECT_EQ(dependencies, found->dependencies);
        }
        static_cast<void>(addSentinelNode(parent.graph, sentinelFunction_, deviceWords_,
            deviceWords_ + (WORD_COUNT - 1) * sizeof(unsigned int), next));
        const auto parentTopology = snapshot(parent.graph);
        const unsigned long long flags = deviceLaunch
            ? static_cast<unsigned long long>(CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH) : 0ULL;
        ASSERT_EQ(CUDA_SUCCESS, cuGraphInstantiate(&parent.exec, parent.graph, flags));

        TestGraph launcher;
        if (deviceLaunch) {
            CUfunction function{};
            ASSERT_EQ(cudaSuccess, mlbasedGetDglTestKernel(&function));
            void* arguments[] = {&parent.exec};
            CUDA_KERNEL_NODE_PARAMS params{};
            params.func = function;
            params.gridDimX = params.gridDimY = params.gridDimZ = 1;
            params.blockDimX = params.blockDimY = params.blockDimZ = 1;
            params.kernelParams = arguments;
            CUgraphNode node{};
            ASSERT_EQ(CUDA_SUCCESS, cuGraphAddKernelNode(&node, launcher.graph, nullptr, 0, &params));
            ASSERT_EQ(CUDA_SUCCESS, cuGraphInstantiate(&launcher.exec, launcher.graph, 0));
            ASSERT_EQ(CUDA_SUCCESS, cuGraphUpload(launcher.exec, stream_));
        }
        // Preload both parameter sets before replay. No graph construction or
        // capture occurs in the sequential status/launch loop below.
        nodes.setNodeStatus(ch_est::ChestCudaUtils::DisableAllNodes::TRUE, parent.exec);
        nodes.setNodeStatus(ch_est::ChestCudaUtils::DisableAllNodes::FALSE, parent.exec);
        ASSERT_EQ(CUDA_SUCCESS, cuGraphUpload(parent.exec, stream_));
        ASSERT_EQ(CUDA_SUCCESS, cuCtxSynchronize());

        constexpr std::array<bool, 5> enabled{true, false, false, true, true};
        constexpr std::array<unsigned int, 5> seeds{0, 17, 31, 43, 59};
        for (std::size_t phase = 0; phase < enabled.size(); ++phase) {
            SCOPED_TRACE(phase);
            std::fill_n(hostWords_, WORD_COUNT, POISON);
            for (std::size_t plan = 0; plan < plans.size(); ++plan) {
                hostWords_[plan * WORDS_PER_PLAN] = seeds[phase];
            }
            ASSERT_EQ(CUDA_SUCCESS, cuMemcpyHtoDAsync(deviceWords_, hostWords_,
                WORD_COUNT * sizeof(unsigned int), stream_));
            nodes.setNodeStatus(enabled[phase] ? ch_est::ChestCudaUtils::DisableAllNodes::FALSE
                                              : ch_est::ChestCudaUtils::DisableAllNodes::TRUE, parent.exec);
            // CUDA validates matching node types, insertion order and edges
            // recursively on each disabled/enabled child-graph parameter swap.
            ASSERT_EQ(CUDA_SUCCESS, cuGraphUpload(parent.exec, stream_));
            ASSERT_EQ(CUDA_SUCCESS, cuGraphLaunch(deviceLaunch ? launcher.exec : parent.exec, stream_));
            if (deviceLaunch) {
                ASSERT_EQ(CUDA_SUCCESS, cuCtxSynchronize()); // Test-only: wait for device-launched work.
            }
            ASSERT_EQ(CUDA_SUCCESS, cuMemcpyDtoHAsync(hostWords_, deviceWords_,
                WORD_COUNT * sizeof(unsigned int), stream_));
            ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream_));
            for (std::size_t plan = 0; plan < plans.size(); ++plan) {
                EXPECT_EQ(seeds[phase], hostWords_[plan * WORDS_PER_PLAN]);
                for (unsigned int word = 1; word <= WRITES_PER_PLAN; ++word) {
                    EXPECT_EQ(enabled[phase] ? seeds[phase] + word : POISON,
                              hostWords_[plan * WORDS_PER_PLAN + word]) << "plan " << plan << " word " << word;
                }
                EXPECT_EQ(original[plan], snapshot(planHandles[plan]));
            }
            EXPECT_EQ(seeds[phase] + 1, hostWords_[WORD_COUNT - 1]);
            EXPECT_EQ(parentTopology, snapshot(parent.graph));
        }
    }
    // Manager teardown must not destroy borrowed nested source handles.
    for (std::size_t plan = 0; plan < plans.size(); ++plan) {
        EXPECT_EQ(original[plan], snapshot(planHandles[plan]));
    }
}

INSTANTIATE_TEST_SUITE_P(HostAndDeviceParents, NestedGraphReplayTest,
                        // Empty nodes are supported on the host path, but are
                        // not in CUDA's documented device-graph node subset.
                        ::testing::Values(std::tuple{false, false, false},
                                          std::tuple{false, true, false},
                                          std::tuple{true, false, false},
                                          std::tuple{false, false, true},
                                          std::tuple{false, true, true},
                                          std::tuple{true, false, true}));

enum class Ce2LaunchDepth { host, device, nestedDevice };

class FallbackGraphReplayTest : public NestedGraphTest,
    public ::testing::WithParamInterface<Ce2LaunchDepth> {};

TEST_P(FallbackGraphReplayTest, ChangingOccasionsAndParametersPreservesRetainedMmseMlJoin)
{
    constexpr unsigned int OCCASIONS = 3;
    constexpr unsigned int FIRST_MODEL_WORD = 1 + 2 * OCCASIONS;
    constexpr unsigned int JOIN_WORD = FIRST_MODEL_WORD + 2 * MLBASED_MODEL_PLAN_COUNT;
    constexpr unsigned int INNER_STATUS_WORD = JOIN_WORD + 1;
    constexpr unsigned int OUTER_STATUS_WORD = JOIN_WORD + 2;
    constexpr unsigned int FIRST_SEED_WORD = OUTER_STATUS_WORD + 1;
    static_assert(OCCASIONS <= CUPHY_PUSCH_RX_MAX_N_TIME_CH_EST);
    static_assert(FIRST_SEED_WORD + OCCASIONS <= WORD_COUNT);
    const auto address = [&](const unsigned int word) {
        return deviceWords_ + word * sizeof(unsigned int);
    };

    std::array<TestGraph, MLBASED_MODEL_PLAN_COUNT> plans;
    std::array<CUgraph, MLBASED_MODEL_PLAN_COUNT> handles{};
    std::array<CUgraphNode, MLBASED_MODEL_PLAN_COUNT> planInputs{};
    for (unsigned int plan = 0; plan < plans.size(); ++plan) {
        const unsigned int first = FIRST_MODEL_WORD + 2 * plan;
        // Plan-graph parameters are fixed after capture: each branch reads one MMSE occasion.
        planInputs[plan] = addSentinelNode(plans[plan].graph, sentinelFunction_,
            address(1 + OCCASIONS + plan % OCCASIONS), address(first), {});
        static_cast<void>(addSentinelNode(plans[plan].graph, sentinelFunction_,
            address(first), address(first + 1), {planInputs[plan]}));
        handles[plan] = plans[plan].graph;
    }
    ch_est::MlBasedChestGraphMgr manager(OCCASIONS, handles);
    auto& nodes = manager.asChest();
    nodes.init();
    manager.fullSlotPreLaunchIdx() = 0;
    TestGraph stage;
    CUDA_KERNEL_NODE_PARAMS emptyParams{};
    ASSERT_EQ(CUPHY_STATUS_SUCCESS, cuphySetEmptyKernelNodeParams(&emptyParams));
    std::vector<CUgraphNode> current, next;
    nodes.addKernelNodeToGraph(stage.graph, current, next, emptyParams);
    ASSERT_EQ(MLBASED_MODEL_PLAN_COUNT, next.size());
    const auto mmseNodes = current;
    const auto topology = snapshot(stage.graph);
    ASSERT_FALSE(mmseNodes.empty());
    const auto firstMmse = std::find_if(topology.begin(), topology.end(),
        [&](const NodeSnapshot& candidate) { return candidate.node == mmseNodes.front(); });
    ASSERT_NE(firstMmse, topology.end());
    ASSERT_EQ(OCCASIONS, firstMmse->dependencies.size());
    for (const CUgraphNode mmse : mmseNodes) {
        const auto entry = std::find_if(topology.begin(), topology.end(),
            [mmse](const NodeSnapshot& candidate) { return candidate.node == mmse; });
        ASSERT_NE(entry, topology.end());
        EXPECT_EQ(firstMmse->dependencies, entry->dependencies);
    }
    for (const CUgraphNode branch : next) {
        const auto entry = std::find_if(topology.begin(), topology.end(),
            [branch](const NodeSnapshot& candidate) { return candidate.node == branch; });
        ASSERT_NE(entry, topology.end());
        auto dependencies = mmseNodes;
        std::sort(dependencies.begin(), dependencies.end(), std::less<CUgraphNode>{});
        EXPECT_EQ(dependencies, entry->dependencies);
    }
    const auto join = addSentinelNode(stage.graph, sentinelFunction_,
        address(1 + OCCASIONS), address(JOIN_WORD), next);
    const auto joinedTopology = snapshot(stage.graph);
    const auto joinEntry = std::find_if(joinedTopology.begin(), joinedTopology.end(),
        [join](const NodeSnapshot& candidate) { return candidate.node == join; });
    ASSERT_NE(joinEntry, joinedTopology.end());
    auto joinedBranches = next;
    std::sort(joinedBranches.begin(), joinedBranches.end(), std::less<CUgraphNode>{});
    EXPECT_EQ(joinedBranches, joinEntry->dependencies);

    // These fixed arrays and the fixture's device allocation remain alive until
    // all retained execs have been drained. No argument points into a temporary
    // tensor or resizable container; concurrent LS/MMSE destinations are disjoint.
    std::array<std::array<CUdeviceptr, 2>, OCCASIONS> primaryValues{}, mmseValues{};
    std::array<std::array<void*, 2>, OCCASIONS> primaryArgs{}, mmseArgs{};
    auto configs = manager.getLaunchCfgs();
    for (unsigned int occasion = 0; occasion < OCCASIONS; ++occasion) {
        primaryValues[occasion] = {address(0), address(1 + occasion)};
        mmseValues[occasion] = {address(1 + occasion), address(1 + OCCASIONS + occasion)};
        primaryArgs[occasion] = {&primaryValues[occasion][0], &primaryValues[occasion][1]};
        mmseArgs[occasion] = {&mmseValues[occasion][0], &mmseValues[occasion][1]};
    }
    // Model the fused LS bank with one synthetic heterogeneous configuration
    // per output. Both launch regions feed the same per-occasion MMSE bank.
    for (unsigned int instance = 0; instance < OCCASIONS; ++instance) {
        auto& config = configs[instance];
        config.nCfgs = instance == 0 ? OCCASIONS : 1U;
        for (unsigned int heterogeneous = 0; heterogeneous < OCCASIONS; ++heterogeneous) {
            auto& primary = config.cfgs[heterogeneous].kernelNodeParamsDriver;
            primary = emptyParams;
            primary.func = sentinelFunction_;
            primary.kernelParams = primaryArgs[heterogeneous].data();
            // Extra secondary configurations are no-ops; each occasion has
            // one genuine MMSE sentinel regardless of the LS bank's size.
            auto& mmse = config.cfgs[heterogeneous].kernelNodeParamsDriverSecond;
            mmse = emptyParams;
            if (heterogeneous == 0) {
                mmse.func = sentinelFunction_;
                mmse.kernelParams = mmseArgs[instance].data();
            }
        }
    }
    const bool deviceLaunch = GetParam() != Ce2LaunchDepth::host;
    const auto flags = deviceLaunch
        ? static_cast<unsigned long long>(CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH) : 0ULL;
    checkCu(cuGraphInstantiate(&stage.exec, stage.graph, flags));

    CUfunction launchFunction{};
    ASSERT_EQ(cudaSuccess, ml_based_get_checked_dgl_test_kernel(&launchFunction));
    const auto addLauncher = [&](const CUgraph graph, CUgraphExec target, CUdeviceptr status) {
        void* arguments[] = {&target, &status};
        CUDA_KERNEL_NODE_PARAMS params = emptyParams;
        params.func = launchFunction;
        params.kernelParams = arguments;
        CUgraphNode node{};
        checkCu(cuGraphAddKernelNode(&node, graph, nullptr, 0, &params));
    };
    TestGraph deviceRoot, hostLauncher;
    const auto drain = gsl_lite::finally([&] {
        EXPECT_EQ(CUDA_SUCCESS, cuCtxSynchronize()); // Test-only: drain descendants before graph teardown.
    });
    CUgraphExec launchExec = stage.exec;
    if (deviceLaunch) {
        if (GetParam() == Ce2LaunchDepth::nestedDevice) {
            // Phase 4 work-cancel=2: host launcher -> device root -> CE2 stage.
            addLauncher(deviceRoot.graph, stage.exec, address(INNER_STATUS_WORD));
            checkCu(cuGraphInstantiate(&deviceRoot.exec, deviceRoot.graph, flags));
            checkCu(cuGraphUpload(deviceRoot.exec, stream_));
            addLauncher(hostLauncher.graph, deviceRoot.exec, address(OUTER_STATUS_WORD));
        } else {
            addLauncher(hostLauncher.graph, stage.exec, address(OUTER_STATUS_WORD));
        }
        checkCu(cuGraphInstantiate(&hostLauncher.exec, hostLauncher.graph, 0));
        checkCu(cuGraphUpload(hostLauncher.exec, stream_));
        launchExec = hostLauncher.exec;
    }
    using Route = ch_est::MlBasedFullSlotRoute;
    struct Phase final {
        Route route;
        bool enabled;
        unsigned int activeOccasions;
        bool alternateInputs;
        unsigned int inputOffset;
        unsigned int seed;
    };
    constexpr std::array<Phase, 12> phases{{
        {Route::mlOnly,     true,  3, false, 0,   0},
        {Route::mlOnly,     true,  1, true,  1,  10},
        {Route::mlOnly,     true,  2, true,  2,  20},
        {Route::mmseThenMl, true,  2, true,  1,  30},
        {Route::mmseThenMl, true,  3, false, 2,  40},
        {Route::mmseThenMl, true,  1, true,  1,  50},
        {Route::mmseOnly,   true,  2, true,  2,  60},
        {Route::mmseOnly,   false, 3, false, 0,  70},
        {Route::mmseOnly,   true,  3, true,  1,  80},
        {Route::mlOnly,     true,  0, false, 2,  90},
        {Route::mmseThenMl, true,  3, true,  1, 100},
        {Route::mlOnly,     true,  3, false, 0,   0}}};
    // Apply both enabled and disabled branch states before replay.
    manager.setFullSlotRoute(Route::mmseThenMl);
    nodes.setNodeStatus(ch_est::ChestCudaUtils::DisableAllNodes::FALSE, stage.exec);
    nodes.setNodeStatus(ch_est::ChestCudaUtils::DisableAllNodes::TRUE, stage.exec);
    checkCu(cuGraphUpload(stage.exec, stream_));
    checkCu(cuCtxSynchronize());
    const std::array<CUgraphExec, 3> retainedExecs{stage.exec, deviceRoot.exec, hostLauncher.exec};
    const auto stageTopology = snapshot(stage.graph);
    std::array<unsigned int, WORD_COUNT> initialWords{};
    for (std::size_t phase = 0; phase < phases.size(); ++phase) {
        SCOPED_TRACE(phase);
        const auto [route, enabled, activeOccasions, alternateInputs, inputOffset, seed] = phases[phase];
        std::fill_n(hostWords_, WORD_COUNT, POISON);
        hostWords_[0] = seed;
        for (unsigned int occasion = 0; occasion < OCCASIONS; ++occasion) {
            hostWords_[1 + OCCASIONS + occasion] = seed + 20U;
            hostWords_[FIRST_SEED_WORD + occasion] = seed + 10U * (occasion + 1U);
            configs[occasion].nCfgs = occasion < activeOccasions ? 1U : 0U;
            primaryValues[occasion][0] = address(alternateInputs ? FIRST_SEED_WORD + occasion : 0);
            const unsigned int mmseInput = activeOccasions != 0
                ? (occasion + inputOffset) % activeOccasions : occasion;
            mmseValues[occasion][0] = address(1 + mmseInput);
        }
        // Switch between ordinary and remainder regions without rebuilding
        // the parent. Region one is selected only when its MMSE occasion exists.
        const uint32_t preLaunchIdx = activeOccasions > 1U && phase % 2U != 0U ? 1U : 0U;
        manager.fullSlotPreLaunchIdx() = preLaunchIdx;
        configs[preLaunchIdx].nCfgs = activeOccasions;
        std::array<unsigned int, WORD_COUNT> expected{};
        std::copy_n(hostWords_, WORD_COUNT, expected.begin());
        checkCu(cuMemcpyHtoDAsync(deviceWords_, hostWords_, WORD_COUNT * sizeof(unsigned int), stream_));
        manager.setFullSlotRoute(route);
        nodes.setNodeStatus(enabled ? ch_est::ChestCudaUtils::DisableAllNodes::FALSE
                                    : ch_est::ChestCudaUtils::DisableAllNodes::TRUE, stage.exec);
        checkCu(cuGraphUpload(stage.exec, stream_));
        checkCu(cuGraphLaunch(launchExec, stream_));
        checkCu(cuCtxSynchronize()); // Test-only: drain both levels of device-launched work.
        checkCu(cuMemcpyDtoH(hostWords_, deviceWords_, WORD_COUNT * sizeof(unsigned int)));
        const bool mmseEnabled = enabled && route != Route::mlOnly;
        const bool mlEnabled = enabled && route != Route::mmseOnly;
        for (unsigned int occasion = 0; occasion < OCCASIONS; ++occasion) {
            if (enabled && occasion < activeOccasions) {
                expected[1 + occasion] = seed + (alternateInputs ? 10U * (occasion + 1U) : 0U) + 1U;
            }
        }
        if (mmseEnabled) {
            for (unsigned int occasion = 0; occasion < activeOccasions; ++occasion) {
                const unsigned int input = (occasion + inputOffset) % activeOccasions;
                expected[1 + OCCASIONS + occasion] = expected[1 + input] + 1U;
            }
        }
        for (unsigned int plan = 0; plan < plans.size(); ++plan) {
            const unsigned int first = FIRST_MODEL_WORD + 2 * plan;
            if (mlEnabled) {
                const unsigned int input = expected[1 + OCCASIONS + plan % OCCASIONS];
                expected[first] = input + 1U;
                expected[first + 1] = input + 2U;
            }
        }
        expected[JOIN_WORD] = expected[1 + OCCASIONS] + 1U;
        if (deviceLaunch) {
            expected[OUTER_STATUS_WORD] = static_cast<unsigned int>(cudaSuccess);
        }
        if (GetParam() == Ce2LaunchDepth::nestedDevice) {
            expected[INNER_STATUS_WORD] = static_cast<unsigned int>(cudaSuccess);
        }
        // Compare every word, including inactive outputs and allocation guards.
        for (std::size_t word = 0; word < WORD_COUNT; ++word) {
            EXPECT_EQ(expected[word], hostWords_[word]) << "word " << word;
        }
        if (phase == 0) {
            std::copy_n(hostWords_, WORD_COUNT, initialWords.begin());
        } else if (phase + 1 == phases.size()) {
            EXPECT_TRUE(std::equal(initialWords.begin(), initialWords.end(), hostWords_));
        }
        EXPECT_EQ(retainedExecs, (std::array<CUgraphExec, 3>{stage.exec, deviceRoot.exec, hostLauncher.exec}));
        EXPECT_EQ(stageTopology, snapshot(stage.graph));
    }
    // Fixed two-write plans exercise child parameter refresh and route bypass,
    // not production planCount/active-list occupancy or tensor wrapper masking.
}

INSTANTIATE_TEST_SUITE_P(HostAndNestedDgl, FallbackGraphReplayTest,
    ::testing::Values(Ce2LaunchDepth::host, Ce2LaunchDepth::device, Ce2LaunchDepth::nestedDevice));

TEST_F(NestedGraphTest, RejectsUnsupportedNodesAtRootAndDeepInsideClones)
{
    for (const unsigned int depth : {0U, NESTED_DEPTH}) {
        for (const CUgraphNodeType type : {CU_GRAPH_NODE_TYPE_MEMSET, CU_GRAPH_NODE_TYPE_MEMCPY}) {
            SCOPED_TRACE(depth);
            SCOPED_TRACE(type);
            std::array<TestGraph, MLBASED_MODEL_PLAN_COUNT> plans;
            std::array<CUgraph, MLBASED_MODEL_PLAN_COUNT> handles{};
            std::array<std::vector<NodeSnapshot>, MLBASED_MODEL_PLAN_COUNT> original{};
            const PlanFault fault{.type = type, .level = depth};
            for (std::size_t plan = 0; plan < plans.size(); ++plan) {
                // Fail in the final plan, after earlier clones have been initialized.
                populatePlan(plans[plan].graph, sentinelFunction_, planBase(plan), NESTED_DEPTH, false,
                             plan + 1 == plans.size() ? &fault : nullptr);
                handles[plan] = plans[plan].graph;
                original[plan] = snapshot(handles[plan]);
            }
            EXPECT_THROW((ch_est::MlBasedChestGraphMgr{1, handles}), std::invalid_argument);
            for (std::size_t plan = 0; plan < plans.size(); ++plan) {
                EXPECT_EQ(original[plan], snapshot(handles[plan]));
            }
            // Prove a subsequent construction works without modifying any
            // borrowed embedded topology from the failed construction.
            std::array<TestGraph, MLBASED_MODEL_PLAN_COUNT> validPlans;
            std::array<CUgraph, MLBASED_MODEL_PLAN_COUNT> validHandles{};
            for (std::size_t plan = 0; plan < validPlans.size(); ++plan) {
                populatePlan(validPlans[plan].graph, sentinelFunction_, planBase(plan), NESTED_DEPTH, false);
                validHandles[plan] = validPlans[plan].graph;
            }
            EXPECT_NO_THROW((ch_est::MlBasedChestGraphMgr{1, validHandles}));
        }
    }
}

// MlBasedChestAdapter::checkPreviousRunComplete() treats the slot as complete once cuEventQuery on the completion
// event succeeds. The event is recorded by an event-record node at the join of every stream-mode slot executable
// (one event shared by all of them), so that is sound only if a launch makes the event pending at cuGraphLaunch, not
// when the join node executes: otherwise the query would report the previous, completed record while the new
// launch is still queued and setup() would overwrite the fixed staging block under it. Hold the caller stream
// behind a closed gate (the executable cannot start), launch executables shaped as the adapter's (child-graph
// branches joined by the event-record node), and require NOT_READY until the gate opens.
TEST_F(NestedGraphTest, SlotCompletionEventIsPendingFromLaunchUntilTheJoinExecutes)
{
    constexpr unsigned int kRounds = 4;
    CUevent completion{};
    ASSERT_EQ(CUDA_SUCCESS, cuEventCreate(&completion, CU_EVENT_DISABLE_TIMING));
    const auto destroyCompletion = gsl_lite::finally([&] {
        EXPECT_EQ(CUDA_SUCCESS, cuEventDestroy(completion));
    });
    CUstream release{};
    ASSERT_EQ(CUDA_SUCCESS, cuStreamCreate(&release, CU_STREAM_NON_BLOCKING));
    const auto destroyRelease = gsl_lite::finally([&] {
        EXPECT_EQ(CUDA_SUCCESS, cuStreamDestroy(release));
    });
    void* hostGate{};
    ASSERT_EQ(CUDA_SUCCESS, cuMemHostAlloc(&hostGate, sizeof(unsigned int), CU_MEMHOSTALLOC_DEVICEMAP));
    const auto freeGate = gsl_lite::finally([&] {
        EXPECT_EQ(CUDA_SUCCESS, cuMemFreeHost(hostGate));
    });
    CUdeviceptr gate{};
    ASSERT_EQ(CUDA_SUCCESS, cuMemHostGetDevicePointer(&gate, hostGate, 0));
    std::atomic_ref<unsigned int> gateValue{*static_cast<unsigned int*>(hostGate)};
    gateValue.store(0, std::memory_order_release);
    std::array<TestGraph, 2> branches;
    std::array<TestGraph, 2> slots;   // a one-branch and a two-branch slot executable sharing the event
    const auto drain = gsl_lite::finally([&] {
        // Host-mapped storage lets cleanup open every wait even if a graph
        // launch or the CUDA release write fails. Drain before graph teardown.
        gateValue.store(kRounds, std::memory_order_release);
        EXPECT_EQ(CUDA_SUCCESS, cuStreamSynchronize(release));
        EXPECT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream_));
    });
    for (std::size_t index = 0; index < branches.size(); ++index) {
        CUgraphNode empty{};
        ASSERT_EQ(CUDA_SUCCESS, cuGraphAddEmptyNode(&empty, branches[index].graph, nullptr, 0));
    }
    for (std::size_t index = 0; index < slots.size(); ++index) {
        std::vector<CUgraphNode> nodes(index + 1);
        for (std::size_t branch = 0; branch < nodes.size(); ++branch) {
            ASSERT_EQ(CUDA_SUCCESS, cuGraphAddChildGraphNode(&nodes[branch], slots[index].graph, nullptr, 0,
                                                             branches[branch].graph));
        }
        CUgraphNode join{};
        ASSERT_EQ(CUDA_SUCCESS, cuGraphAddEventRecordNode(&join, slots[index].graph, nodes.data(), nodes.size(), completion));
        ASSERT_EQ(CUDA_SUCCESS, cuGraphInstantiate(&slots[index].exec, slots[index].graph, 0));
    }
    // Warm launch: the event's latest record is complete before every gated launch below.
    ASSERT_EQ(CUDA_SUCCESS, cuGraphLaunch(slots[0].exec, stream_));
    ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream_));
    ASSERT_EQ(CUDA_SUCCESS, cuEventQuery(completion));
    for (unsigned int round = 1; round <= kRounds; ++round) {
        SCOPED_TRACE(round);
        ASSERT_EQ(CUDA_SUCCESS, cuStreamWaitValue32(stream_, gate, round, CU_STREAM_WAIT_VALUE_GEQ));
        ASSERT_EQ(CUDA_SUCCESS, cuGraphLaunch(slots[round % 2].exec, stream_));
        EXPECT_EQ(CUDA_ERROR_NOT_READY, cuEventQuery(completion)) << "gated slot executable reported complete";
        ASSERT_EQ(CUDA_SUCCESS, cuStreamWriteValue32(release, gate, round, 0));
        ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream_));
        EXPECT_EQ(CUDA_SUCCESS, cuEventQuery(completion));
    }
}

} // namespace
