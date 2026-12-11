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

// Host-only execution with real production selectors/kernel symbols. Driver submissions are intercepted;
// this checks catalog coverage and launch contracts, not GPU execution or numerical equivalence.
#include <cuda.h>
#include <cuda_runtime.h>
#include <iterator>
#include <cstdio>
#include <cstdlib>
#include <new>

namespace {
bool deny_allocations = false;
size_t resolutions = 0, attributes = 0, submissions = 0;
cudaError_t resolution_result = cudaSuccess;
CUresult attribute_result = CUDA_SUCCESS;
CUstream expected_stream = reinterpret_cast<CUstream>(0x1000);
int expected_batch = 0;
int expected_extent = 0;
const void* expected_g2_split_symbol = nullptr;

void require(bool condition, const char* message) {
    if (!condition) { std::fprintf(stderr, "%s\n", message); std::abort(); }
}

cudaError_t test_resolve(cudaFunction_t* function, const void* symbol) {
    ++resolutions;
    if (resolution_result == cudaSuccess) *function = reinterpret_cast<cudaFunction_t>(const_cast<void*>(symbol));
    return resolution_result;
}
CUresult test_attribute(CUfunction, CUfunction_attribute attribute, int bytes) {
    ++attributes;
    require(attribute == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES && bytes >= 0, "invalid smem attribute");
    return attribute_result;
}
CUresult test_launch(const CUlaunchConfig* config, CUfunction function, void** parameters, void**) {
    const int family = int(submissions++ % 4);
    require(function && parameters && config->hStream == expected_stream, "lost function/arguments/caller stream");
    require(config->gridDimX > 0 && config->gridDimY == 1 && config->gridDimZ == 1, "invalid grid");
    require(config->blockDimX > 0 && config->sharedMemBytes > 0, "invalid block/smem");
    bool pdl = false, cluster = false;
    for (unsigned i = 0; i < config->numAttrs; ++i) {
        const auto& attribute = config->attrs[i];
        if (attribute.id == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION)
            pdl = attribute.value.programmaticStreamSerializationAllowed != 0;
        else {
            require(!cluster, "duplicate cluster launch attribute");
            cluster = true;
            require(attribute.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, "unexpected launch attribute");
            require(attribute.value.clusterDim.x == 2 && attribute.value.clusterDim.y == 1
                    && attribute.value.clusterDim.z == 1, "lost cluster dimensions");
        }
    }
    require(pdl == (family != 0), "first family must wait for wrapper input; only successors are PDL");
    if (expected_extent == 1664 && expected_batch == 1) {
        if (family == 0) require(cluster, "G12 two-piece mode requires its dynamic cluster attribute");
        if (family == 1) {
            // G2's __cluster_dims__(2,1,1) fixes the cluster even if the redundant launch attribute is absent.
            // The GPU model test checks that compiled metadata; this interceptor must select the split symbol.
            require(function == reinterpret_cast<CUfunction>(const_cast<void*>(expected_g2_split_symbol)),
                    "H1664 B1 must select the statically clustered G2 split kernel");
            require(config->gridDimX == 2, "G2 split mode requires one two-CTA cluster for B1");
        }
    }
    if (family == 1) require(*static_cast<int*>(parameters[3]) == expected_batch, "G2 lost exact B");
    if (family == 3) require(*static_cast<int*>(parameters[7]) == expected_batch, "G4 lost exact B");
    return CUDA_SUCCESS;
}
} // namespace

#if !defined(__CUDA_ARCH__)
void* operator new(size_t size) {
    if (deny_allocations) std::abort();
    if (void* ptr = std::malloc(size ? size : 1)) return ptr;
    throw std::bad_alloc();
}
void* operator new[](size_t size) { return ::operator new(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, size_t) noexcept { std::free(ptr); }
#endif

// Include CUDA headers before intercepting their functions, so their declarations remain untouched.
#define cudaGetFuncBySymbol test_resolve
#define cuFuncSetAttribute test_attribute
#undef cuLaunchKernelEx
#define cuLaunchKernelEx test_launch
#include "plan_chain.h"
#include "ml_chest_model_g12.cu"
#include "ml_chest_model_g2.cu"
#include "ml_chest_model_k78.cu"
#include "ml_chest_model_g4.cu"
#undef cudaGetFuncBySymbol
#undef cuFuncSetAttribute
#undef cuLaunchKernelEx

namespace {
template <class T> T* fake_pointer() { return reinterpret_cast<T*>(0x10000); }

void catalog_test(int sms) {
    using namespace mlchest;
    using namespace mlchest_plan;
    Chain chain;
    static_assert(g2::cluster_x<g2split::SplitMode>() == 2, "G2 split mode fixes a two-CTA cluster");
    expected_g2_split_symbol = reinterpret_cast<const void*>(g2::g2_kernel<g2split::SplitMode, 4>);
    chain.hc.sms = sms;
    chain.hc.bw = sms / 2;
    chain.pg2 = fake_pointer<G2Params>();
    chain.p12.g1 = fake_pointer<G1Dev>();
    chain.p12.k2 = fake_pointer<K2Params>();
    chain.p78.p = fake_pointer<K78Host>();
    chain.p78.mode = k78::M_HSQRT;
    chain.pg4.p = fake_pointer<G4Host>();
    chain.pg4.mode = g4::M_SQRT;
    Bufs buffers;
    for (auto& ptr : buffers.p) ptr = fake_pointer<void>();
    buffers.km = fake_pointer<int2>();
    constexpr int extents[] = {192, 384, 768, 1664};
    // Above the short/wide boundary at every plan, and above the one-wave/partial-tail boundaries.
    const int capacity = g4::short_max_b(3) + 1;
    for (int extent : extents) {
        auto& plan = chain.plan[extent / 64];
        plan.km = buffers.km;
        plan.flags = fake_pointer<unsigned>();
        plan.g4desc = fake_pointer<g4::RaG4Desc>();
        plan.g4grid = sms;
        plan.g4items = g4::list_items(extent / 64, capacity, sms);
    }
    const size_t before_submissions = submissions;
    const size_t before_resolutions = resolutions, before_attributes = attributes;
    deny_allocations = true;
    for (int extent : extents)
        require(chain.prepare(buffers, capacity, extent, expected_stream) == cudaSuccess, "prepare failed");
    require(submissions == before_submissions, "prepare submitted GPU inference");
    chain.seal_prepared();
    const size_t prepared_count = chain.hc.count, prepared_resolutions = resolutions, prepared_attributes = attributes;
    const auto prepared_functions = chain.hc.functions;
    require(prepared_count > 20 && prepared_count <= mlc::kChainFunctionBound, "incomplete or overflowing catalog");
    require(resolutions - before_resolutions == prepared_count && attributes - before_attributes == prepared_count,
            "variant resolved or configured more than once");
    for (int extent : extents) {
        expected_extent = extent;
        for (int batch = 1; batch <= capacity; ++batch) {
            expected_batch = batch;
            require(chain.run(buffers, batch, extent, expected_stream, true) == cudaSuccess, "sealed catalog miss");
        }
    }
    require(chain.hc.count == prepared_count && resolutions == prepared_resolutions
            && attributes == prepared_attributes, "hot path changed the prepared catalog");
    for (size_t i = 0; i < chain.hc.functions.size(); ++i) {
        const auto& before = prepared_functions[i];
        const auto& after = chain.hc.functions[i];
        require(before.symbol == after.symbol && before.function == after.function && before.smem == after.smem,
                "hot path mutated a catalog entry");
    }
    require(submissions - before_submissions == std::size(extents) * 4 * capacity, "lost family submission");
    deny_allocations = false;
    // Fake device addresses were never owned; do not pass them to real cleanup APIs.
    chain.pg2 = nullptr;
    chain.p12 = G12Params{};
    chain.p78.p = nullptr;
    chain.pg4.p = nullptr;
    std::printf("prepared catalog: SMs=%d functions=%zu batches=%d PASS\n", sms, prepared_count, capacity);
}

// The catalog test above only checks that a launch is prepared and submitted for every batch: an instance whose planner warp
// writes the short G4 list above short_max_b(k) still launches (the wide G4 consumer then finds no items and writes nothing).
// Above short_max_b(k) samples_per_cta reaches cap_samples(k) on every SM count, so the instance of the cap (and its TAIL twin,
// same NSC) must be the one with the wide planner (wide_ns); k 26 (one sample per CTA) takes the WIDE twin instead.
void wide_planner_test() {
    using namespace mlchest;
    for (int k : {3, 6, 12}) {
        const int cap = g2::L64::cap_samples(k);
        require(cap > 1 && g2::wide_ns(k) == cap, "the capped G2 instance of a multi-wave plan grid lacks the wide planner");
        for (int sms : {48, 82, 132, 188})
            for (int batch : {g4::short_max_b(k) + 1, g4::short_max_b(k) + cap, 2 * g4::short_max_b(k) + 3})
                require(g2::samples_per_cta(batch, 64 * k, sms) == cap, "a batch above short_max_b(k) runs below the capped instance");
    }
    require(g2::L64::cap_samples(26) == 1 && g2::wide_ns(26) == 0, "k 26 above short_max_b(k) must take the WIDE twin");
    std::puts("wide planner selection PASS");
}

void failure_test() {
    mlc::HostCache cache;
    CUfunction function = nullptr;
    const void* symbol = fake_pointer<void>();
    resolution_result = cudaErrorInvalidDeviceFunction;
    require(mlc::resolve_function(&cache, symbol, 1024, function) == resolution_result && cache.count == 0,
            "resolution failure was cached");
    resolution_result = cudaSuccess;
    attribute_result = CUDA_ERROR_OUT_OF_MEMORY;
    require(mlc::resolve_function(&cache, symbol, 1024, function) == cudaErrorMemoryAllocation && cache.count == 0,
            "Driver attribute failure was lost/cached");
    attribute_result = CUDA_SUCCESS;
    require(mlc::resolve_function(&cache, symbol, 1024, function) == cudaSuccess, "successful preparation failed");
    cache.sealed = true;
    const auto before_resolutions = resolutions, before_attributes = attributes;
    deny_allocations = true;
    require(mlc::resolve_function(&cache, symbol, 2048, function) == cudaErrorInvalidDeviceFunction,
            "sealed cache permitted a new smem attribute");
    require(mlc::resolve_function(&cache, reinterpret_cast<const void*>(0x20000), 1024, function) == cudaErrorInvalidDeviceFunction,
            "sealed cache permitted a new function");
    require(resolutions == before_resolutions && attributes == before_attributes, "sealed failure called CUDA");
    deny_allocations = false;
    try {
        mlc::check(cudaErrorMemoryAllocation, "injected init failure");
        require(false, "CUDA init error did not throw");
    } catch (const mlc::CudaInitError& error) {
        require(error.status == cudaErrorMemoryAllocation, "typed init error lost its status");
    }
}
} // namespace

int main() {
    failure_test();
    wide_planner_test();
    for (int sms : {48, 82, 132}) catalog_test(sms);
    std::puts("prepared launch failure, allocation trap, exact-B, PDL, wide-planner and catalog tests PASS");
}
