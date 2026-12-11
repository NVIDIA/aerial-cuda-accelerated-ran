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

// Real PlanModel, loader, packers and resource owners; only Driver calls and family
// preparation are intercepted. This executable performs no GPU inference.
#include <cuda.h>
#include <cuda_runtime.h>
#include "ml_chest_test_allocation.hpp"
#include "ml_chest_embedded_weights.h"

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::abort();
    }
}

const CUstream expected_stream = reinterpret_cast<CUstream>(0x1000);
const CUstream snapshot_stream = reinterpret_cast<CUstream>(0x3000);
const CUcontext expected_context = reinterpret_cast<CUcontext>(0x2000);
enum class Operation { allocation, copy, zero, synchronize };
struct Allocation {
    CUdeviceptr ptr{};
    std::size_t bytes{};
    bool live{false};
    bool pending{false};
};
struct Probe {
    std::array<Allocation, 256> allocations{};
    std::array<int, 4> calls{};
    Operation fail_operation{Operation::allocation};
    int fail_at{};
    int deny_after_allocation{};
    bool deny_after_directory{false};
    bool invalid_numerics{false};
    bool fired{false};
    int acquired{};
    int freed{};
    int context_depth{};
    int preparations{};
    // The Driver can report an unset policy outside the named enum values.
    int initial_policy{-1};
    int policy{initial_policy};
    int saved_policy{};
    bool snapshot_live{false};
    bool init_stream_retired{false}; //!< Successful initialization no longer borrows its caller's stream.
    int fail_snapshot_step{};
    char directory[128]{};
} probe;

bool fail(Operation operation)
{
    const int call = ++probe.calls[static_cast<std::size_t>(operation)];
    if (operation == probe.fail_operation && call == probe.fail_at) {
        probe.fired = true;
        return true;
    }
    return false;
}

void require_stream(CUstream stream)
{
    require(stream == expected_stream, "init did not preserve the explicit caller stream");
    require(probe.context_depth > 0, "Driver operation outside the model context");
}

Allocation& allocation_for(CUdeviceptr ptr, std::size_t bytes)
{
    for (auto& allocation : probe.allocations) {
        if (allocation.live && ptr >= allocation.ptr && ptr - allocation.ptr <= allocation.bytes
            && bytes <= allocation.bytes - (ptr - allocation.ptr)) {
            return allocation;
        }
    }
    require(false, "access to unowned device storage");
    return probe.allocations[0];
}

CUresult test_alloc(CUdeviceptr* ptr, std::size_t bytes)
{
    require(probe.context_depth > 0 && bytes > 0, "invalid device allocation context/size");
    if (fail(Operation::allocation)) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    require(probe.acquired < static_cast<int>(probe.allocations.size()), "allocation ledger overflow");
    auto& allocation = probe.allocations[static_cast<std::size_t>(probe.acquired++)];
    allocation = {0x100000000ULL + static_cast<CUdeviceptr>(probe.acquired) * 0x4000000ULL, bytes, true, false};
    *ptr = allocation.ptr;
    if (probe.acquired == probe.deny_after_allocation) {
        allocation_probe::deny = true;
    }
    return CUDA_SUCCESS;
}

CUresult test_free(CUdeviceptr ptr)
{
    require(probe.context_depth > 0, "device free outside model context");
    auto& allocation = allocation_for(ptr, 0);
    require(ptr == allocation.ptr, "free of interior pointer");
    require(!allocation.pending, "device free before pending init work was drained");
    allocation.live = false;
    ++probe.freed;
    return CUDA_SUCCESS;
}

CUresult test_copy(CUdeviceptr dst, const void* src, std::size_t bytes, CUstream stream)
{
    require_stream(stream);
    require(src != nullptr, "null upload source");
    if (fail(Operation::copy)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    allocation_for(dst, bytes).pending = true;
    return CUDA_SUCCESS;
}

CUresult test_zero(CUdeviceptr dst, unsigned char, std::size_t bytes, CUstream stream)
{
    require_stream(stream);
    if (fail(Operation::zero)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    allocation_for(dst, bytes).pending = true;
    return CUDA_SUCCESS;
}

CUresult test_synchronize(CUstream stream)
{
    require_stream(stream);
    require(!probe.init_stream_retired, "model teardown reused the completed initialization stream");
    if (fail(Operation::synchronize)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (auto& allocation : probe.allocations) {
        allocation.pending = false;
    }
    return CUDA_SUCCESS;
}

CUresult test_stream_context(CUstream stream, CUcontext* context)
{
    require(stream == expected_stream, "wrong init stream context query");
    *context = expected_context;
    return CUDA_SUCCESS;
}
CUresult test_push(CUcontext context)
{
    require(context == expected_context, "wrong model context");
    ++probe.context_depth;
    return CUDA_SUCCESS;
}
CUresult test_pop(CUcontext* context)
{
    require(probe.context_depth > 0, "unbalanced context pop");
    --probe.context_depth;
    *context = expected_context;
    return CUDA_SUCCESS;
}
CUresult test_current(CUcontext* context) { *context = expected_context; return CUDA_SUCCESS; }
CUresult test_device(CUdevice* device) { *device = 0; return CUDA_SUCCESS; }
CUresult test_device_attribute(int* value, CUdevice_attribute attribute, CUdevice)
{
    require(attribute == CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, "unexpected device attribute");
    *value = 82;
    return CUDA_SUCCESS;
}
CUresult test_affinity(CUexecAffinityParam*, CUexecAffinityType) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult test_resource(CUcontext, CUdevResource*, CUdevResourceType) { return CUDA_ERROR_NOT_SUPPORTED; }
CUresult test_stream_create(CUstream* stream, unsigned flags)
{
    require(probe.context_depth > 0 && flags == CU_STREAM_NON_BLOCKING, "invalid snapshot stream creation");
    require(!probe.snapshot_live, "attribute snapshot stream leaked");
    if (probe.fail_snapshot_step == 1) return CUDA_ERROR_INVALID_VALUE;
    probe.snapshot_live = true;
    *stream = snapshot_stream;
    return CUDA_SUCCESS;
}
CUresult test_stream_destroy(CUstream stream)
{
    require(stream == snapshot_stream && probe.snapshot_live, "invalid snapshot stream destruction");
    probe.snapshot_live = false;
    return CUDA_SUCCESS;
}
CUresult test_copy_attributes(CUstream destination, CUstream source)
{
    require(probe.context_depth > 0 && probe.snapshot_live, "invalid stream attribute snapshot");
    if (destination == snapshot_stream && source == expected_stream) {
        if (probe.fail_snapshot_step == 2) return CUDA_ERROR_INVALID_VALUE;
        probe.saved_policy = probe.policy;
    } else {
        require(destination == expected_stream && source == snapshot_stream, "wrong stream attribute restore");
        probe.policy = probe.saved_policy;
    }
    return CUDA_SUCCESS;
}
CUresult test_set_attribute(CUstream stream, CUstreamAttrID id, const CUstreamAttrValue* value)
{
    require_stream(stream);
    require(id == CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY, "unexpected stream attribute");
    require(value->syncPolicy >= CU_SYNC_POLICY_AUTO && value->syncPolicy <= CU_SYNC_POLICY_BLOCKING_SYNC,
            "attempt to set an inherited/unset stream policy");
    if (probe.fail_snapshot_step == 3) return CUDA_ERROR_INVALID_VALUE;
    probe.policy = value->syncPolicy;
    return CUDA_SUCCESS;
}
CUresult test_error_string(CUresult, const char** message)
{
    *message = "injected Driver failure";
    return CUDA_SUCCESS;
}
char* test_mkdtemp(char* path)
{
    char* result = ::mkdtemp(path);
    require(result != nullptr, "fixture cannot create staging directory");
    std::snprintf(probe.directory, sizeof(probe.directory), "%s", result);
    if (probe.deny_after_directory) {
        allocation_probe::deny = true;
    }
    return result;
}

std::array<std::vector<unsigned char>, 3> weights;
}

// Include CUDA/system declarations first, then intercept only the production TU.
#undef cuMemAlloc
#define cuMemAlloc test_alloc
#undef cuMemFree
#define cuMemFree test_free
#undef cuMemcpyHtoDAsync
#define cuMemcpyHtoDAsync test_copy
#undef cuMemsetD8Async
#define cuMemsetD8Async test_zero
#define cuStreamSynchronize test_synchronize
#define cuStreamGetCtx test_stream_context
#undef cuCtxPushCurrent
#define cuCtxPushCurrent test_push
#undef cuCtxPopCurrent
#define cuCtxPopCurrent test_pop
#define cuCtxGetCurrent test_current
#define cuCtxGetDevice test_device
#define cuDeviceGetAttribute test_device_attribute
#define cuCtxGetExecAffinity test_affinity
#define cuCtxGetDevResource test_resource
#define cuStreamCreate test_stream_create
#undef cuStreamDestroy
#define cuStreamDestroy test_stream_destroy
#define cuStreamCopyAttributes test_copy_attributes
#define cuStreamSetAttribute test_set_attribute
#define cuGetErrorString test_error_string
#define mkdtemp test_mkdtemp
#define MLC_SPLIT_UNITS 1
#include "ml_chest_model.cu"
#undef cuMemAlloc
#undef cuMemFree
#undef cuMemcpyHtoDAsync
#undef cuMemsetD8Async
#undef cuStreamSynchronize
#undef cuStreamGetCtx
#undef cuCtxPushCurrent
#undef cuCtxPopCurrent
#undef cuCtxGetCurrent
#undef cuCtxGetDevice
#undef cuDeviceGetAttribute
#undef cuCtxGetExecAffinity
#undef cuCtxGetDevResource
#undef cuStreamCreate
#undef cuStreamDestroy
#undef cuStreamCopyAttributes
#undef cuStreamSetAttribute
#undef cuGetErrorString
#undef mkdtemp

namespace mlbased {
EmbeddedBlob embeddedParamsBin() { return {weights[0].data(), weights[0].size()}; }
EmbeddedBlob embeddedParamsIdx() { return {weights[1].data(), weights[1].size()}; }
EmbeddedBlob embeddedHcNumerics()
{
    static constexpr unsigned char invalid[] =
        "{\"sites\": {\"dec_stages.2.up.skip_norm\": {\"mode\": \"invalid\"}}}";
    if (probe.invalid_numerics) {
        return {invalid, sizeof(invalid) - 1};
    }
    return {weights[2].data(), weights[2].size()};
}
}

namespace {
cudaError_t prepare_family(const mlc::LaunchCtx& context)
{
    require(context.hc && context.hc->prepare_only, "unexpected inference submission in init fixture");
    ++probe.preparations;
    return cudaSuccess;
}
}

// Family catalog coverage is tested separately by ml_chest_prepared_launch_tests.
int mlc_fam_g2_clusters(int sms, mlc::HostCache*) { return sms / 2; }
cudaError_t mlc_fam_g12(const mlchest::G12Params&, const mlchest::G12Bufs& b,
                      int, int, cudaStream_t, bool, const mlchest::G12Opt*) { return prepare_family(b.lx); }
cudaError_t mlc_fam_g2(const mlchest::G2Params*, const mlchest::G2Bufs& b,
                     int, int, cudaStream_t, bool, int, int) { return prepare_family(b.lx); }
cudaError_t mlc_fam_k78(const mlchest::K78Dev&, const mlchest::K78Bufs& b,
                      int, int, cudaStream_t, bool, const mlchest::K78Opt*) { return prepare_family(b.lx); }
cudaError_t mlc_fam_g4(const mlchest::G4Host*, const mlchest::G4Bufs& b,
                     int, int, cudaStream_t, bool, unsigned) { return prepare_family(b.lx); }

namespace {
using mlbased::ModelStatus;

void load_weights(const char* directory)
{
    const char* names[] = {"params.bin", "params.idx", "hc_numerics.json"};
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const std::string path = std::string(directory) + "/" + names[i];
        std::FILE* file = std::fopen(path.c_str(), "rb");
        require(file != nullptr, "cannot open test weights; supply the hydrated weights directory");
        require(std::fseek(file, 0, SEEK_END) == 0, "cannot size test weights");
        const long size = std::ftell(file);
        require(size > 0 && std::fseek(file, 0, SEEK_SET) == 0, "invalid test weight file");
        weights[i].resize(static_cast<std::size_t>(size));
        require(std::fread(weights[i].data(), 1, weights[i].size(), file) == weights[i].size(), "short test weight read");
        require(std::fclose(file) == 0, "test weight close failed");
    }
}

void require_directory_removed()
{
    struct stat status{};
    require(probe.directory[0] && ::stat(probe.directory, &status) != 0 && errno == ENOENT,
            "PlanModel leaked its staged parameters");
}

void require_balanced()
{
    require(probe.acquired == probe.freed, "unbalanced device allocations/frees");
    require(probe.context_depth == 0, "context stack leaked");
    require(probe.policy == probe.initial_policy, "caller stream policy was not restored");
    require(!probe.snapshot_live, "attribute snapshot stream leaked");
    for (const auto& allocation : probe.allocations) {
        require(!allocation.live && !allocation.pending, "device resource or pending init work leaked");
    }
}

void require_not_ready(mlbased::IModel& model)
{
    mlbasedModelInfo info{};
    mlbasedWrapperHints hints{};
    __half* in = nullptr;
    __half* out = nullptr;
    uint32_t* flags = nullptr;
    require(model.getModelInfo(info) == ModelStatus::kInvalidArgument, "failed model published model info");
    for (uint32_t plan = 0; plan < MLBASED_MODEL_PLAN_COUNT; ++plan) {
        require(model.getBuffers(plan, &in, &out, &flags) == ModelStatus::kInvalidArgument,
                "failed model published buffers");
        require(model.getWrapperHints(plan, hints) == ModelStatus::kInvalidArgument, "failed model published hints");
        require(model.enqueue(expected_stream, plan, 1) == ModelStatus::kInvalidArgument, "failed model accepted enqueue");
    }
}

std::array<int, 4> run_case(ModelStatus expected, bool retry = true,
                          const char* data_error = "g4: clamp mode")
{
    const mlbasedStaticConfig config{sizeof(mlbasedStaticConfig), MLBASED_MUX_CDM, 1};
    mlbased::PlanModel model;
    require(model.configure(config) == ModelStatus::kSuccess, "configure failed");
    const ModelStatus status = model.initialize(expected_stream);
    allocation_probe::deny = false;
    if (status != expected) {
        std::fprintf(stderr, "initialize status=%u expected=%u: %s\n", static_cast<unsigned>(status),
                     static_cast<unsigned>(expected), model.getLastError());
        std::abort();
    }
    require_directory_removed();
    const auto calls = probe.calls;
    if (expected != ModelStatus::kSuccess) {
        require(model.getLastError()[0] != '\0', "init failure lost its diagnostic");
        if (expected == ModelStatus::kCudaError) {
            require(probe.fired && probe.acquired > 0, "CUDA failure was not injected after partial allocation");
            require(std::strstr(model.getLastError(), "injected Driver failure") != nullptr
                    || std::strstr(model.getLastError(), "CUDA status") != nullptr, "typed CUDA failure was lost");
        }
        if (expected == ModelStatus::kRuntimeError) {
            require(std::strstr(model.getLastError(), "host allocation failed") != nullptr,
                    "bad_alloc was not mapped to runtime error");
        }
        if (expected == ModelStatus::kModelDataError) {
            require(probe.acquired > 0 && std::strstr(model.getLastError(), data_error) != nullptr,
                    "real packer runtime_error was not exercised after partial allocation");
        }
        require_balanced();
        require_not_ready(model);
        if (retry) {
            probe.fail_at = 0;
            probe.deny_after_allocation = 0;
            probe.deny_after_directory = false;
            probe.invalid_numerics = false;
            require(model.initialize(expected_stream) == ModelStatus::kSuccess, "failed init was not retryable");
            require_directory_removed();
        }
    }
    if (expected == ModelStatus::kSuccess || retry) {
        mlbasedModelInfo info{};
        require(model.getModelInfo(info) == ModelStatus::kSuccess && info.batch_capacity == 1,
                "successful init did not publish readiness");
        require(probe.preparations >= 16, "init did not prepare all four plans/families");
        probe.init_stream_retired = true;
    }
    return calls;
}

struct WeightRange {
    std::size_t offset;
    std::size_t bytes;
};

WeightRange weight_range(std::string_view name, std::string_view expected_dtype)
{
    std::istringstream manifest(std::string(reinterpret_cast<const char*>(weights[1].data()), weights[1].size()));
    std::string line;
    while (std::getline(manifest, line)) {
        std::istringstream entry(line);
        std::string tensor, dtype;
        std::size_t offset{}, rank{};
        if (!(entry >> tensor) || tensor != name) {
            continue;
        }
        require(static_cast<bool>(entry >> dtype >> offset >> rank) && dtype == expected_dtype,
                "unexpected test tensor index record");
        std::size_t count = 1;
        for (std::size_t dim = 0; dim < rank; ++dim) {
            std::size_t extent{};
            require(static_cast<bool>(entry >> extent) && extent > 0
                    && count <= weights[0].size() / extent, "invalid test tensor shape");
            count *= extent;
        }
        const std::size_t width = dtype == "i32" ? sizeof(int) : 1;
        require(count <= weights[0].size() / width, "invalid test tensor size");
        const std::size_t bytes = count * width;
        require(offset <= weights[0].size() && bytes <= weights[0].size() - offset, "test tensor outside binary");
        return {offset, bytes};
    }
    require(false, "test tensor not found in manifest");
    return {};
}

// Change only tensor payload bytes; keep the real canonical index and shape intact.
class WeightPatch final {
public:
    explicit WeightPatch(WeightRange range)
        : range_(range), original_(weights[0].data() + range.offset, weights[0].data() + range.offset + range.bytes) {}
    ~WeightPatch() { std::memcpy(data(), original_.data(), range_.bytes); }
    WeightPatch(const WeightPatch&) = delete;
    WeightPatch& operator=(const WeightPatch&) = delete;
    unsigned char* data() { return weights[0].data() + range_.offset; }
private:
    WeightRange range_;
    std::vector<unsigned char> original_;
};

void parameter_guard_tests()
{
    struct Attention {
        const char* name;
        const char* packer;
        int window;
        bool zero_second;
    };
    static constexpr Attention attentions[]{
        {"enc_stages.0.swin.block.window_attention", "g1_pack", 16, true},
        {"dec_stages.2.swin.block.window_attention", "g4", 16, true},
        {"enc_stages.2.swin.block.window_attention", "g2enc2 pack", 16, false},
        {"dec_stages.0.swin.block.window_attention", "g2dec0 pack", 32, false},
    };
    const int max = std::numeric_limits<int>::max();
    const int min = std::numeric_limits<int>::min();
    int rejected = 0, accepted = 0;
    for (const auto& attention : attentions) {
        const auto range = weight_range(std::string(attention.name) + ".relative_indices", "i32");
        const int extent = 2 * attention.window - 1;
        const auto reject = [&](int first, int second, const char* diagnostic) {
            probe = Probe{};
            WeightPatch patch(range);
            const int pair[]{first, second};
            std::memcpy(patch.data(), pair, sizeof(pair));
            const std::string message = std::string(attention.packer) + ": " + diagnostic;
            run_case(ModelStatus::kModelDataError, false, message.c_str());
            require_balanced();
            ++rejected;
        };
        for (int first : {-1, extent, max}) {
            reject(first, 0, "relative index outside positional embedding bounds");
        }
        if (attention.zero_second) {
            reject(0, 1, "unexpected relative_indices[...,1] != 0");
        } else {
            reject(max, 1, "relative index sum overflow");
            reject(min, -1, "relative index sum overflow");
            reject(0, -1, "relative index outside positional embedding bounds");
            reject(extent - 1, 1, "relative index outside positional embedding bounds");
            int original_first{};
            std::memcpy(&original_first, weights[0].data() + range.offset, sizeof(original_first));
            reject(original_first == 0 ? 1 : 0, 0, "relative index not Toeplitz");
        }
        const auto accept = [&](int first, int second) {
            probe = Probe{};
            WeightPatch patch(range);
            const int pair[]{first, second};
            require(range.bytes == static_cast<std::size_t>(attention.window * attention.window) * sizeof(pair),
                    "unexpected relative index tensor shape");
            for (std::size_t offset = 0; offset < range.bytes; offset += sizeof(pair)) {
                std::memcpy(patch.data() + offset, pair, sizeof(pair));
            }
            run_case(ModelStatus::kSuccess, false);
            require_balanced();
            ++accepted;
        };
        // Constant tables are Toeplitz; all heads must accept both valid embedding edges.
        accept(0, 0);
        accept(extent - 1, 0);
        if (!attention.zero_second) {
            accept(extent, -1);
            accept(max, -max);
            accept(max, -max + extent - 1);
        }
    }
    // Reject NaNs during loading, including G2 skip weights that bypass pack_q8.
    const char* const q8_names[]{
        "dec_stages.2.swin.block.window_attention.to_qkv.weight_q",
        "dec_stages.0.up.skip_geglu_dw.0.weight_q",
        "dec_stages.0.up.skip_geglu_v.weight_q",
        "dec_stages.0.up.skip_geglu_g.weight_q",
        "dec_stages.0.up.skip_post_conv.weight_q",
    };
    int nan_rejected = 0;
    for (const char* name : q8_names) {
        const auto q8 = weight_range(name, "u8");
        for (unsigned char code : {static_cast<unsigned char>(0x7f), static_cast<unsigned char>(0xff)}) {
            probe = Probe{};
            WeightPatch patch(q8);
            patch.data()[0] = code;
            mlbased::PlanModel model;
            const mlbasedStaticConfig config{sizeof(mlbasedStaticConfig), MLBASED_MUX_CDM, 1};
            require(model.configure(config) == ModelStatus::kSuccess, "NaN-guard configure failed");
            require(model.initialize(expected_stream) == ModelStatus::kModelDataError,
                    "NaN weight did not map to model-data error");
            const std::string message = "FP8 E4M3 NaN weight code: " + std::string(name);
            require(std::strstr(model.getLastError(), message.c_str()) != nullptr, "NaN weight lost its tensor diagnostic");
            require(probe.acquired == 0 && probe.preparations == 0, "invalid weights reached device initialization");
            require_not_ready(model);
            require_balanced();
            ++nan_rejected;
        }
    }
    // Keep the packer's independent guard covered even though loading now rejects first.
    for (unsigned char code : {static_cast<unsigned char>(0x7f), static_cast<unsigned char>(0xff)}) {
        mlbased_core::ParamBufferB<mlbased_core::DType::F8, 32, 16> packed;
        bool rejected_nan = false;
        try {
            mlchest::pk::pack_q8<mlbased_core::MMAMatrixB<mlbased_core::DType::F8>>(
                packed.get_view_wr(), mlbased_core::IVec<2>{0, 0}, [code](int, int) { return code; });
        } catch (const mlchest::ParameterError& error) {
            rejected_nan = std::strstr(error.what(), "pack: NaN e4m3 weight code") != nullptr;
        }
        require(rejected_nan, "pack_q8 accepted an FP8 NaN");
    }
    std::printf("PlanModel parameter guards: %d relative-index rejections, %d valid edge/sum packs, %d FP8 loader rejections and 2 packer rejections PASS\n",
                rejected, accepted, nan_rejected);
}
}

int main(int argc, char** argv)
{
    require(argc == 2, "usage: ml_chest_model_init_tests <hydrated-weights-directory>");
    load_weights(argv[1]);
    require(::unsetenv("ML_CHEST_PARAMS") == 0 && ::unsetenv("ML_CHEST_SM_LIMIT") == 0, "cannot isolate test environment");
    std::set_terminate([] {
        std::fputs("PlanModel initialization/cleanup unexpectedly terminated\n", stderr);
        std::_Exit(86);
    });
    for (int step : {1, 2, 3}) {
        probe = Probe{};
        probe.fail_snapshot_step = step;
        bool threw = false;
        {
            mlc::ContextScope context(expected_context);
            try {
                mlc::StreamSpinScope spin(expected_stream);
            } catch (const mlc::CudaInitError& error) {
                require(error.status == cudaErrorInvalidValue, "stream snapshot lost Driver failure");
                threw = true;
            }
        }
        require(threw, "stream snapshot failure was not propagated");
        require_balanced();
    }
    probe = Probe{};
    const auto baseline = run_case(ModelStatus::kSuccess);
    require_balanced();
    for (const auto policy : {CU_SYNC_POLICY_AUTO, CU_SYNC_POLICY_SPIN,
                              CU_SYNC_POLICY_YIELD, CU_SYNC_POLICY_BLOCKING_SYNC}) {
        probe = Probe{};
        probe.initial_policy = probe.policy = policy;
        run_case(ModelStatus::kSuccess);
        require_balanced();
    }
    // Each failure follows at least one acquired device allocation; actual production
    // rollback must drain uploads before freeing and leave all readiness APIs closed.
    int cuda_cases = 0;
    for (Operation operation : {Operation::allocation, Operation::copy, Operation::zero, Operation::synchronize}) {
        const int count = baseline[static_cast<std::size_t>(operation)];
        for (int call = operation == Operation::allocation ? 2 : 1; call <= count; ++call) {
            probe = Probe{};
            probe.fail_operation = operation;
            probe.fail_at = call;
            run_case(ModelStatus::kCudaError);
            require_balanced();
            ++cuda_cases;
        }
    }
    for (int after : {1, 3, 4, 6}) {
        probe = Probe{};
        probe.deny_after_allocation = after;
        const auto before = allocation_probe::rejected;
        run_case(ModelStatus::kRuntimeError);
        require(probe.acquired >= after && allocation_probe::rejected > before,
                "host allocation failure was not exercised after partial device allocation");
        require_balanced();
    }
    probe = Probe{};
    probe.deny_after_directory = true;
    run_case(ModelStatus::kRuntimeError);
    require_balanced();
    probe = Probe{};
    probe.invalid_numerics = true;
    run_case(ModelStatus::kModelDataError);
    require_balanced();
    std::printf("PlanModel init: %d partial CUDA failures, host bad_alloc, packer runtime_error, rollback/readiness/retry PASS\n",
                cuda_cases);
    parameter_guard_tests();
}
