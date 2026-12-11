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

#include "tensor.hpp"
#include "staging_buffer.h"

#include <array>
#include <cstdint>
#include <cmath>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

namespace {

using CrossWarpTensor = mlbased_core::Kernel<2>::WarpSplit<2, 1>::HTensorA<32, 16>;

template <mlbased_core::DType Type>
void fillBoundaryInput(uint* words)
{
    const mlbased_core::TensorViewWr<Type, 2> writer{words, {3, 8}};
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 8; ++col) writer.set_elem({row, col}, static_cast<float>(row * 4 + col + 1));
}

// shrink keeps the stride of the sliced dimension; squeezing it folds that stride into the previous dimension of its root group
// (the [64][128] value | gate column pairs of K8: column 16 h + c -> 64 h + c)
TEST(MlChestLayout, ShrinkSqueezeKeepsStride)
{
    using L0 = mlbased_core::Layout<64, 128>;
    using L = decltype(L0::split<-1, 2>().split<-1, 4>().shrink<-2>().squeeze<-2>().flatten<-2, -1>());
    static_assert(L::rank() == 2 && L::extent(0) == 64 && L::extent(1) == 32);
    for (int row : {0, 5}) {
        for (int col = 0; col < 32; ++col) {
            const auto root = L::root_coords({row, col});
            EXPECT_EQ(row, root[0]);
            EXPECT_EQ(64 * (col / 16) + col % 16, root[1]) << "col " << col;
        }
    }
    using S = decltype(L0::split<-1, 2>().split<-1, 4>().shrink<-2>());
    EXPECT_EQ(64 + 3, (S::root_coords({0, 1, 0, 3})[1]));
}

#if defined(__CUDACC__)
template <mlbased_core::DType Type>
DEVICE_HOST void observeRankOneWindows(uint* output, const uint* input)
{
    using namespace mlbased_core;
    constexpr int kPacked = num_packed_elements(Type);
    const TensorViewRd<Type, 1> view{input, {12 * kPacked}};
    const auto window = view.window(2 * kPacked, 4 * kPacked);
    const auto nested = window.window(kPacked, 2 * kPacked);
    for (int i = 0; i < 4; ++i) output[i] = window.load_from({i * kPacked});
    output[4] = nested.load_from({0});
    output[5] = nested.load_from({kPacked});
    const TensorViewRd<Type, 2> rows{input, {3, 4 * kPacked}};
    const auto row = rows.window(1, 1);
    output[6] = row.load_from({0, 0});
    output[7] = row.load_from({0, 3 * kPacked});
    output[8] = window.ptr != input + 2 || nested.ptr != input + 3 || row.ptr != input + 4
        || window.extent(0) != 4 * kPacked || nested.extent(0) != 2 * kPacked || row.extent(0) != 1;
    uint words[12];
    for (int i = 0; i < 12; ++i) words[i] = input[i];
    const TensorViewWr<Type, 1> writer{words, {12 * kPacked}};
    writer.window(2 * kPacked, 4 * kPacked).window(kPacked, 2 * kPacked).store_to({0}, 0x12345678U);
    output[9] = words[2];
    output[10] = words[3];
    output[11] = words[4];
}

__global__ void rankOneWindowsKernel(uint* output, const uint* input)
{
    if (threadIdx.x != 0) return;
    observeRankOneWindows<mlbased_core::DType::F32>(output, input);
    observeRankOneWindows<mlbased_core::DType::F16>(output + 12, input);
    observeRankOneWindows<mlbased_core::DType::F8>(output + 24, input);
}

constexpr int kNativeCopyWords = 512; // Four 512-byte fp16 MMA tiles.
static_assert(alignof(mlbased_core::HParamBufferA<32, 32>) == 16);

__global__ void nativeCopyAlignmentKernel(uint* output, const uint* input)
{
    using namespace mlbased_core;
    // Shift deliberately aligned test backing by 16 bytes: neither copied base is 512-byte aligned.
    __shared__ __align__(512) uint backing[kNativeCopyWords + 8];
    using Barrier = cuda::barrier<cuda::thread_scope_block>;
    // Construct explicitly in shared storage; placement new does not allocate.
    __shared__ __align__(alignof(Barrier)) unsigned char barrier_storage[sizeof(Barrier)];
    auto* const barrier_ptr = reinterpret_cast<Barrier*>(barrier_storage);
    const int lane = static_cast<int>(threadIdx.x);
    const int mode = static_cast<int>(blockIdx.x);
    constexpr uint kGuard = 0xDEADBEEFU;
    for (int i = lane; i < kNativeCopyWords + 8; i += WARP_SIZE) backing[i] = kGuard;
    if (lane == 0) {
        new (barrier_ptr) Barrier;
        init(barrier_ptr, WARP_SIZE);
    }
    __syncthreads();
    auto& barrier = *barrier_ptr;
    uint* shared = backing + 4;
    uint* result = output + mode * kNativeCopyWords;
    const auto src = ParamView<DType::F16, MatrixLayout::A, Access::READ, 32, 32>{input}.slice<32, 32>();
    const auto dst = ParamViewImpl<DType::F16, MatrixLayout::A, Access::WRITE, true, 32, 32>{shared}.slice<32, 32>();
    if (mode == 0) {
        copy_gtos<1>(dst, src, barrier);
    } else if (mode == 1) {
        copy_gtos_bundled<1, 2>(dst, src, barrier);
    } else {
        // Transposing the tile traversal makes each two-tile run noncontiguous, exercising the fallback.
        copy_gtos_bundled<1, 2>(dst.permute<1, 0>(), src.permute<1, 0>(), barrier);
    }
    barrier.arrive_and_wait();
    const auto shared_src = ParamSharedView<DType::F16, MatrixLayout::A, 32, 32>{shared}.slice<32, 32>();
    const auto global_dst = ParamView<DType::F16, MatrixLayout::A, Access::WRITE, 32, 32>{result}.slice<32, 32>();
    copy_stog<1>(global_dst, shared_src, barrier);
    barrier.arrive_and_wait();
    __syncthreads();
    if (lane == 0) {
        uint bad = reinterpret_cast<uintptr_t>(shared) % 512 != 16
            || reinterpret_cast<uintptr_t>(input) % 512 != 16
            || reinterpret_cast<uintptr_t>(result) % 512 != 16;
        for (int i = 0; i < 4; ++i) bad += backing[i] != kGuard || backing[kNativeCopyWords + 4 + i] != kGuard;
        output[3 * kNativeCopyWords + mode] = bad;
        barrier_ptr->~Barrier();
    }
}

template <mlbased_core::DType Type>
DEVICE_HOST void observeVectorSpans(uint4* output, const uint* input)
{
    using namespace mlbased_core;
    constexpr int kPacked = num_packed_elements(Type);
    const TensorViewRd<Type, 2> singleton{input, {1, 8 * kPacked}};
    const IVec<2> broadcast{(-2147483647 - 1), 0};
    output[0] = singleton.template load_vec<uint4>(broadcast);
    output[1] = make_uint4(singleton.load_from(broadcast), singleton.template load_vec<uint>(broadcast),
        singleton.load_with(broadcast, view_ld::Plain<uint>{}),
        singleton.load_with(broadcast, view_ld::ReadOnly<uint>{}));
    output[2] = make_uint4(singleton.resolve(broadcast) == input, 0U, 0U, 0U);
    const TensorViewRd<Type, 2, OOBRd<OutOfBoundsPolicyRd::Zero, OutOfBoundsPolicyRd::Clamp>> clamp{input, {2, 6 * kPacked}};
    const TensorViewRd<Type, 2, OOBRd<OutOfBoundsPolicyRd::Zero, OutOfBoundsPolicyRd::Mirror>> mirror{input, {2, 6 * kPacked}};
    const TensorViewRd<Type, 2, OOBRd<OutOfBoundsPolicyRd::Zero, OutOfBoundsPolicyRd::Zero>> zero{input, {2, 6 * kPacked}};
    const TensorViewRd<Type, 2> none{input, {2, 6 * kPacked}};
    const IVec<2> tail{0, 4 * kPacked};
    output[3] = clamp.template load_vec<uint4>(tail);
    output[4] = mirror.load_with(tail, view_ld::Plain<uint4>{});
    output[5] = zero.load_with(tail, view_ld::ReadOnly<uint4>{});
    output[6] = none.template load_vec<uint4>(tail);
    output[7] = zero.template load_vec<uint4>({1, 4 * kPacked});
    output[8] = mirror.template load_vec<uint4>({0, -2 * kPacked});
    output[9] = clamp.template load_vec<uint4>({-1, 4 * kPacked});
    output[10] = mirror.template load_vec<uint4>({0, 2147483647});
    output[11] = zero.template load_vec<uint4>({0, 0});

    alignas(16) uint words[16];
    for (int i = 0; i < 16; ++i) words[i] = input[i];
    const TensorViewWr<Type, 2, OOBWr<OutOfBoundsPolicyWr::Mask, OutOfBoundsPolicyWr::Mask>> masked{words, {2, 6 * kPacked}};
    const uint4 value = make_uint4(0x80000000U, 0x7FC01234U, 0x7E427E42U, 0x7F7F7F7FU);
    masked.store_vec({0, 4 * kPacked}, value);
    masked.store_vec({1, 4 * kPacked}, value);
    masked.store_vec({0, -2 * kPacked}, value);
    masked.store_vec({-1, 4 * kPacked}, value);
    masked.store_vec({0, 2147483647 - 2147483647 % kPacked}, value);
    for (int i = 0; i < 4; ++i) output[12 + i] = make_uint4(words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
    const TensorViewWr<Type, 2> unchecked{words, {2, 6 * kPacked}};
    unchecked.store_vec({0, 4 * kPacked}, value);
    for (int i = 0; i < 4; ++i) output[16 + i] = make_uint4(words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
}

__global__ void vectorSpansKernel(uint4* output, const uint* input)
{
    if (threadIdx.x != 0U) return;
    observeVectorSpans<mlbased_core::DType::F32>(output, input);
    observeVectorSpans<mlbased_core::DType::F16>(output + 20, input + 16);
    observeVectorSpans<mlbased_core::DType::F8>(output + 40, input + 32);
}

__global__ void crossWarpReductionKernel(uint32_t* output)
{
    const CrossWarpTensor input{1.0F};
    const auto result = input.sum_axis_broadcast<0>();
    const auto thread = threadIdx.x + blockDim.x * threadIdx.y;
    output[thread] = result.mma[0][0].reg[0][0];
}

__global__ void sharedAddressAndScalarPolicyKernel(uint4* output)
{
    using namespace mlbased_core;
    __shared__ uint4 words[WARP_SIZE];
    const auto lane = threadIdx.x;
    const uint4 pattern = make_uint4(0x3C004000U + lane, 0x12345678U + lane,
                                     0x80000000U + lane, 0x7FC01234U + lane);
    _store_128_shared(&words[lane], pattern);
    __syncthreads();
    output[lane] = _load_128_shared(&words[WARP_SIZE - 1 - lane]);

    uint packed[4]{};
    HTensorViewWr<2, OOBWr<OutOfBoundsPolicyWr::Mask, OutOfBoundsPolicyWr::Mask>> writer{packed, {2, 4}};
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 4; ++col) {
            writer.set_elem({row, col}, static_cast<float>(row * 4 + col + 1));
        }
    }
    writer.set_elem({0, -1}, 22.0F);
    writer.set_elem({2, 0}, 22.0F);
    const HTensorViewRd<2, OOBRd<OutOfBoundsPolicyRd::Clamp, OutOfBoundsPolicyRd::Clamp>> clamp{packed, {2, 4}};
    const HTensorViewRd<2, OOBRd<OutOfBoundsPolicyRd::Mirror, OutOfBoundsPolicyRd::Mirror>> reflect{packed, {2, 4}};
    const HTensorViewRd<2, OOBRd<OutOfBoundsPolicyRd::Zero, OutOfBoundsPolicyRd::Zero>> zero{packed, {2, 4}};
    output[WARP_SIZE + lane] = make_uint4(bitcast<uint>(clamp.get_elem({-1, 4})),
                                          bitcast<uint>(reflect.get_elem({2, -1})),
                                          bitcast<uint>(zero.get_elem({-1, 0})),
                                          bitcast<uint>(zero.get_elem({0, 1})));
    output[2 * WARP_SIZE + lane] = make_uint4(bitcast<uint>(bitcast<half2>(pattern.x)),
                                              bitcast<uint>(bitcast<float>(pattern.y)),
                                              bitcast<uint>(bitcast<half2>(pattern.z)),
                                              bitcast<uint>(bitcast<float>(pattern.w)));
#if __CUDA_ARCH__ >= 890
    MMAMatrixA<DType::F8> a;
    MMAMatrixB<DType::F8> b;
    MMAMatrixA<DType::F16> c;
    a.fill(1.0F); b.fill(1.0F); c.clear();
    const auto product = mma(a, b, c);
    output[3 * WARP_SIZE + lane] = make_uint4(product.reg[0][0], product.reg[0][1],
                                              product.reg[0][2], product.reg[0][3]);
#endif
}

__global__ void fp8AllCodesKernel(uint4* output)
{
#if __CUDA_ARCH__ >= 890
    using namespace mlbased_core;
    const unsigned code = blockIdx.x * blockDim.x + threadIdx.x;
    if (code >= 256U) return;
    const float decoded = detail::fp8_e4m3_to_float(static_cast<uint8_t>(code));
    const uint encoded = detail::float_to_fp8_e4m3(decoded);
    const uint2 halves = _cvt_e4m3x4_hx4(code * 0x01010101U);
    const float hardwareDecoded = __half2float(bitcast<half2>(halves.x).x);
    const uint bits = bitcast<uint>(decoded);
    const uint hardwareEncoded = _cvt_fx4_e4m3x4(make_uint4(bits, bits, bits, bits)) & 0xFFU;
    output[code] = make_uint4(bits, encoded, bitcast<uint>(hardwareDecoded), hardwareEncoded);
#else
    static_cast<void>(output);
#endif
}

template <mlbased_core::DType Type, mlbased_core::OutOfBoundsPolicyRd Policy>
__device__ void observeBoundaryPolicies(uint4* output, const uint* words)
{
    using namespace mlbased_core;
    using Word = std::conditional_t<Type == DType::F16, half2, uint>;
    constexpr int rows[]{-9, -1, 0, 2, 3, (-2147483647 - 1), 2147483647};
    const unsigned lane = threadIdx.x;
    const IVec<2> coord{rows[lane], 0};
    const TensorViewRd<Type, 2, OOBRd<Policy, Policy>> view{words, {3, 8}};
    output[lane] = make_uint4(bitcast<uint>(view.get_elem(coord)),
        bitcast<uint>(view.unpack_elem(view.load_from(coord), 0)),
        bitcast<uint>(view.unpack_elem(bitcast<uint>(view.template load_vec<Word>(coord)), 0)),
        bitcast<uint>(view.unpack_elem(bitcast<uint>(view.load_with(coord, view_ld::ReadOnly<Word>{})), 0)));
    const TensorViewRd<Type, 2, OOBRd<Policy, Policy>> singleton{words, {1, 8}};
    output[7 + lane] = make_uint4(bitcast<uint>(singleton.get_elem(coord)),
        bitcast<uint>(singleton.unpack_elem(singleton.load_from(coord), 0)),
        bitcast<uint>(singleton.unpack_elem(bitcast<uint>(singleton.template load_vec<Word>(coord)), 0)),
        bitcast<uint>(singleton.unpack_elem(singleton.load_with(coord, view_ld::Plain<uint>{}), 0)));
}

__global__ void boundaryPoliciesKernel(uint4* output, const uint* input)
{
    using namespace mlbased_core;
    if (threadIdx.x >= 7U) return;
    observeBoundaryPolicies<DType::F32, OutOfBoundsPolicyRd::Mirror>(output, input);
    observeBoundaryPolicies<DType::F32, OutOfBoundsPolicyRd::Clamp>(output + 14, input);
    observeBoundaryPolicies<DType::F32, OutOfBoundsPolicyRd::Zero>(output + 28, input);
    observeBoundaryPolicies<DType::F16, OutOfBoundsPolicyRd::Mirror>(output + 42, input + 24);
    observeBoundaryPolicies<DType::F16, OutOfBoundsPolicyRd::Clamp>(output + 56, input + 24);
    observeBoundaryPolicies<DType::F16, OutOfBoundsPolicyRd::Zero>(output + 70, input + 24);
    observeBoundaryPolicies<DType::F8, OutOfBoundsPolicyRd::Mirror>(output + 84, input + 36);
    observeBoundaryPolicies<DType::F8, OutOfBoundsPolicyRd::Clamp>(output + 98, input + 36);
    observeBoundaryPolicies<DType::F8, OutOfBoundsPolicyRd::Zero>(output + 112, input + 36);
}

// tensor-level window products against their per-fragment forms (one warp): lane-bound ParamBuffer views through
// slice / permute / flatten / squeeze, bmma on views and tensors, Tensor::transpose, load_from_lane, the relaxed load_from form and
// the fp32-accumulating tensor; out[lane] = number of mismatching words
struct alignas(16) LaneViewParams {
    mlbased_core::HParamBufferB<4, 32, 16> wqk;   // [j][K][N]
    mlbased_core::HParamBufferA<2, 16, 32> wv;    // [h][M][K]
    mlbased_core::HParamBufferA<2, 16, 16> bias;  // [h] C tiles
};

__global__ void laneViewTensorKernel(const LaneViewParams* params, const uint* activations, uint* out)
{
    using namespace mlbased_core;
    __shared__ LaneViewParams sp;
    const int lane = static_cast<int>(threadIdx.x);
    for (int i = lane; i < static_cast<int>(sizeof(LaneViewParams) / 4); i += WARP_SIZE)
        reinterpret_cast<uint*>(&sp)[i] = reinterpret_cast<const uint*>(params)[i];
    __syncwarp();
    using T32 = HTensorA<16, 32>;
    using T64 = HTensorA<16, 64>;
    T32 x;
    for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 4; ++i) x.mma[0][j].reg[0][i] = activations[(j * 4 + i) * WARP_SIZE + lane];
    unsigned bad = 0;
    auto cmp = [&](const MMAMatrixA<DType::F16>& u, const MMAMatrixA<DType::F16>& v) {
        for (int i = 0; i < 4; ++i) bad += u.reg[0][i] != v.reg[0][i];
    };
    MMAMatrixA<DType::F16> zero;
    zero.clear();
    // Q|K = X . Wqk: [j][K][N] -> K x (j N)
    const auto wqk = sp.wqk.get_view_shared(lane);
    const T64 qk = bmma(x, wqk.native().template permute<1, 0, 2>().template flatten<1, 2>(), T64{}.clear());
    const auto wqk_g = params->wqk.get_view(lane);
    T64 qk_g{};
    qk_g = bmma(x, wqk_g.native().template permute<1, 0, 2>().template flatten<1, 2>(), qk_g.clear());
    for (int j = 0; j < 4; ++j) {
        const auto ref = mma(x.mma[0][1], sp.wqk.get_view_rd_shared().load_from_lane({j, 16, 0}, lane),
                             mma(x.mma[0][0], sp.wqk.get_view_rd_shared().load_from_lane({j, 0, 0}, lane), zero));
        cmp(qk.mma[0][j], ref);
        cmp(qk_g.mma[0][j], ref);
    }
    // V^T = Wv . X^T: [h][M][K] -> (h M) x K, B = the transposed tensor
    using T32x16 = HTensorA<32, 16>;
    const T32x16 vt = bmma(sp.wv.get_view_shared(lane).native().template flatten<0, 1>(), x.transpose(), T32x16{}.clear());
    for (int h = 0; h < 2; ++h) {
        const auto wv = sp.wv.get_view_rd_shared();
        const auto ref = mma(wv.load_from_lane({h, 0, 16}, lane), x.slice<16, 16>({0, 16}).transpose().mma[0][0],
                             mma(wv.load_from_lane({h, 0, 0}, lane), x.slice<16, 16>({0, 0}).transpose().mma[0][0], zero));
        cmp(vt.mma[0][h], ref);
    }
    // bias tiles: lane view slice / squeeze, the relaxed form and load_from_lane of the plain shared view
    for (int h = 0; h < 2; ++h) {
        HTensorA<16, 16> b0, b1, b2;
        b0.load_from(sp.bias.get_view_shared(lane).template slice<1, 16, 16>({h, 0, 0}).template squeeze<0>());
        b1.load_from<CacheRd::CA, SharedRd::Relaxed>(sp.bias.get_view_rd_shared().template slice<1, 16, 16>({h, 0, 0}).template squeeze<0>());
        b2.load_from_lane(sp.bias.get_view_rd_shared().template slice<1, 16, 16>({h, 0, 0}).template squeeze<0>(), lane);
        const auto ref = sp.bias.get_view_rd_shared().load_from_lane({h, 0, 0}, lane);
        cmp(b0.mma[0][0], ref);
        cmp(b1.mma[0][0], ref);
        cmp(b2.mma[0][0], ref);
    }
    // fp32 accumulation: X . Wqk[0] with TensorAccF32 against MMAAccF32 steps
    HTensorB<32, 16> w0;
    w0.load_from(wqk.template slice<1, 32, 16>({0, 0, 0}).template squeeze<0>());
    const auto acc = bmma(x, w0, TensorAccF32<16, 16>{}.clear());
    MMAAccF32<2> accRef;
    accRef.fill(0.0F);
    accRef = mma(x.mma[0][0], w0.mma[0][0], accRef);
    accRef = mma(x.mma[0][1], w0.mma[0][1], accRef);
    for (int hh = 0; hh < 2; ++hh)
        for (int j = 0; j < 4; ++j) bad += bitcast<uint>(acc.acc[0][0].c[hh][j]) != bitcast<uint>(accRef.c[hh][j]);
    // fixed-order bmma (view / tile operands loaded on demand) against the tensor bmma; tensor from on-demand tiles
    const auto wq = wqk.native().template permute<1, 0, 2>().template flatten<1, 2>();
    const auto t1 = bmma<BmmaLoads::KFirst>(x, wq, T64{}.clear());
    const auto t2 = bmma<BmmaLoads::PerK>(x, wq, T64{}.clear());
    const auto t3 = bmma<BmmaLoads::KOuter>(tiles<16, 32>([&](int, int k) { return x.mma[0][k]; }), wq, T64{}.clear());
    const auto xt = load_tensor<T32>(tiles<16, 32>([&](int, int k) { return x.mma[0][k]; }));
    for (int j = 0; j < 4; ++j) {
        cmp(t1.mma[0][j], qk.mma[0][j]);
        cmp(t2.mma[0][j], qk.mma[0][j]);
        cmp(t3.mma[0][j], qk.mma[0][j]);
    }
    for (int j = 0; j < 2; ++j) cmp(xt.mma[0][j], x.mma[0][j]);
    out[lane] = bad;
}

class DriverAllocation final {
public:
    explicit DriverAllocation(size_t bytes)
    {
        if (cuMemAlloc(&pointer_, bytes) != CUDA_SUCCESS) {
            pointer_ = 0;
        }
    }

    ~DriverAllocation()
    {
        if (pointer_ != 0) {
            cuMemFree(pointer_);
        }
    }

    DriverAllocation(const DriverAllocation&) = delete;
    DriverAllocation& operator=(const DriverAllocation&) = delete;

    [[nodiscard]] CUdeviceptr get() const noexcept { return pointer_; }

private:
    CUdeviceptr pointer_{};
};

class DriverStream final {
public:
    DriverStream()
    {
        if (cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
            stream_ = nullptr;
        }
    }

    ~DriverStream()
    {
        if (stream_ != nullptr) {
            cuStreamDestroy(stream_);
        }
    }

    DriverStream(const DriverStream&) = delete;
    DriverStream& operator=(const DriverStream&) = delete;

    [[nodiscard]] CUstream get() const noexcept { return stream_; }

private:
    CUstream stream_{};
};

class PrimaryContext final {
public:
    explicit PrimaryContext(const CUdevice device) : device_{device}
    {
        if (cuDevicePrimaryCtxRetain(&context_, device_) != CUDA_SUCCESS) {
            context_ = nullptr;
        }
    }

    ~PrimaryContext()
    {
        if (context_ != nullptr) {
            static_cast<void>(cuCtxSetCurrent(nullptr));
            static_cast<void>(cuDevicePrimaryCtxRelease(device_));
        }
    }

    PrimaryContext(const PrimaryContext&) = delete;
    PrimaryContext& operator=(const PrimaryContext&) = delete;

    [[nodiscard]] CUcontext get() const noexcept { return context_; }

private:
    CUdevice device_{};
    CUcontext context_{};
};

class MlChestTensorTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        ASSERT_EQ(CUDA_SUCCESS, cuInit(0));
        CUdevice device{};
        ASSERT_EQ(CUDA_SUCCESS, cuDeviceGet(&device, 0));
        int major{}, minor{};
        ASSERT_EQ(CUDA_SUCCESS, cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
        ASSERT_EQ(CUDA_SUCCESS, cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
        fp8_supported_ = major * 10 + minor >= 89;
        context_ = std::make_unique<PrimaryContext>(device);
        ASSERT_NE(nullptr, context_->get());
        ASSERT_EQ(CUDA_SUCCESS, cuCtxSetCurrent(context_->get()));
        stream_ = std::make_unique<DriverStream>();
        ASSERT_NE(nullptr, stream_->get());
        ASSERT_EQ(CUDA_SUCCESS, cuCtxSynchronize());
    }

    std::unique_ptr<PrimaryContext> context_;
    std::unique_ptr<DriverStream> stream_;
    bool fp8_supported_{};
};
#endif


#if defined(__CUDACC__)
TEST_F(MlChestTensorTest, RankOnePackedWindowsUseElementOffsetsOnDevice)
{
    using namespace mlbased_core;
    auto& stream = *stream_;
    StagingBuffer<uint> input{12};
    StagingBuffer<uint> output{36};
    for (unsigned i = 0; i < 12; ++i) input.data_host()[i] = 0x7FC01234U ^ (i * 0x1020304U);
    ASSERT_EQ(cudaSuccess, input.copy_host_to_device(stream.get()));
    ASSERT_EQ(cudaSuccess, output.copy_host_to_device(stream.get()));
    CUfunction function{};
    ASSERT_EQ(cudaSuccess, cudaGetFuncBySymbol(&function, reinterpret_cast<const void*>(rankOneWindowsKernel)));
    CUdeviceptr result = reinterpret_cast<CUdeviceptr>(output.data_device());
    CUdeviceptr source = reinterpret_cast<CUdeviceptr>(input.data_device());
    void* arguments[]{&result, &source};
    ASSERT_EQ(CUDA_SUCCESS, cuLaunchKernel(function, 1, 1, 1, WARP_SIZE, 1, 1, 0, stream.get(), arguments, nullptr));
    ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream.get()));
    ASSERT_EQ(cudaSuccess, output.copy_device_to_host());
    const auto* words = input.data_host();
    const std::array<uint, 12> expected{words[2], words[3], words[4], words[5], words[3], words[4],
        words[4], words[7], 0U, words[2], 0x12345678U, words[4]};
    for (size_t type = 0; type < 3; ++type) {
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(expected[i], output.data_host()[type * expected.size() + i]) << "type=" << type << " word=" << i;
        }
    }
}

TEST_F(MlChestTensorTest, NativeAsyncCopiesAcceptSixteenByteAlignedNonTileAlignedBases)
{
    auto& stream = *stream_;
    constexpr size_t kInputBytes = kNativeCopyWords * sizeof(uint);
    constexpr size_t kOutputWords = 3 * kNativeCopyWords + 3;
    DriverAllocation input{kInputBytes + 1024};
    DriverAllocation output{kOutputWords * sizeof(uint) + 1024};
    ASSERT_NE(0U, input.get());
    ASSERT_NE(0U, output.get());
    // Align only the test backing, then offset both bases to prove the 16-byte-only contract.
    CUdeviceptr source = ((input.get() + 511U) & ~CUdeviceptr{511U}) + 16U;
    CUdeviceptr result = ((output.get() + 511U) & ~CUdeviceptr{511U}) + 16U;
    ASSERT_EQ(16U, source % 512U);
    ASSERT_EQ(16U, result % 512U);
    std::array<uint, kNativeCopyWords> expected{};
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = 0x7FC01234U ^ (static_cast<uint>(i) * 0x1020304U);
    ASSERT_EQ(CUDA_SUCCESS, cuMemcpyHtoDAsync(source, expected.data(), kInputBytes, stream.get()));
    ASSERT_EQ(CUDA_SUCCESS, cuMemsetD8Async(result, 0, kOutputWords * sizeof(uint), stream.get()));
    CUfunction function{};
    ASSERT_EQ(cudaSuccess, cudaGetFuncBySymbol(&function, reinterpret_cast<const void*>(nativeCopyAlignmentKernel)));
    void* arguments[]{&result, &source};
    ASSERT_EQ(CUDA_SUCCESS, cuLaunchKernel(function, 3, 1, 1, WARP_SIZE, 1, 1, 0, stream.get(), arguments, nullptr));
    std::array<uint, kOutputWords> actual{};
    ASSERT_EQ(CUDA_SUCCESS, cuMemcpyDtoHAsync(actual.data(), result, actual.size() * sizeof(uint), stream.get()));
    ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream.get()));
    for (size_t mode = 0; mode < 3; ++mode) {
        SCOPED_TRACE(mode);
        EXPECT_EQ(0U, actual[3 * kNativeCopyWords + mode]);
        for (size_t i = 0; i < expected.size(); ++i) EXPECT_EQ(expected[i], actual[mode * kNativeCopyWords + i]) << "word=" << i;
    }
}

TEST_F(MlChestTensorTest, SingletonNoneAndPartialVectorSpansMatchHost)
{
    using namespace mlbased_core;
    auto& stream = *stream_;
    StagingBuffer<uint> input{48};
    StagingBuffer<uint4> output{60};
    // Raw patterns make boundary copies check signed zero and NaN payload preservation as well as addressing.
    for (unsigned i = 0; i < 48; ++i) input.data_host()[i] = 0x7FC01234U ^ (i * 0x1020304U);
    ASSERT_EQ(cudaSuccess, input.copy_host_to_device(stream.get()));
    ASSERT_EQ(cudaSuccess, output.copy_host_to_device(stream.get()));
    std::array<uint4, 60> expected{};
    observeVectorSpans<DType::F32>(expected.data(), input.data_host());
    observeVectorSpans<DType::F16>(expected.data() + 20, input.data_host() + 16);
    observeVectorSpans<DType::F8>(expected.data() + 40, input.data_host() + 32);
    CUfunction function{};
    ASSERT_EQ(cudaSuccess, cudaGetFuncBySymbol(&function, reinterpret_cast<const void*>(vectorSpansKernel)));
    CUdeviceptr resultPointer = reinterpret_cast<CUdeviceptr>(output.data_device());
    CUdeviceptr inputPointer = reinterpret_cast<CUdeviceptr>(input.data_device());
    void* arguments[]{&resultPointer, &inputPointer};
    ASSERT_EQ(CUDA_SUCCESS, cuLaunchKernel(function, 1, 1, 1, WARP_SIZE, 1, 1, 0, stream.get(), arguments, nullptr));
    ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream.get()));
    ASSERT_EQ(cudaSuccess, output.copy_device_to_host());
    for (size_t i = 0; i < expected.size(); ++i) {
        SCOPED_TRACE(i);
        const auto actual = output.data_host()[i];
        EXPECT_EQ(expected[i].x, actual.x);
        EXPECT_EQ(expected[i].y, actual.y);
        EXPECT_EQ(expected[i].z, actual.z);
        EXPECT_EQ(expected[i].w, actual.w);
    }
}

TEST_F(MlChestTensorTest, SharedAddressScalarPoliciesAndDriverStagingRoundTrip)
{
    auto& stream = *stream_;
    EXPECT_EQ(cudaErrorInvalidValue, mlbased_core::detail::staging_transfer([](CUstream) {
        return CUDA_ERROR_INVALID_VALUE;
    }));
    mlbased_core::StagingBuffer<uint4> output{4 * WARP_SIZE};
    for (size_t i = 0; i < output.size(); ++i) {
        output.data_host()[i] = make_uint4(1U, 2U, 3U, 4U);
    }
    ASSERT_EQ(cudaSuccess, output.copy_host_to_device(stream.get()));
    EXPECT_EQ(CUDA_SUCCESS, cuStreamQuery(stream.get()));
    const auto devicePointer = output.data_device();
    ASSERT_EQ(cudaSuccess, output.allocate_device());
    EXPECT_EQ(devicePointer, output.data_device());
    for (size_t i = 0; i < output.size(); ++i) output.data_host()[i] = uint4{};
    ASSERT_EQ(cudaSuccess, output.copy_device_to_host());
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(1U, output.data_host()[i].x);
        EXPECT_EQ(2U, output.data_host()[i].y);
        EXPECT_EQ(3U, output.data_host()[i].z);
        EXPECT_EQ(4U, output.data_host()[i].w);
    }
    ASSERT_EQ(cudaSuccess, output.memset_device(0xA5));
    ASSERT_EQ(cudaSuccess, output.copy_device_to_host());
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(0xA5A5A5A5U, output.data_host()[i].x);
        EXPECT_EQ(0xA5A5A5A5U, output.data_host()[i].w);
    }
    CUfunction function{};
    ASSERT_EQ(cudaSuccess, cudaGetFuncBySymbol(&function,
              reinterpret_cast<const void*>(sharedAddressAndScalarPolicyKernel)));
    CUdeviceptr pointer = reinterpret_cast<CUdeviceptr>(output.data_device());
    void* arguments[] = {&pointer};
    ASSERT_EQ(CUDA_SUCCESS, cuLaunchKernel(function, 1, 1, 1, WARP_SIZE, 1, 1, 0,
                                          stream.get(), arguments, nullptr));
    ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream.get()));
    ASSERT_EQ(cudaSuccess, output.copy_device_to_host());
    for (unsigned int lane = 0; lane < WARP_SIZE; ++lane) {
        const auto reversed = WARP_SIZE - 1U - lane;
        const auto shared = output.data_host()[lane];
        EXPECT_EQ(0x3C004000U + reversed, shared.x);
        EXPECT_EQ(0x12345678U + reversed, shared.y);
        EXPECT_EQ(0x80000000U + reversed, shared.z);
        EXPECT_EQ(0x7FC01234U + reversed, shared.w);
        const auto scalar = output.data_host()[WARP_SIZE + lane];
        EXPECT_FLOAT_EQ(4.0F, mlbased_core::bitcast<float>(scalar.x));
        EXPECT_FLOAT_EQ(2.0F, mlbased_core::bitcast<float>(scalar.y));
        EXPECT_FLOAT_EQ(0.0F, mlbased_core::bitcast<float>(scalar.z));
        EXPECT_FLOAT_EQ(2.0F, mlbased_core::bitcast<float>(scalar.w));
        const auto bits = output.data_host()[2 * WARP_SIZE + lane];
        EXPECT_EQ(0x3C004000U + lane, bits.x);
        EXPECT_EQ(0x12345678U + lane, bits.y);
        EXPECT_EQ(0x80000000U + lane, bits.z);
        EXPECT_EQ(0x7FC01234U + lane, bits.w);
        if (fp8_supported_) {
            const auto product = output.data_host()[3 * WARP_SIZE + lane];
            for (const auto word : {product.x, product.y, product.z, product.w}) {
                const auto halves = mlbased_core::bitcast<half2>(word);
                EXPECT_FLOAT_EQ(32.0F, __half2float(halves.x));
                EXPECT_FLOAT_EQ(32.0F, __half2float(halves.y));
            }
        }
    }
}

TEST_F(MlChestTensorTest, TensorLevelWindowProductsMatchFragmentForms)
{
    using namespace mlbased_core;
    auto& stream = *stream_;
    StagingBuffer<LaneViewParams> params{1};
    StagingBuffer<uint> activations{8 * WARP_SIZE};
    StagingBuffer<uint> output{WARP_SIZE};
    // fp16 words in [-1, 1): distinct per position, finite products
    auto word = [](unsigned i) {
        const float a = static_cast<float>((i * 37U) % 64U) / 32.0F - 1.0F;
        const float b = static_cast<float>((i * 11U + 5U) % 64U) / 32.0F - 1.0F;
        return bitcast<uint>(__floats2half2_rn(a, b));
    };
    uint* words = reinterpret_cast<uint*>(params.data_host());
    for (unsigned i = 0; i < sizeof(LaneViewParams) / 4; ++i) words[i] = word(i);
    for (unsigned i = 0; i < 8 * WARP_SIZE; ++i) activations.data_host()[i] = word(1000U + i);
    ASSERT_EQ(cudaSuccess, params.copy_host_to_device(stream.get()));
    ASSERT_EQ(cudaSuccess, activations.copy_host_to_device(stream.get()));
    ASSERT_EQ(cudaSuccess, output.copy_host_to_device(stream.get()));
    CUfunction function{};
    ASSERT_EQ(cudaSuccess, cudaGetFuncBySymbol(&function, reinterpret_cast<const void*>(laneViewTensorKernel)));
    CUdeviceptr p0 = reinterpret_cast<CUdeviceptr>(params.data_device());
    CUdeviceptr p1 = reinterpret_cast<CUdeviceptr>(activations.data_device());
    CUdeviceptr p2 = reinterpret_cast<CUdeviceptr>(output.data_device());
    void* arguments[]{&p0, &p1, &p2};
    ASSERT_EQ(CUDA_SUCCESS, cuLaunchKernel(function, 1, 1, 1, WARP_SIZE, 1, 1, 0, stream.get(), arguments, nullptr));
    ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream.get()));
    ASSERT_EQ(cudaSuccess, output.copy_device_to_host());
    for (unsigned lane = 0; lane < WARP_SIZE; ++lane) EXPECT_EQ(0U, output.data_host()[lane]) << "lane " << lane;
}

TEST_F(MlChestTensorTest, ReducesAndBroadcastsAcrossTwoWarps)
{
    {
        auto& stream = *stream_;

        constexpr size_t kThreadCount = 2U * WARP_SIZE;
        DriverAllocation output(kThreadCount * sizeof(uint32_t));
        ASSERT_NE(0U, output.get());

        CUfunction function{};
        ASSERT_EQ(cudaSuccess,
                  cudaGetFuncBySymbol(&function,
                                      reinterpret_cast<const void*>(crossWarpReductionKernel)));
        CUdeviceptr outputPointer = output.get();
        void* arguments[] = {&outputPointer};
        ASSERT_EQ(CUDA_SUCCESS,
                  cuLaunchKernel(function,
                                 1,
                                 1,
                                 1,
                                 WARP_SIZE,
                                 CrossWarpTensor::NUM_WARPS,
                                 1,
                                 0,
                                 stream.get(),
                                 arguments,
                                 nullptr));

        std::array<uint32_t, kThreadCount> result{};
        ASSERT_EQ(CUDA_SUCCESS,
                  cuMemcpyDtoHAsync(result.data(),
                                    output.get(),
                                    result.size() * sizeof(result.front()),
                                    stream.get()));
        ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream.get()));

        for (const uint32_t packed : result) {
            const __half2 values = mlbased_core::bitcast<__half2>(packed);
            EXPECT_FLOAT_EQ(32.0F, __half2float(values.x));
            EXPECT_FLOAT_EQ(32.0F, __half2float(values.y));
        }
    }
}

TEST_F(MlChestTensorTest, AllFp8CodesAndBoundaryAccessFormsMatchOnDevice)
{
    using namespace mlbased_core;
    auto& stream = *stream_;
    if (!fp8_supported_) GTEST_SKIP() << "FP8 instructions require SM89 or later";
    StagingBuffer<uint4> output{256 + 126};
    StagingBuffer<uint> input{42};
    fillBoundaryInput<DType::F32>(input.data_host());
    fillBoundaryInput<DType::F16>(input.data_host() + 24);
    fillBoundaryInput<DType::F8>(input.data_host() + 36);
    ASSERT_EQ(cudaSuccess, input.copy_host_to_device(stream.get()));
    ASSERT_EQ(cudaSuccess, output.copy_host_to_device(stream.get()));
    CUfunction function{};
    ASSERT_EQ(cudaSuccess, cudaGetFuncBySymbol(&function, reinterpret_cast<const void*>(fp8AllCodesKernel)));
    CUdeviceptr pointer = reinterpret_cast<CUdeviceptr>(output.data_device());
    void* arguments[]{&pointer};
    ASSERT_EQ(CUDA_SUCCESS, cuLaunchKernel(function, 8, 1, 1, WARP_SIZE, 1, 1, 0, stream.get(), arguments, nullptr));
    ASSERT_EQ(cudaSuccess, cudaGetFuncBySymbol(&function, reinterpret_cast<const void*>(boundaryPoliciesKernel)));
    pointer += 256 * sizeof(uint4);
    CUdeviceptr inputPointer = reinterpret_cast<CUdeviceptr>(input.data_device());
    void* boundaryArguments[]{&pointer, &inputPointer};
    ASSERT_EQ(CUDA_SUCCESS, cuLaunchKernel(function, 1, 1, 1, WARP_SIZE, 1, 1, 0, stream.get(), boundaryArguments, nullptr));
    ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream.get()));
    ASSERT_EQ(cudaSuccess, output.copy_device_to_host());
    for (unsigned code = 0; code < 256; ++code) {
        SCOPED_TRACE(code);
        const auto result = output.data_host()[code];
        if ((code & 0x7FU) == 0x7FU) {
            EXPECT_TRUE(std::isnan(bitcast<float>(result.x)));
            EXPECT_TRUE(std::isnan(bitcast<float>(result.z)));
            EXPECT_EQ(0x7FU, result.y & 0x7FU);
            EXPECT_EQ(0x7FU, result.w & 0x7FU);
        } else {
            const uint expected = bitcast<uint>(detail::fp8_e4m3_to_float(static_cast<uint8_t>(code)));
            EXPECT_EQ(expected, result.x);
            EXPECT_EQ(expected, result.z);
            EXPECT_EQ(code, result.y);
            EXPECT_EQ(code, result.w);
        }
    }
    constexpr float expected[3][7]{{5, 5, 1, 9, 5, 1, 5}, {1, 1, 1, 9, 9, 1, 9}, {0, 0, 1, 9, 0, 0, 0}};
    for (unsigned group = 0; group < 9; ++group) {
        for (unsigned i = 0; i < 14; ++i) {
            const auto result = output.data_host()[256 + 14 * group + i];
            const float value = i < 7 ? expected[group % 3][i] : 1.0F;
            for (const auto bits : {result.x, result.y, result.z, result.w}) {
                EXPECT_FLOAT_EQ(value, bitcast<float>(bits)) << "group=" << group << " case=" << i;
            }
        }
    }
}
#endif

} // namespace
