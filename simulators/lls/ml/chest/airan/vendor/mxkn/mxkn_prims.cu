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

// MXKN hardware primitives for the kernel-faithful golden (cuda_export/mxkn_lib.py, MIXPREC_CHAIN.md).
// Elementwise functions whose result is defined by a hardware approximation (MUFU) or by a libdevice routine compiled
// with the kernel flags (-O3 --use_fast_math, sm_120a).  The golden calls them on torch CUDA tensors through ctypes, so a
// kernel and the golden evaluate the SAME instruction on the same fp32/fp16 input -> bit-identical.
// Build: nvcc -O3 --use_fast_math -shared -Xcompiler -fPIC -gencode arch=compute_120a,code=sm_120a mxkn_prims.cu -o libmxkn_prims.so
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
__device__ __forceinline__ float tanh_approx_f32(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float ex2_approx_ftz(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp_approx_ftz(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float sqrt_approx_ftz(float x) { float y; asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float tanh_approx_f16(float x) {
    __half h = __float2half_rn(x); uint16_t u = __half_as_ushort(h), r;
    asm("tanh.approx.f16 %0, %1;" : "=h"(r) : "h"(u));
    return __half2float(__ushort_as_half(r));
}

// k07_skip1_fp8_common.h skf8::tanh_acc / softclamp_f (K7 / K9 cg_geglu softclamp, tanh mode), same source -> same instructions
__device__ __forceinline__ float skf8_tanh_acc(float x) {
    const float a = fabsf(x);
    const float t = 1.f - 2.f / (__expf(2.f * a) + 1.f);
    return copysignf(t, x);
}

__global__ void unary(int op, const float* __restrict__ in, float* __restrict__ out, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i], y;
    switch (op) {
        case 0: y = tanh_approx_f32(x); break;
        case 1: y = tanh_approx_f16(x); break;          // input rounded to fp16 first
        case 2: y = ex2_approx_ftz(x); break;
        case 5: y = rcp_approx_ftz(x); break;
        case 8: y = sqrt_approx_ftz(x); break;
        case 17: y = exp2f(x); break;                   // as compiled under --use_fast_math
        default: y = __int_as_float(0x7fc00000); break;
    }
    out[i] = y;
}

__global__ void binary(int op, const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], z = b[i], y;
    switch (op) {
        case 0: y = x / z; break;                       // '/' under --use_fast_math
        case 4: y = z * skf8_tanh_acc(fminf(64.f, fmaxf(-64.f, x)) / z); break;   // skf8::softclamp_f(x, beta = z)
        default: y = __int_as_float(0x7fc00000); break;
    }
    out[i] = y;
}
}  // namespace

extern "C" int mxkn_unary(int op, const float* in, float* out, long n, void* stream) {
    if (n <= 0) return 0;
    unary<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(op, in, out, n);
    return (int)cudaGetLastError();
}
extern "C" int mxkn_binary(int op, const float* a, const float* b, float* out, long n, void* stream) {
    if (n <= 0) return 0;
    binary<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(op, a, b, out, n);
    return (int)cudaGetLastError();
}
