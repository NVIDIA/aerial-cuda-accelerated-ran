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

#ifndef CUMAC_AIRAN_INFERENCE_KERNELS_H_
#define CUMAC_AIRAN_INFERENCE_KERNELS_H_

// The stage's own kernels around the engine: the copy kernels of IoMode::PinnedHost and the result kernel. Enqueue only;
// no allocation, no synchronization. Also included by CUDA (C++17) translation units.

#include <cstdint>

#include <cuda.h>

#include "airanAbi.h"

namespace cumac_ml::airan {

inline constexpr uint32_t KERNEL_MAX_TENSORS = 4;

/// One tensor of the slot in device memory: [rowCapacity, width] dense rows of `type`.
struct DeviceTensor {
    const void* data  = nullptr;  //!< Device address of row 0.
    uint32_t    width = 0;        //!< Values per row.
    uint32_t    type  = 0;        //!< ScalarType.
};

/// Device addresses of one ring entry, for the result kernel.
struct ResultKernelArgs {
    const SlotHeader* header       = nullptr;  //!< Read: the slot's header (numRows and the identity to echo).
    const RowRecord*  rows         = nullptr;  //!< Read: RowRecord[rowCapacity].
    ResultHeader*     resultHeader = nullptr;  //!< Written: the result header.
    RowResult*        resultRows   = nullptr;  //!< Written: one RowResult per row of the slot.
    uint32_t          rowCapacity  = 0;        //!< Rows of every tensor.
    uint32_t          numInputs    = 0;        //!< Valid entries of `inputs`, at most KERNEL_MAX_TENSORS.
    uint32_t          numOutputs   = 0;        //!< Valid entries of `outputs`, 1 to KERNEL_MAX_TENSORS.
    int32_t           argmaxOutput = -1;       //!< Index of the output whose per-row argmax is written; -1 for none.
    DeviceTensor      inputs[KERNEL_MAX_TENSORS];   //!< Read: checked for non-finite values.
    DeviceTensor      outputs[KERNEL_MAX_TENSORS];  //!< Read: checked for non-finite values, and the argmax source.
};

/**
 * Enqueues a copy of `bytes` from `src` to `dst` done by a kernel: wide loads in flight together for the bulk, 4-byte words
 * for the rest. One pointer is the device alias of the pinned host buffer.
 *
 * @param[in]  stream the stream
 * @param[out] dst    destination, 16-byte aligned
 * @param[in]  src    source, 16-byte aligned
 * @param[in]  bytes  a non-zero multiple of 4
 * @return the launch status, which the caller must check: CUDA_ERROR_INVALID_VALUE for bad arguments; CUDA_SUCCESS means
 *         that the copy is enqueued, not that it completed
 */
[[nodiscard]] CUresult launchHostCopy(CUstream stream, uint8_t* dst, const uint8_t* src, uint64_t bytes);

/**
 * Enqueues the kernel that writes the result block of a slot: per row of header->numRows the echoed identity, the status
 * (inactive, non-finite input, non-finite output, ok) and the argmax of the argmax output; then the result header.
 *
 * @param[in] args   the ring entry's device addresses (ResultKernelArgs says which are read and which are written)
 * @param[in] stream the stream
 * @return the launch status, which the caller must check: CUDA_ERROR_INVALID_VALUE for bad arguments; CUDA_SUCCESS means
 *         that the kernel is enqueued, not that it ran
 */
[[nodiscard]] CUresult launchResultKernel(const ResultKernelArgs& args, CUstream stream);

}  // namespace cumac_ml::airan

#endif  // CUMAC_AIRAN_INFERENCE_KERNELS_H_
