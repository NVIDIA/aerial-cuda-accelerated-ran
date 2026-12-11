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

/**
 * @file cuda_graph_utils.hpp
 * @brief Utility helpers for building CUDA graph node parameters (Driver API).
 *
 * Shared by cuphydriver and aerial-fh-driver. Avoids duplicating
 * CUgraphNodeParams construction at every graph call site.
 */

#ifndef CUDA_GRAPH_UTILS_HPP
#define CUDA_GRAPH_UTILS_HPP

#include <cuda.h>

/**
 * Build a CUgraphNodeParams for a kernel node.
 *
 * @param[in] func           CUfunction handle to launch.
 * @param[in] gridX          Grid X dimension.
 * @param[in] gridY          Grid Y dimension.
 * @param[in] gridZ          Grid Z dimension.
 * @param[in] blockX         Block X dimension.
 * @param[in] blockY         Block Y dimension.
 * @param[in] blockZ         Block Z dimension.
 * @param[in] sharedMemBytes Shared memory in bytes.
 * @param[in] kernelParams   Pointer to kernel argument array (CUDA copies values at node-add time).
 * @return Populated CUgraphNodeParams ready for cuGraphAddNode or cuGraphExecNodeSetParams.
 */
inline CUgraphNodeParams make_kernel_node_params(CUfunction   func,
                                                  unsigned int gridX,  unsigned int gridY,  unsigned int gridZ,
                                                  unsigned int blockX, unsigned int blockY, unsigned int blockZ,
                                                  unsigned int sharedMemBytes,
                                                  void**       kernelParams)
{
    CUgraphNodeParams p{};
    p.type                  = CU_GRAPH_NODE_TYPE_KERNEL;
    p.kernel.func           = func;
    p.kernel.gridDimX       = gridX;
    p.kernel.gridDimY       = gridY;
    p.kernel.gridDimZ       = gridZ;
    p.kernel.blockDimX      = blockX;
    p.kernel.blockDimY      = blockY;
    p.kernel.blockDimZ      = blockZ;
    p.kernel.sharedMemBytes = sharedMemBytes;
    p.kernel.kernelParams   = kernelParams;
    p.kernel.extra          = nullptr;
    return p;
}


/**
 * Build a CUgraphNodeParams for an event record node.
 *
 * @param[in] event          CUDA event to record
 * @param[in] event_context  CUDA context to associate event node with; esp. important for green contexts
 * @return Populated CUgraphNodeParams ready for cuGraphAddNode or cuGraphExecNodeSetParams.
 */
inline CUgraphNodeParams make_event_record_node_params(CUevent event, CUcontext event_context)
{
    CUgraphNodeParams p{};
    p.type = CU_GRAPH_NODE_TYPE_EVENT_RECORD;
    p.eventRecord.event = event;
#if CUDA_VERSION >= 13040
    // Set the ctx field to associate event node with specific context.
    // Not setting any, will associate the event node with the primary context, the default before CUDA 13.4.
    p.eventRecord.ctx = event_context;
#endif
    return p;
}

/**
 * Build a CUgraphNodeParams for an event wait node.
 *
 * @param[in] event          CUDA event to wait for
 * @return Populated CUgraphNodeParams ready for cuGraphAddNode or cuGraphExecNodeSetParams.
 */
inline CUgraphNodeParams make_event_wait_node_params(CUevent event)
{
    CUgraphNodeParams p{};
    p.type = CU_GRAPH_NODE_TYPE_WAIT_EVENT;
    p.eventWait.event = event;
    return p;
}

#endif // CUDA_GRAPH_UTILS_HPP
