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

#ifndef GENERIC_KERNEL_FUNCTIONS_HPP
#define GENERIC_KERNEL_FUNCTIONS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <optional>
#include <gsl-lite/gsl-lite.hpp>
#include "cuphy.h" // UL_MAX_CELLS_PER_SLOT

/**
 * One device region for launch_kernel_fill_regions: n_words 32-bit words at addr, each set to value.
 * addr must be 4-byte aligned.
 */
struct FillRegion final {
    void*       addr    = nullptr; //!< Device address of the first word
    std::size_t n_words = 0;       //!< Number of 32-bit words to write
    uint32_t    value   = 0;       //!< Bit pattern written to each word
};

/// Most regions that one launch_kernel_fill_regions call fills: one per UL cell of a slot, plus one.
inline constexpr uint32_t MAX_FILL_REGIONS = UL_MAX_CELLS_PER_SLOT + 1;

/// Threads per block of kernel_fill_regions.
inline constexpr uint32_t FILL_REGIONS_THREADS = 256;

/// Most blocks per region of kernel_fill_regions; its grid-stride loop covers a larger region.
inline constexpr uint32_t FILL_REGIONS_MAX_BLOCKS = 128;

/// Kernel parameter of kernel_fill_regions; passed by value (24 B per region).
struct FillRegionsParams final {
    FillRegion region[MAX_FILL_REGIONS]; //!< Grid row blockIdx.y fills region[blockIdx.y]
};

/// One kernel_fill_regions launch, made by make_fill_regions_launch.
struct FillRegionsLaunch final {
    FillRegionsParams params{};      //!< Regions to fill, packed from region[0]
    uint32_t          num_regions{}; //!< Grid height, one row per packed region; 0: no launch
    uint32_t          num_blocks{};  //!< Grid width, in blocks per region
    uint32_t          num_null{};    //!< Entries skipped because the address is null
};

/**
 * Packs the regions of one kernel_fill_regions launch and sizes its grid.
 *
 * Kept apart from launch_kernel_fill_regions so that a host test can check it: the launcher needs
 * a device. Entries with a null address or no words are skipped, so the device never sees them.
 * The grid is wide enough for the largest region, up to FILL_REGIONS_MAX_BLOCKS blocks of
 * FILL_REGIONS_THREADS threads.
 *
 * @param[in] regions  Regions to fill
 * @return The launch, or no value if regions has more than MAX_FILL_REGIONS entries
 */
[[nodiscard]] inline std::optional<FillRegionsLaunch> make_fill_regions_launch(const gsl_lite::span<const FillRegion> regions)
{
    if(regions.size() > MAX_FILL_REGIONS)
    {
        return std::nullopt;
    }
    FillRegionsLaunch launch{};
    std::size_t       max_n_words{};
    for(const FillRegion& region : regions)
    {
        if(region.addr == nullptr)
        {
            ++launch.num_null;
            continue;
        }
        if(region.n_words == 0)
        {
            continue;
        }
        launch.params.region[launch.num_regions++] = region;
        max_n_words = std::max(max_n_words, region.n_words);
    }
    // Round up without first adding FILL_REGIONS_THREADS - 1, which can wrap.
    const std::size_t blocks = max_n_words / FILL_REGIONS_THREADS + (max_n_words % FILL_REGIONS_THREADS != 0 ? 1U : 0U);
    launch.num_blocks = static_cast<uint32_t>(std::min<std::size_t>(blocks, FILL_REGIONS_MAX_BLOCKS));
    return launch;
}

/**
 * @brief Resolved CUfunction handles for the DL compression kernels.
 *
 * Grouped because these 5 handles always travel together (resolve, store, launch).
 */
struct CompressionKernelFunctions final {
    CUfunction compress_0{}; //!< kernel_compress<0> (generic / non-specialized)
    CUfunction compress_9{}; //!< kernel_compress<9>
    CUfunction compress_14{}; //!< kernel_compress<14>
    CUfunction compress_16{}; //!< kernel_compress<16>
    CUfunction mod_compression_qam{}; //!< kernel_mod_compression<QAM_Comp>
};

/**
 * Compression kernel nodes of the DL compression graph.
 *
 * Per slot, at most two compression kernels will execute: one of the kernel_compress variants and one kernel_mod_compression.
 * The numbering reflects kernel launch order in the streams path, or in the graph path if SERIALIZE_COMPRESSION_KERNELS_IN_GRAPH is 1.
 */
enum class CompressionGraphNode : std::size_t {
    BFP_OR_NO_COMPRESSION = 0, ///< kernel_compress<0/9/14/16>: BLOCK_FLOATING_POINT and NO_COMPRESSION cells
    MOD_COMPRESSION,           ///< kernel_mod_compression<QAM_Comp>
    COUNT
};
inline constexpr std::size_t NUM_COMPRESSION_GRAPH_NODES = static_cast<std::size_t>(CompressionGraphNode::COUNT);

/** Index of a compression node in CompressionKernelGraphHelper::nodes. */
[[nodiscard]] constexpr std::size_t compression_graph_node_index(CompressionGraphNode node) { return static_cast<std::size_t>(node); }

/** Bit of a compression node in a node mask (CompressionKernelGraphHelper::enabled_nodes). */
[[nodiscard]] constexpr uint32_t compression_graph_node_bit(CompressionGraphNode node) { return uint32_t{1} << compression_graph_node_index(node); }
static_assert(NUM_COMPRESSION_GRAPH_NODES <= 32, "Compression graph node masks are uint32_t");

/** Kernel function a compression node is built with (the BFP_OR_NO_COMPRESSION node function may change each slot) */
[[nodiscard]] inline CUfunction get_compression_graph_node_initial_func(const CompressionKernelFunctions& comp, CompressionGraphNode node)
{
    switch(node)
    {
    case CompressionGraphNode::BFP_OR_NO_COMPRESSION: return comp.compress_0;
    case CompressionGraphNode::MOD_COMPRESSION:       return comp.mod_compression_qam;
    case CompressionGraphNode::COUNT:                 break;
    }
    return nullptr;
}

/**
 * Compression CUDA graph helper used to launch the DL compression work for a slot.
 *
 * The graph is [start event record] -> [BFP_OR_NO_COMPRESSION and MOD_COMPRESSION kernel nodes, in parallel] -> [stop event record]
 * -> [kernel_multiple_writes: set the GpuComm ready flags of the NICs with U-plane TX].
 *
 * Compression kernel nodes and, if present (common case), the ready flags kernel node and event record nodes are updated every slot.
 * Compression kernels' enabled state is only updated if different than prior launch of the same executable graph.
 *
 * Thread safety: not thread safe. The compression task is the only writer (tasks are serialized by
 * PhyDriverCtx::dl_aggr_compression_task). Slots that share an executable graph (slot & (DL_COMPRESSION_GRAPHS_PER_CTX - 1))
 * must not overlap: the previous launch of an executable graph must have completed before it is updated again.
 */
struct CompressionKernelGraphHelper final {
    CUgraph     graph{};                                                        ///< Graph handle
    CUgraphExec exec_graph{};                                                   ///< Instantiated executable graph
    uint32_t    enabled_nodes{0};                                               ///< Enabled state of the CompressionGraphNode::COUNT compression kernel nodes, one bit per node (compression_graph_node_bit()); all disabled after instantiation. Avoids redundant cuGraphNodeSetEnabled() calls
    std::array<CUgraphNode, NUM_COMPRESSION_GRAPH_NODES> compression_nodes{};   ///< Kernel node per CompressionGraphNode, indexed with compression_graph_node_index()
    CUgraphNode start_evt_node{};                                               ///< Compression start event record node before all compression kernel nodes (present if has_event_nodes true)
    CUgraphNode stop_evt_node{};                                                ///< Compression stop event record node after all the compression kernel nodes (present if has_event_nodes true)
    CUgraphNode ready_flags_node{};                                             ///< kernel_multiple_writes node after the stop event node (present if has_event_nodes true)
    bool        ready_flags_enabled{true};                                      ///< Enabled state of ready_flags_node (created enabled); cache of the exec state, see set_compression_graph_ready_flags
    CUfunction  ready_flags_func{};                                             ///< kernel_multiple_writes handle used to update ready_flags_node
    CUcontext   evt_ctx{};                                                      ///< Context the event nodes are associated with (CUDA >= 13.4)
    bool        has_event_nodes{};                                              ///< false if the events are recorded on the stream instead (i.e., green contexts mode with CUDA < 13.4)
};

/**
 * @brief Resolved CUfunction handles for the generic CUDA kernels in cuphydriver.
 *
 * Populated once at init via init_generic_cuda_kernel_functions() using
 * cudaGetFuncBySymbol, then used by launch_* wrappers with cuLaunchKernel.
 */
struct GenericCudaKernelFunctions final {
    CUfunction print_complex_fp16         = nullptr;
    CUfunction print_hexbytes             = nullptr;
    CUfunction kernel_write               = nullptr;
    CUfunction kernel_fill_regions        = nullptr;
    CUfunction kernel_read                = nullptr;
    CUfunction warmup_kernel              = nullptr;
    CUfunction kernel_wait_update         = nullptr;
    CUfunction kernel_wait_eq             = nullptr;
    CUfunction kernel_wait_neq            = nullptr;
    CUfunction kernel_wait_geq            = nullptr;
    CUfunction kernel_compare             = nullptr;
    CUfunction kernel_check_crc           = nullptr;
    CUfunction kernel_copy                = nullptr;
    CUfunction memset_kernel              = nullptr;
    CompressionKernelFunctions compression; //!< DL compression kernel handles
};

/**
 * @brief Resolve CUfunction handles for all generic CUDA kernels via cudaGetFuncBySymbol.
 *
 * Populates every field in @p funcs.  Must be called after the CUDA context
 * is established (typically during PhyDriverCtx construction).
 *
 * @param[out] funcs  Struct whose CUfunction fields are filled in.
 */
[[nodiscard]] bool init_generic_cuda_kernel_functions(GenericCudaKernelFunctions& funcs);

#endif // GENERIC_KERNEL_FUNCTIONS_HPP
