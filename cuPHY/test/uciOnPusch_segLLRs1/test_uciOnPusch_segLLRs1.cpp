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

// SegLLRs1 selects each UE by index, so the same UE must produce the same
// CSI1, SCH, and HARQ LLRs for every order of pUciUserIdxs. The canonical
// {0, 1} run is the reference. {1, 0} and a list with a gap ({0, 2}) must
// match that UE's reference. Both descriptor-copy paths are covered.

#include "cuphy.h"

#include <gtest/gtest.h>

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace
{

constexpr uint16_t UNWRITTEN = 0xFFFF;
constexpr int      QM        = 2;
constexpr int      NL        = 1;
constexpr int      DATA_SYMS = 12;

struct RadioUe
{
    uint32_t user_group_index_ = 0;
    uint32_t g_                = 0;
    uint32_t g_csi1_           = 0;
    uint32_t g_harq_           = 0;
    uint32_t g_harq_rvd_       = 0;
    uint32_t n_bits_harq_      = 0;
    uint32_t cinit_            = 0;
    uint8_t  is_data_present_  = 1;
    uint8_t  uci_on_pusch_flag_ = 1;
};

struct UeLlrs
{
    std::vector<uint16_t> csi1;
    std::vector<uint16_t> sch;
    std::vector<uint16_t> harq;
};

struct DeviceMem
{
    std::vector<void*> ptrs;

    ~DeviceMem()
    {
        for(void* ptr : ptrs)
        {
            cudaFree(ptr);
        }
    }

    void* alloc(size_t bytes)
    {
        void* ptr = nullptr;
        if(cudaMalloc(&ptr, bytes == 0 ? 1 : bytes) != cudaSuccess)
        {
            return nullptr;
        }
        ptrs.push_back(ptr);
        return ptr;
    }
};

struct TensorDescs
{
    std::vector<cuphyTensorDescriptor_t> descs;

    ~TensorDescs()
    {
        for(cuphyTensorDescriptor_t desc : descs)
        {
            cuphyDestroyTensorDescriptor(desc);
        }
    }
};

struct SegHandle
{
    cuphyUciOnPuschSegLLRs1Hndl_t handle = nullptr;

    ~SegHandle()
    {
        if(handle != nullptr)
        {
            cuphyDestroyUciOnPuschSegLLRs1(handle);
        }
    }
};

struct AlignedBuf
{
    void* ptr = nullptr;

    AlignedBuf(size_t bytes, size_t align)
    {
        if(align < sizeof(void*))
        {
            align = sizeof(void*);
        }
        if(posix_memalign(&ptr, align, bytes == 0 ? 1 : bytes) != 0)
        {
            ptr = nullptr;
        }
    }

    ~AlignedBuf()
    {
        free(ptr);
    }
};

/**
 * Build one UE's radio parameters for a SegLLRs1 launch.
 *
 * @param[in] group        User-group index.
 * @param[in] g            SCH and CSI2 LLR count.
 * @param[in] g_csi1       CSI1 LLR count.
 * @param[in] g_harq       HARQ LLR count.
 * @param[in] n_bits_harq  HARQ bit count.
 * @param[in] cinit        Scrambling initializer.
 * @return Radio parameters with data and UCI-on-PUSCH enabled. Reserved HARQ LLRs stay zero.
 */
RadioUe make_ue(uint32_t group, uint32_t g, uint32_t g_csi1, uint32_t g_harq, uint32_t n_bits_harq, uint32_t cinit)
{
    RadioUe ue;
    ue.user_group_index_ = group;
    ue.g_                = g;
    ue.g_csi1_           = g_csi1;
    ue.g_harq_           = g_harq;
    ue.n_bits_harq_      = n_bits_harq;
    ue.cinit_            = cinit;
    return ue;
}

/**
 * Record a gtest failure when a CUDA call does not succeed.
 *
 * @param[in] status CUDA result to check.
 * @param[in] what   Label included in the failure message.
 * @return True when status is cudaSuccess. False after recording the failure.
 */
bool check_cuda(cudaError_t status, const char* what)
{
    if(status != cudaSuccess)
    {
        ADD_FAILURE() << what << ": " << cudaGetErrorString(status);
        return false;
    }
    return true;
}

/**
 * Record a gtest failure when a cuPHY call does not succeed.
 *
 * @param[in] status cuPHY result to check.
 * @param[in] what   Label included in the failure message.
 * @return True when status is CUPHY_STATUS_SUCCESS. False after recording the failure.
 */
bool check_cuphy(cuphyStatus_t status, const char* what)
{
    if(status != CUPHY_STATUS_SUCCESS)
    {
        ADD_FAILURE() << what << " status " << static_cast<int>(status);
        return false;
    }
    return true;
}

/**
 * Fill a device tensor with exact FP16 integers.
 *
 * @param[out] dst   Device buffer to write.
 * @param[in]  bytes Number of bytes to fill. Must be a multiple of sizeof(__half).
 * @return True when the host-to-device copy succeeds.
 */
bool fill_tensor(void* dst, size_t bytes)
{
    const size_t        nHalf = bytes / sizeof(__half);
    std::vector<__half> host(nHalf);
    for(size_t i = 0; i < nHalf; ++i)
    {
        // Small integers are exact in FP16 and are never the unwritten sentinel.
        host[i] = __float2half(static_cast<float>(1 + (i % 500)));
    }
    return check_cuda(cudaMemcpy(dst, host.data(), bytes, cudaMemcpyHostToDevice), "fill tensor");
}

/**
 * Copy device LLRs into a host vector.
 *
 * @param[out] dst   Host vector resized to n_half elements.
 * @param[in]  src   Device buffer of n_half FP16 values.
 * @param[in]  n_half Number of FP16 values to read. Zero leaves dst empty.
 * @return True when n_half is zero or the device-to-host copy succeeds.
 */
bool read_bits(std::vector<uint16_t>& dst, const void* src, uint32_t n_half)
{
    dst.assign(n_half, UNWRITTEN);
    if(n_half == 0)
    {
        return true;
    }
    return check_cuda(cudaMemcpy(dst.data(), src, n_half * sizeof(uint16_t), cudaMemcpyDeviceToHost), "read LLRs");
}

/**
 * Fail when any LLR still holds the unwritten sentinel.
 *
 * @param[in] bits  Host LLRs to scan.
 * @param[in] label Name included in the failure message.
 * @return True when every element differs from UNWRITTEN.
 */
bool fully_written(const std::vector<uint16_t>& bits, const std::string& label)
{
    for(size_t i = 0; i < bits.size(); ++i)
    {
        if(bits[i] == UNWRITTEN)
        {
            EXPECT_NE(bits[i], UNWRITTEN) << label << " index " << i << " was not written";
            return false;
        }
    }
    return true;
}

/**
 * Fail when two LLR vectors differ in length or value.
 *
 * @param[in] got   Values produced by the launch.
 * @param[in] ref   Expected values.
 * @param[in] label Name included in the failure message.
 * @return True when the vectors are the same length and equal elementwise.
 */
bool same_bits(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, const std::string& label)
{
    if(got.size() != ref.size())
    {
        EXPECT_EQ(got.size(), ref.size()) << label;
        return false;
    }
    for(size_t i = 0; i < got.size(); ++i)
    {
        if(got[i] != ref[i])
        {
            EXPECT_EQ(got[i], ref[i]) << label << " index " << i;
            return false;
        }
    }
    return true;
}

/**
 * Launch SegLLRs1 once and read back the listed UEs.
 *
 * @param[in]  ues             Per-UE radio parameters. Indexed by the values in uci_user_idxs.
 * @param[in]  n_prbs          PRB count of each user group.
 * @param[in]  uci_user_idxs   UE indexes passed to setup, in launch order.
 * @param[in]  enable_async_copy Nonzero selects the async descriptor-copy path.
 * @param[out] by_ue           LLRs for each UE in ues. Entries not listed in uci_user_idxs stay empty.
 * @return True when setup, launch, and readback succeed.
 */
bool launch_once(const std::vector<RadioUe>&  ues,
                const std::vector<uint16_t>& n_prbs,
                const std::vector<uint16_t>& uci_user_idxs,
                uint8_t                      enable_async_copy,
                std::vector<UeLlrs>&         by_ue)
{
    cudaStream_t strm{};
    if(!check_cuda(cudaStreamCreate(&strm), "create stream"))
    {
        return false;
    }

    DeviceMem  mem;
    TensorDescs tensors;
    std::vector<cuphyTensorPrm_t> eqPrms(n_prbs.size());
    for(size_t grp = 0; grp < n_prbs.size(); ++grp)
    {
        const int nSc    = static_cast<int>(n_prbs[grp]) * 12;
        const int dims[] = {QM, NL, nSc, DATA_SYMS};
        cuphyTensorDescriptor_t desc = nullptr;
        if(!check_cuphy(cuphyCreateTensorDescriptor(&desc), "create tensor") ||
           !check_cuphy(cuphySetTensorDescriptor(desc, CUPHY_R_16F, 4, dims, nullptr, CUPHY_TENSOR_ALIGN_TIGHT), "set tensor"))
        {
            cudaStreamDestroy(strm);
            return false;
        }
        tensors.descs.push_back(desc);
        size_t bytes = 0;
        if(!check_cuphy(cuphyGetTensorSizeInBytes(desc, &bytes), "tensor size"))
        {
            cudaStreamDestroy(strm);
            return false;
        }
        void* addr = mem.alloc(bytes);
        if(addr == nullptr || !fill_tensor(addr, bytes))
        {
            ADD_FAILURE() << "equalizer LLR allocation failed";
            cudaStreamDestroy(strm);
            return false;
        }
        eqPrms[grp].desc  = desc;
        eqPrms[grp].pAddr = addr;
    }

    std::vector<PerTbParams> tbCpu(ues.size());
    for(size_t ue = 0; ue < ues.size(); ++ue)
    {
        auto allocOut = [&](uint32_t nHalf) -> __half* {
            void* ptr = mem.alloc(nHalf * sizeof(__half));
            if(ptr == nullptr)
            {
                return nullptr;
            }
            const size_t bytes = (nHalf == 0 ? 1 : nHalf * sizeof(__half));
            if(cudaMemset(ptr, 0xFF, bytes) != cudaSuccess)
            {
                return nullptr;
            }
            return static_cast<__half*>(ptr);
        };
        tbCpu[ue].Qm             = QM;
        tbCpu[ue].Nl             = NL;
        tbCpu[ue].G              = ues[ue].g_;
        tbCpu[ue].G_csi1         = ues[ue].g_csi1_;
        tbCpu[ue].G_harq         = ues[ue].g_harq_;
        tbCpu[ue].G_harq_rvd     = ues[ue].g_harq_rvd_;
        tbCpu[ue].nBitsHarq      = ues[ue].n_bits_harq_;
        tbCpu[ue].cinit          = ues[ue].cinit_;
        tbCpu[ue].userGroupIndex = ues[ue].user_group_index_;
        tbCpu[ue].isDataPresent  = ues[ue].is_data_present_;
        tbCpu[ue].uciOnPuschFlag = ues[ue].uci_on_pusch_flag_;
        tbCpu[ue].d_csi1LLRs     = allocOut(ues[ue].g_csi1_);
        tbCpu[ue].d_schAndCsi2LLRs = allocOut(ues[ue].g_);
        tbCpu[ue].d_harqLLrs     = allocOut(ues[ue].g_harq_);
        if(tbCpu[ue].d_csi1LLRs == nullptr || tbCpu[ue].d_schAndCsi2LLRs == nullptr || tbCpu[ue].d_harqLLrs == nullptr)
        {
            ADD_FAILURE() << "output allocation failed";
            cudaStreamDestroy(strm);
            return false;
        }
    }

    void* tbGpu = mem.alloc(sizeof(PerTbParams) * ues.size());
    if(tbGpu == nullptr ||
       !check_cuda(cudaMemcpy(tbGpu, tbCpu.data(), sizeof(PerTbParams) * ues.size(), cudaMemcpyHostToDevice), "copy TB params"))
    {
        cudaStreamDestroy(strm);
        return false;
    }

    size_t descBytes = 0;
    size_t descAlign = 0;
    if(!check_cuphy(cuphyUciOnPuschSegLLRs1GetDescrInfo(&descBytes, &descAlign), "descriptor info"))
    {
        cudaStreamDestroy(strm);
        return false;
    }
    AlignedBuf descCpu(descBytes, descAlign);
    void*      descGpu = mem.alloc(descBytes);
    if(descCpu.ptr == nullptr || descGpu == nullptr ||
       !check_cuda(cudaMemset(descGpu, 0, descBytes), "clear GPU descriptor"))
    {
        ADD_FAILURE() << "descriptor allocation failed";
        cudaStreamDestroy(strm);
        return false;
    }
    std::memset(descCpu.ptr, 0, descBytes);

    SegHandle seg;
    if(!check_cuphy(cuphyCreateUciOnPuschSegLLRs1(&seg.handle), "create SegLLRs1"))
    {
        cudaStreamDestroy(strm);
        return false;
    }

    uint8_t dataSymIdxs[14] = {1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 0, 0};
    uint8_t dmrsSymIdxs[14] = {0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<uint16_t> list = uci_user_idxs;
    std::vector<uint16_t> prbs = n_prbs;

    cuphyUciOnPuschSegLLRs1LaunchCfg_t launch{};
    if(!check_cuphy(cuphySetupUciOnPuschSegLLRs1(seg.handle,
                                                static_cast<uint16_t>(list.size()),
                                                list.data(),
                                                tbCpu.data(),
                                                static_cast<PerTbParams*>(tbGpu),
                                                static_cast<uint16_t>(prbs.size()),
                                                eqPrms.data(),
                                                prbs.data(),
                                                0,
                                                14,
                                                12,
                                                dataSymIdxs,
                                                2,
                                                dmrsSymIdxs,
                                                descCpu.ptr,
                                                descGpu,
                                                enable_async_copy,
                                                &launch,
                                                strm),
                   "setup SegLLRs1"))
    {
        cudaStreamDestroy(strm);
        return false;
    }
    if(enable_async_copy == 0 &&
       !check_cuda(cudaMemcpyAsync(descGpu, descCpu.ptr, descBytes, cudaMemcpyHostToDevice, strm), "copy descriptor"))
    {
        cudaStreamDestroy(strm);
        return false;
    }
    if(!check_cuda(cudaStreamSynchronize(strm), "sync setup"))
    {
        cudaStreamDestroy(strm);
        return false;
    }

    const CUDA_KERNEL_NODE_PARAMS& node = launch.kernelNodeParamsDriver;
    EXPECT_EQ(node.gridDimY, list.size());
    const CUresult runStatus = cuLaunchKernel(node.func,
                                              node.gridDimX,
                                              node.gridDimY,
                                              node.gridDimZ,
                                              node.blockDimX,
                                              node.blockDimY,
                                              node.blockDimZ,
                                              node.sharedMemBytes,
                                              strm,
                                              node.kernelParams,
                                              node.extra);
    if(runStatus != CUDA_SUCCESS)
    {
        ADD_FAILURE() << "cuLaunchKernel status " << static_cast<int>(runStatus);
        cudaStreamDestroy(strm);
        return false;
    }
    if(!check_cuda(cudaStreamSynchronize(strm), "sync launch"))
    {
        cudaStreamDestroy(strm);
        return false;
    }

    by_ue.assign(ues.size(), UeLlrs{});
    for(uint16_t ueIdx : list)
    {
        const RadioUe& ue = ues[ueIdx];
        if(!read_bits(by_ue[ueIdx].csi1, tbCpu[ueIdx].d_csi1LLRs, ue.g_csi1_) ||
           !read_bits(by_ue[ueIdx].sch, tbCpu[ueIdx].d_schAndCsi2LLRs, ue.g_) ||
           !read_bits(by_ue[ueIdx].harq, tbCpu[ueIdx].d_harqLLrs, ue.g_harq_))
        {
            cudaStreamDestroy(strm);
            return false;
        }
        const std::string who = "UE" + std::to_string(ueIdx);
        if(!fully_written(by_ue[ueIdx].csi1, who + " CSI1") ||
           !fully_written(by_ue[ueIdx].sch, who + " SCH") ||
           !fully_written(by_ue[ueIdx].harq, who + " HARQ"))
        {
            cudaStreamDestroy(strm);
            return false;
        }
    }

    cudaStreamDestroy(strm);
    return true;
}

/**
 * Compare one UE's CSI1, SCH, and HARQ LLRs with a reference UE.
 *
 * @param[in] got    LLRs from the launch under test.
 * @param[in] got_ue Index into got.
 * @param[in] ref    Reference LLRs.
 * @param[in] ref_ue Index into ref.
 * @param[in] label  Name included in a mismatch message.
 * @return True when CSI1, SCH, and HARQ all match.
 */
bool matches_reference(const std::vector<UeLlrs>& got,
                       uint16_t                   got_ue,
                       const std::vector<UeLlrs>& ref,
                       uint16_t                   ref_ue,
                       const std::string&         label)
{
    return same_bits(got[got_ue].csi1, ref[ref_ue].csi1, label + " CSI1") &&
           same_bits(got[got_ue].sch, ref[ref_ue].sch, label + " SCH") &&
           same_bits(got[got_ue].harq, ref[ref_ue].harq, label + " HARQ");
}

struct Scenario
{
    const char* name;
    RadioUe     ue0;
    RadioUe     ue1;
};

} // namespace

TEST(UciOnPuschSegLLRs1, ListOrderDoesNotChangePerUeLlrs)
{
    const Scenario scenarios[] = {
        {"CSI1-only", make_ue(0, 568, 8, 0, 0, 0x12345), make_ue(1, 280, 8, 0, 0, 0x22346)},
        {"HARQ-enabled", make_ue(0, 520, 8, 48, 8, 0x12345), make_ue(1, 232, 8, 48, 8, 0x22346)},
    };
    const uint16_t kOrders[2][2] = {{0, 1}, {1, 0}};
    const uint8_t  kCopyModes[]  = {0, 1};

    for(const Scenario& scenario : scenarios)
    {
        SCOPED_TRACE(scenario.name);
        const std::vector<RadioUe>  pairUes = {scenario.ue0, scenario.ue1};
        const std::vector<uint16_t> pairPrbs = {2, 1};
        const std::vector<uint16_t> canonical = {0, 1};

        std::vector<UeLlrs> reference;
        ASSERT_TRUE(launch_once(pairUes, pairPrbs, canonical, 0, reference));
        ASSERT_EQ(reference[0].csi1.size(), 8u);
        ASSERT_EQ(reference[1].csi1.size(), 8u);
        ASSERT_EQ(reference[0].sch.size(), scenario.ue0.g_);
        ASSERT_EQ(reference[1].sch.size(), scenario.ue1.g_);
        EXPECT_NE(reference[0].sch.size(), reference[1].sch.size());
        EXPECT_TRUE(reference[0].csi1 != reference[1].csi1);
        if(!reference[0].harq.empty())
        {
            EXPECT_TRUE(reference[0].harq != reference[1].harq);
        }

        for(const uint8_t asyncCopy : kCopyModes)
        {
            for(const auto& order : kOrders)
            {
                SCOPED_TRACE(std::string("list {") + std::to_string(order[0]) + ", " + std::to_string(order[1]) +
                             "} asyncCopy=" + std::to_string(asyncCopy));
                std::vector<UeLlrs> got;
                ASSERT_TRUE(launch_once(pairUes, pairPrbs, {order[0], order[1]}, asyncCopy, got));
                EXPECT_TRUE(matches_reference(got, 0, reference, 0, "UE0"));
                EXPECT_TRUE(matches_reference(got, 1, reference, 1, "UE1"));
            }
        }

        RadioUe gapUe = scenario.ue1;
        gapUe.user_group_index_ = 2;
        RadioUe skipped;
        skipped.user_group_index_ = 1;
        skipped.is_data_present_  = 0;
        skipped.uci_on_pusch_flag_ = 0;
        skipped.cinit_            = 0x11111;
        const std::vector<RadioUe>  gapUes  = {scenario.ue0, skipped, gapUe};
        const std::vector<uint16_t> gapPrbs = {2, 4, 1};
        const uint16_t              gapOrders[2][2] = {{0, 2}, {2, 0}};
        for(const uint8_t asyncCopy : kCopyModes)
        {
            for(const auto& order : gapOrders)
            {
                SCOPED_TRACE(std::string("list {") + std::to_string(order[0]) + ", " + std::to_string(order[1]) +
                             "} asyncCopy=" + std::to_string(asyncCopy));
                std::vector<UeLlrs> got;
                ASSERT_TRUE(launch_once(gapUes, gapPrbs, {order[0], order[1]}, asyncCopy, got));
                EXPECT_TRUE(matches_reference(got, 0, reference, 0, "UE0"));
                EXPECT_TRUE(matches_reference(got, 2, reference, 1, "UE2"));
            }
        }
    }
}
