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

#ifndef ML_BFW_WEIGHTS_IO_H
#define ML_BFW_WEIGHTS_IO_H

/*
 * Cfg-templated binding of the embedded FP16 weight pack onto the M3 body's
 * weight struct.
 *
 * This is the embedded-blob counterpart of the checkpoint repository's
 * samples/include/m3/m3_weights_io.h, which reads one .bin per tensor from a
 * directory. The tensor names, shapes and the fused-QKV construction are
 * identical, so a Gate-1/Gate-2 result measured with the directory loader
 * transfers to this one; only the byte source differs. Runtime file I/O is not
 * permitted in the deployed runtime, which is why the directory loader cannot
 * be used here.
 *
 * Every tensor is uploaded once during initialize() into a single device
 * allocation, and the caller records that allocation so the model can free it.
 */

#include "m3_body_pipeline.h" // ml_bfw_1::layers::M3BodyWeights
#include "ml_bfw_weights.h"

#include <cuda.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <string>
#include <vector>

namespace ml_bfw {

/**
 * Bind every M3 body weight from `pack` into `w`, uploading through one
 * device allocation.
 *
 * Also builds the fused QKV pair (w.qkv_w / w.qkv_b) by stacking [Wq;Wk;Wv]
 * along the out-dim, since the tuned body issues QKV as one GEMM when
 * qkvFuse is set. The stack is assembled host-side, so the upload stays a
 * single H2D transfer with no device-to-device copies.
 *
 * PD is the body's le0 feature packing (see M3FeatPack in m3_shared.h). When it
 * is smaller than Cfg::kDMax the body contracts le0 over the packed feature
 * layout, so this function gathers the matching weight columns. The checkpoint
 * loader does the same gathers in three device kernels; here they run host-side
 * over the staging buffer, which keeps the upload a single H2D transfer and
 * needs no scratch allocation. Same map (m3_pack_to_full and friends), so the
 * two loaders produce identical weights.
 *
 * @param pack parsed embedded weight pack
 * @param w receives device pointers into the uploaded blob
 * @param allocation receives the single device allocation backing every pointer
 * @param stream stream used for the upload
 * @param missingName receives the first tensor that was absent or mis-shaped
 * @return true on success
 */
template <class Cfg, int PD = Cfg::kDMax>
[[nodiscard]] bool bindWeights(const WeightPack& pack,
                               ml_bfw_1::layers::M3BodyWeights& w,
                               CUdeviceptr& allocation,
                               CUstream stream,
                               std::string& missingName)
{
    using Pack = ml_bfw_1::samples::M3FeatPack<Cfg, PD>;
    constexpr int DUE = Cfg::kDUe, DFEAT = Cfg::kDFeat;
    constexpr int DLOCH = Cfg::kDLocalHidden, DLOC = Cfg::kDLocal, DFFN = Cfg::kDFfn;
    constexpr int DKV = Cfg::kNKv * Cfg::kDHead, FH = Cfg::kFilmHidden;
    constexpr int CH = Cfg::kHConvCh, HIN = Cfg::kHConvIn;
    constexpr int DOUT = Cfg::kNPerUeOut, MUH = Cfg::kMuHidden;
    constexpr int NQKV = DUE + 2 * DKV;
    constexpr bool kPacked = PD < Cfg::kDMax;
    constexpr int DFEATP = Pack::kDFeat, KVAR = Pack::kVar, KINV = Pack::kInv;

    // Host staging: gather every tensor in order, remembering each one's offset
    // so the device pointers can be formed after a single upload.
    std::vector<__half> host;
    std::vector<std::size_t> offsets;
    bool ok = true;

    // One allocation means a tensor starts wherever the previous one ended, and
    // the odd-length biases would leave the next tensor on a 2-byte boundary.
    // The body loads weights through 128-bit vector accesses, so every tensor is
    // padded up to that boundary -- the checkpoint loader gets the same guarantee
    // for free from a per-tensor cudaMalloc.
    constexpr std::size_t kAlign = 16 / sizeof(__half);
    auto align = [&]() -> std::size_t {
        host.resize((host.size() + kAlign - 1) / kAlign * kAlign, __half{});
        return host.size();
    };

    auto put = [&](const char* name, std::size_t count) -> std::size_t {
        const std::size_t offset = align();
        if (!ok) {
            return offset;
        }
        const __half* source = pack.tryHost(name, count);
        if (source == nullptr) {
            ok = false;
            missingName = name;
            return offset;
        }
        host.insert(host.end(), source, source + count);
        offsets.push_back(offset);
        return offset;
    };

    const std::size_t oHconvW = put("hconv_w", static_cast<std::size_t>(CH) * HIN);
    const std::size_t oHconvB = put("hconv_b", CH);

    // le0's weight columns follow whatever feature layout the body presents.
    // Unpacked: upload the tensor as-is. Packed: the full tensor is only a
    // gather source, so it never enters the blob -- three narrower views do.
    std::size_t oLe0W = 0, oLe0Var = 0, oLe0Inv = 0;
    if constexpr (!kPacked) {
        oLe0W = put("le0_w", static_cast<std::size_t>(DLOCH) * DFEAT);
    } else if (ok) {
        const __half* le0Full =
            pack.tryHost("le0_w", static_cast<std::size_t>(DLOCH) * DFEAT);
        if (le0Full == nullptr) {
            ok = false;
            missingName = "le0_w";
        } else {
            // `width` columns are gathered; `stride` is the row pitch. Rows are
            // laid down at the pitch and only the first `width` columns written,
            // so any pad column keeps the zero resize() left there.
            auto gather = [&](int width, int stride, auto&& slotToFull) {
                const std::size_t offset = align();
                host.resize(offset + static_cast<std::size_t>(DLOCH) * stride);
                for (int n = 0; n < DLOCH; ++n) {
                    for (int q = 0; q < width; ++q) {
                        host[offset + static_cast<std::size_t>(n) * stride + q] =
                            le0Full[static_cast<std::size_t>(n) * DFEAT + slotToFull(q)];
                    }
                }
                return offset;
            };
            // le0 contracts over the padded feature width so that both operand
            // rows are 16-byte aligned, which is what lets its GEMM take the
            // cp.async staging path instead of a scalar register round-trip. The
            // pad columns pair with the structurally zero feature columns the
            // body lays down at alloc, so the wider contraction is bit-exact.
            oLe0W = gather(DFEATP, Pack::kDFeatStg, [](int q) {
                return ml_bfw_1::samples::m3_pack_to_full<Cfg, PD>(q);
            });
            oLe0Var = gather(KVAR, KVAR, [](int v) {
                return ml_bfw_1::samples::m3_var_slot_to_full<Cfg, PD>(v);
            });
            oLe0Inv = gather(KINV, KINV, [](int i) {
                return ml_bfw_1::samples::m3_inv_slot_to_full<Cfg, PD>(i);
            });
        }
    }
    const std::size_t oLe0B   = put("le0_b", DLOCH);
    const std::size_t oLe2W   = put("le2_w", static_cast<std::size_t>(DLOC) * DLOCH);
    const std::size_t oLe2B   = put("le2_b", DLOC);
    const std::size_t oG0W    = put("g0_w", FH);
    const std::size_t oG0B    = put("g0_b", FH);
    const std::size_t oG2W    = put("g2_w", static_cast<std::size_t>(DUE) * FH);
    const std::size_t oG2B    = put("g2_b", DUE);
    const std::size_t oB0W    = put("b0_w", FH);
    const std::size_t oB0B    = put("b0_b", FH);
    const std::size_t oB2W    = put("b2_w", static_cast<std::size_t>(DUE) * FH);
    const std::size_t oB2B    = put("b2_b", DUE);
    const std::size_t oQW     = put("q_w", static_cast<std::size_t>(DUE) * DUE);
    const std::size_t oQB     = put("q_b", DUE);
    const std::size_t oKW     = put("k_w", static_cast<std::size_t>(DKV) * DUE);
    const std::size_t oKB     = put("k_b", DKV);
    const std::size_t oVW     = put("v_w", static_cast<std::size_t>(DKV) * DUE);
    const std::size_t oVB     = put("v_b", DKV);
    const std::size_t oOW     = put("o_w", static_cast<std::size_t>(DUE) * DUE);
    const std::size_t oOB     = put("o_b", DUE);
    const std::size_t oL1W    = put("l1_w", static_cast<std::size_t>(DFFN) * DUE);
    const std::size_t oL1B    = put("l1_b", DFFN);
    const std::size_t oL2W    = put("l2_w", static_cast<std::size_t>(DUE) * DFFN);
    const std::size_t oL2B    = put("l2_b", DUE);
    const std::size_t oN1W    = put("n1_w", DUE);
    const std::size_t oN1B    = put("n1_b", DUE);
    const std::size_t oN2W    = put("n2_w", DUE);
    const std::size_t oN2B    = put("n2_b", DUE);
    const std::size_t oOh0W   = put("oh0_w", static_cast<std::size_t>(DLOC) * DLOC);
    const std::size_t oOh0B   = put("oh0_b", DLOC);
    const std::size_t oOh2W   = put("oh2_w", static_cast<std::size_t>(DOUT) * DLOC);
    const std::size_t oOh2B   = put("oh2_b", DOUT);
    const std::size_t oMu0W   = put("mu0_w", static_cast<std::size_t>(MUH) * DUE);
    const std::size_t oMu0B   = put("mu0_b", MUH);
    const std::size_t oMu2W   = put("mu2_w", MUH);
    const std::size_t oMu2B   = put("mu2_b", 1);
    if (!ok) {
        return false;
    }

    // Fused QKV: [Wq; Wk; Wv] stacked along the out-dim, biases likewise. The
    // three pieces stay contiguous -- only the stack itself is aligned.
    // Copied out first: appending a range of a vector to itself would read
    // through iterators the append can invalidate.
    auto restage = [&](std::size_t offset, std::size_t count) {
        const std::vector<__half> piece(host.begin() + static_cast<std::ptrdiff_t>(offset),
                                        host.begin() + static_cast<std::ptrdiff_t>(offset + count));
        host.insert(host.end(), piece.begin(), piece.end());
    };
    const std::size_t oQkvW = align();
    restage(oQW, static_cast<std::size_t>(DUE) * DUE);
    restage(oKW, static_cast<std::size_t>(DKV) * DUE);
    restage(oVW, static_cast<std::size_t>(DKV) * DUE);
    const std::size_t oQkvB = align();
    restage(oQB, DUE);
    restage(oKB, DKV);
    restage(oVB, DKV);
    static_cast<void>(NQKV);

    const std::size_t bytes = host.size() * sizeof(__half);
    if (cuMemAlloc(&allocation, bytes) != CUDA_SUCCESS) {
        missingName = "<device allocation>";
        return false;
    }
    if (cuMemcpyHtoDAsync(allocation, host.data(), bytes, stream) != CUDA_SUCCESS
        || cuStreamSynchronize(stream) != CUDA_SUCCESS) {
        missingName = "<weight upload>";
        cuMemFree(allocation);
        allocation = 0;
        return false;
    }

    auto at = [&](std::size_t offset) {
        return reinterpret_cast<const __half*>(allocation) + offset;
    };
    w.hconv_w = at(oHconvW); w.hconv_b = at(oHconvB);
    w.le0_w = at(oLe0W); w.le0_b = at(oLe0B); w.le2_w = at(oLe2W); w.le2_b = at(oLe2B);
    if constexpr (kPacked) {
        w.le0_w_var = at(oLe0Var);
        w.le0_w_inv = at(oLe0Inv);
    }
    w.g0_w = at(oG0W); w.g0_b = at(oG0B); w.g2_w = at(oG2W); w.g2_b = at(oG2B);
    w.b0_w = at(oB0W); w.b0_b = at(oB0B); w.b2_w = at(oB2W); w.b2_b = at(oB2B);
    w.q_w = at(oQW); w.q_b = at(oQB);
    w.k_w = at(oKW); w.k_b = at(oKB);
    w.v_w = at(oVW); w.v_b = at(oVB);
    w.qkv_w = at(oQkvW); w.qkv_b = at(oQkvB);
    w.o_w = at(oOW); w.o_b = at(oOB);
    w.l1_w = at(oL1W); w.l1_b = at(oL1B); w.l2_w = at(oL2W); w.l2_b = at(oL2B);
    w.n1_w = at(oN1W); w.n1_b = at(oN1B); w.n2_w = at(oN2W); w.n2_b = at(oN2B);
    w.oh0_w = at(oOh0W); w.oh0_b = at(oOh0B); w.oh2_w = at(oOh2W); w.oh2_b = at(oOh2B);
    w.mu0_w = at(oMu0W); w.mu0_b = at(oMu0B); w.mu2_w = at(oMu2W); w.mu2_b = at(oMu2B);
    return true;
}

} // namespace ml_bfw

#endif // ML_BFW_WEIGHTS_IO_H
