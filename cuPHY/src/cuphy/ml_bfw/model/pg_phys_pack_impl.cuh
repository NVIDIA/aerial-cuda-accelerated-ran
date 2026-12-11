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

#ifndef CUPHY_ML_BFW_PG_PHYS_PACK_IMPL_CUH_INCLUDED_
#define CUPHY_ML_BFW_PG_PHYS_PACK_IMPL_CUH_INCLUDED_

template <class Cfg, int SPB, bool STAGE = true, bool USE_QEXT = false, bool FUSE = false,
          bool TF32 = false, bool HPRESTAGE = false, bool H16RECON = false,
          bool FUSE_BS = false, bool MIXED = false>
__global__ void __maxnreg__((Cfg::kK == 16 ? 128 : wood_maxnreg(Cfg::kK, SPB, TF32, FUSE_BS)))
wmmse_phys_wood_kernel_w2_pack_mixed(const float2* __restrict__ H,
                                          const float2* __restrict__ Sinv,
                                          const float2* __restrict__ T,
                                          const float* __restrict__ mu, float2* __restrict__ V,
                                          int nbatch,
                                          const float2* __restrict__ Qext = nullptr,
                                          const __half* __restrict__ raw = nullptr,
                                          const float2* __restrict__ S0pad = nullptr,
                                          const float2* __restrict__ T0pad = nullptr,
                                          const __half* __restrict__ mu_rel = nullptr,
                                          const float* __restrict__ Hen = nullptr, int dMax = 0,
                                          float* __restrict__ Vre = nullptr,
                                          float* __restrict__ Vim = nullptr,
                                          __half2* __restrict__ Vh = nullptr,
                                          const __half2* __restrict__ H16 = nullptr,
                                          const int* __restrict__ offsets = nullptr,
                                          int offsetStride = 0,
                                          const ml_bfw::AdaptEntry* entries = nullptr) {
    using namespace ml_bfw_1::layers;
    constexpr int N = Cfg::kNAnt;
    constexpr int K = Cfg::kK;
    constexpr int D = Cfg::kDStreams;
    constexpr int NUE = MIXED ? Cfg::kNUe : (K / D);
    const unsigned FULL = 0xffffffffu;
    // PACK: store the Hermitian Gram / Cholesky-factor scratch Q in packed
    // lower-triangular layout (K*K -> K(K+1)/2). Q is Hermitian through the
    // Gram/M phases and lower-triangular as the factor L, so only its lower
    // triangle is ever needed; the one full-matrix consumer (G = Q@T) rebuilds
    // the upper half by conjugation on read. Halving Q's footprint cuts this
    // scored K32/STAGE=false path's per-CTA smem ~16.1KB -> ~12.3KB, lifting the
    // shared-memory occupancy cap (~5 -> ~8 CTA/SM) so the residual latency-bound
    // G=Q@T / M / Cholesky / solve / V_un phases -- what the Gram-CSE left after
    // removing the Q-build reduction -- get more resident warps to hide their
    // mandatory barriers. Entirely fp32: the only numerical departure from the
    // square kernel is the conj reconstruction of the upper Gram in G=Q@T, a
    // ~1-ULP reassociation (~0.07% L2 / <=0.006 dB, far inside Gate-1 2% and the
    constexpr bool PACK = !STAGE;
    constexpr bool PADSQ = PACK && (SPB == 1 || (SPB == 2 && K == 16));
    // PACK non-PADSQ uses the column-pair-interleaved tiled factor: K/2 pairs, each a
    // rows-[2c,K) x 2-column rectangle -> K(K+2)/2 float2 (vs the plain packed K(K+1)/2;
    // the +K/2 is per-pair upper-triangle pad in the first row, never read/written).
    constexpr int QSZ = PADSQ ? (K * (K + 1)) : (PACK ? (K * (K + 2) / 2) : (K * K));
    constexpr int RPAD = 8;
    constexpr int RLD = HPRESTAGE ? (K + RPAD) : K;
    constexpr bool RECONPAD = TF32 && !HPRESTAGE && !STAGE && (SPB == 2) && (K == 32);
    constexpr int  RRLD = RECONPAD ? (K + 4) : K;
    constexpr int  QF2 = RECONPAD ? (QSZ < 16 * RRLD ? 16 * RRLD : QSZ) : QSZ;  // q also hosts padded Hr|Hi
    constexpr int  ZF2 = RECONPAD ? (K * RRLD) : (K * K);                        // z also hosts padded Zr|Zi
    static_assert((K == 16 && (NUE == 4 || NUE == 8)) ||
                  (K == 32 && (NUE == 8 || NUE == 16)),
                  "only the four qualified masked canvas families");
    static_assert(SPB == 2 && !STAGE && USE_QEXT && FUSE && !TF32
                  && !HPRESTAGE && !H16RECON && !FUSE_BS && MIXED,
                  "preserve accepted masked scalar SPB2 specialization");
    struct PhysicsScratch {
    float2 Hs[STAGE ? SPB * N * K : 1];
    __align__(16) float2 Q[SPB * QF2];  // 16 B-aligned: tiled factor trailing update reads q as float4 (LDS.128)
    __align__(16) float2 Z[SPB * ZF2];  // 16 B-aligned: fp16 recon reads z as float4 (LDS.128)
    float invd[SPB * K];
    float pw[SPB * 2];
    // Dedicated bf16 channel-plane scratch (Hr/Hi) for the K16 tensor-core V_un path.
    // At K16, N=64 > 2K=32, so 2*N*K bf16 will not fit in the z region reused at K32;
    // this buffer holds it per sample. Sized 1 (unused) at K32, which keeps the K32
    // path's in-place z reuse -- and its shared footprint -- bit-for-bit unchanged.
    // ~8 KB/CTA at K16 sits under the register-limited 5 CTA/SM residency (ncu: L16 w2
    // uses 9.36 KB static with ~90 KB of shared headroom), so occupancy is unaffected.
    __nv_bfloat16 Hbf[(!STAGE && K == 16) ? SPB * 2 * N * K : 1];
    float Hcc[(!STAGE && K == 16 && TF32 && !HPRESTAGE) ? SPB * 4 * 16 * K : 1];
    float Hpre[HPRESTAGE ? SPB * 2 * N * RLD : 1];
    float Zpre[HPRESTAGE ? SPB * 2 * K * RLD : 1];
    // FUSE: compact per-UE D x D block-diagonal Sinv / Tblk (produced in the
    // prologue from the raw body output). SPB*NUE*D*D float2 = SPB*K*D = 512 B
    // each at K32 -- ~1 KB total, keeping the shared-capped kernel at 7 CTA/SM.
    float2 Sinv_sh[FUSE ? SPB * NUE * D * D : 1];
    float2 Tblk_sh[FUSE ? SPB * NUE * D * D : 1];
    int ueOf[MIXED ? SPB * K : 1];
    int blkOf[MIXED ? SPB * K : 1];
    int rkOf[MIXED ? SPB * K : 1];
    int offSh[MIXED ? SPB * (NUE + 1) : 1];
    };
    union __align__(16) SharedLifetime {
        PhysicsScratch physics;
        ml_bfw::PackShared<K> pack;
    };
    __shared__ SharedLifetime shared;
    auto& Hs = shared.physics.Hs;
    auto& Q = shared.physics.Q;
    auto& Z = shared.physics.Z;
    auto& invd = shared.physics.invd;
    auto& pw = shared.physics.pw;
    auto& Hbf = shared.physics.Hbf;
    auto& Hcc = shared.physics.Hcc;
    auto& Hpre = shared.physics.Hpre;
    auto& Zpre = shared.physics.Zpre;
    auto& Sinv_sh = shared.physics.Sinv_sh;
    auto& Tblk_sh = shared.physics.Tblk_sh;
    auto& ueOf = shared.physics.ueOf;
    auto& blkOf = shared.physics.blkOf;
    auto& rkOf = shared.physics.rkOf;
    auto& offSh = shared.physics.offSh;


    const int s = threadIdx.x / 64;
    const int t = threadIdx.x % 64;
    const int w2 = t >> 5;
    const int lane = t & 31;
    const int b = blockIdx.x * SPB + s;
    const bool active = (b < nbatch);
    int* const ueOfS = ueOf + s * K;
    int* const blkOfS = blkOf + s * K;
    int* const rkOfS = rkOf + s * K;
    int* const offS = offSh + s * (NUE + 1);

    if constexpr (MIXED) {
        const int* row = offsets + (active ? static_cast<size_t>(b) * offsetStride : 0);
        for (int k = t; k < K; k += 64) {
            ueOfS[k] = 0;
            blkOfS[k] = 0;
            rkOfS[k] = 0;
        }
        for (int u = t; u <= NUE; u += 64)
        {
            offS[u] = active ? row[u] : 0;
        }
        __syncthreads();
        for (int u = t; u < NUE; u += 64) {
            const int o = offS[u], rank = offS[u + 1] - o;
            for (int i = 0; i < rank; ++i) {
                ueOfS[o + i] = u;
                blkOfS[o + i] = o;
                rkOfS[o + i] = rank;
            }
        }
        __syncthreads();
    }

    float2* q = Q + s * QF2;
    float2* z = Z + s * ZF2;
    float* id = invd + s * K;
    const size_t hoff = static_cast<size_t>(b) * N * K;
    const size_t koff = static_cast<size_t>(b) * K * K;
    // mu_e = mu_rel * Hen + 1 folded in (was k_decode's ue==0 write to global dmu).
    float muv;
    if constexpr (FUSE)
    {
        muv = active ? (__half2float(mu_rel[b]) * Hen[b] + 1.0f) : 1.0f;
    }
    else
    {
        muv = active ? mu[b] : 1.0f;
    }
    const float inv_mu = 1.0f / muv;

    const float2* hb;
    if constexpr (STAGE) {
        float2* hs = Hs + s * N * K;
        if (active)
        {
            for (int e = t; e < N * K; e += 64)
            {
                hs[e] = H[hoff + e];
            }
        }
        __syncthreads();
        hb = hs;
    } else {
        hb = H + (active ? hoff : 0);
    }

    // gen188-0753: factorization-window prestage of the recon's first M-tile (tile w2) fp16
    // channel operand. Declared at kernel scope; loaded below just before the Cholesky so its
    // cold global fetch overlaps warp-0's exposed serial factorization + the forward/back-solve
    // (far more hiding than the recon-entry z-plane build), then consumed at the recon prologue
    // -- its live range ends before the recon MMA register peak. Fires only on the K32 H16RECON
    // FUSE_BS path (grid-starved single-subset L32/B408); byte-identical elsewhere.
    constexpr bool RECON_PRE = (K == 32) && H16RECON && FUSE_BS;
    __half2 hcur_pre[RECON_PRE ? 16 : 1];

    // Q[a,b] = sum_n H[n,a] conj(H[n,b]) -- the channel Gram. USE_QEXT reads the
    // once-per-inference precomputed Gram (pg::gram) with a coalesced K*K load
    // instead of rebuilding it here via an O(N*K^2) reduction that this 19%-occupancy
    // kernel cannot latency-hide. Bit-exact: Qext was built with the SAME c_mul_conjb
    // and n=0..N-1 order, so q[e] is identical either way. koff indexes this sample's
    // K*K tile; guarded by `active` so padding blocks never read past dQ's batch*K*K.
    if constexpr (USE_QEXT) {
        if constexpr (PACK) {
            // Load the LOWER triangle of the precomputed Gram into packed q. The
            // load is bit-identical to the reduction it replaces (Qext was built
            // with the same c_mul_conjb / n=0..N-1 order), so packed q here matches
            // the non-QEXT PACK build; the upper half is rebuilt by conj in step 2.
            for (int e = t; e < K * K; e += 64) {
                const int a = e / K, bb = e % K;
                if (bb > a)
                {
                    continue; // lower triangle only
                }
                if (active)
                {
                    __pipeline_memcpy_async(&q[qoff<K, PACK, PADSQ>(a, bb)], &Qext[koff + a * K + bb],
                                            sizeof(float2));
                }
                else
                {
                    q[qoff<K, PACK, PADSQ>(a, bb)] = make_float2(0.0f, 0.0f);
                }
            }
            __pipeline_commit();                            // drained by wait_prior below
        } else {
            for (int e = t; e < K * K; e += 64) {
                if (active)
                {
                    __pipeline_memcpy_async(&q[e], &Qext[koff + e], sizeof(float2));
                }
                else
                {
                    q[e] = make_float2(0.0f, 0.0f);
                }
            }
            __pipeline_commit();                            // drained by wait_prior below
        }
    } else if constexpr (PADSQ) {
        for (int e = t; e < K * K; e += 64) {
            const int a = e / K, bb = e % K;
            if (bb > a)
            {
                continue; // lower triangle only
            }
            float2 acc = make_float2(0.0f, 0.0f);
            for (int n = 0; n < N; ++n)
            {
                acc = c_add(acc, c_mul_conjb(hb[n * K + a], hb[n * K + bb]));
            }
            q[a * (K + 1) + bb] = acc;
        }
    } else if constexpr (PACK) {
        // Non-QEXT self-build (probe / parity path): write the lower triangle at the
        // pair-tiled offset so it matches the tiled qoff every consumer reads. Iterating
        // the lower-triangle (a,bb) is the same value set as the old packed-index walk,
        // same c_mul_conjb / n-order -> bit-identical acc, only the storage offset changes.
        for (int e = t; e < K * K; e += 64) {
            const int a = e / K, bb = e % K;
            if (bb > a)
            {
                continue; // lower triangle only
            }
            float2 acc = make_float2(0.0f, 0.0f);
            for (int n = 0; n < N; ++n)
            {
                acc = c_add(acc, c_mul_conjb(hb[n * K + a], hb[n * K + bb]));
            }
            q[qoff<K, PACK, PADSQ>(a, bb)] = acc;
        }
    } else {
        for (int e = t; e < K * K; e += 64) {
            const int a = e / K, bb = e % K;
            float2 acc = make_float2(0.0f, 0.0f);
            for (int n = 0; n < N; ++n)
            {
                acc = c_add(acc, c_mul_conjb(hb[n * K + a], hb[n * K + bb]));
            }
            q[e] = acc;
        }
    }

    // FUSED DECODE PROLOGUE (op_decode folded in): one thread per (sample-in-block,
    // UE) rebuilds that UE's D x D Sp/Tp = baseline(S0pad/T0pad) + residual(raw),
    // inverts Sp (D x D Hermitian, closed form -- matches k_decode bit-for-bit) and
    // writes the compact blocks to shared. Runs concurrently with the Q-load above
    // (independent global reads -> more memory-level parallelism), covered by the
    // same barrier below. Each UE has one worker; mixed rank-four canvases
    // assign those workers to separate warps by rank below.
    if constexpr (FUSE) {
        // On rank-four mixed canvases, decode each rank on a separate warp.
        // The original packed worker row serializes the rank-1/2/3/4 inverses.
        // Keep the solver's sample mapping independent from decode's packed row.
        constexpr bool rankDecode = MIXED && K == 4 * NUE;
        static_assert(!rankDecode || (SPB == 2 && SPB * NUE <= 32),
                      "Rank decode uses four warps and one packed lane row");
        const int uidx = rankDecode ? static_cast<int>(threadIdx.x) % 32
                                    : static_cast<int>(threadIdx.x);
        bool decodeWorker = uidx < SPB * NUE;
        if constexpr (rankDecode) {
            const int ss = uidx / NUE, ue = uidx % NUE;
            const int rank = decodeWorker ? offSh[ss * (NUE + 1) + ue + 1]
                                               - offSh[ss * (NUE + 1) + ue] : 0;
            const int warpRank = threadIdx.x / 32 == 0 ? 4 : threadIdx.x / 32;
            decodeWorker = decodeWorker && (rank == warpRank || (rank == 0 && warpRank == 1));
        }
        if (decodeWorker) {
            const int ss = uidx / NUE;
            const int ue = uidx - ss * NUE;
            const int bpg = blockIdx.x * SPB + ss;
            float2* sinv_b = Sinv_sh + static_cast<size_t>(uidx) * (D * D);
            float2* tblk_b = Tblk_sh + static_cast<size_t>(uidx) * (D * D);
            if constexpr (MIXED) {
                #pragma unroll
                for (int e = 0; e < D * D; ++e) {
                    sinv_b[e] = make_float2(0.0f, 0.0f);
                    tblk_b[e] = make_float2(0.0f, 0.0f);
                }
            }
            // Decode packs SPB*NUE workers at the start of the CTA; its sample
            // index is ss, whereas offS follows the 64-thread solver group s.
            // Adjacent samples may carry different rank layouts.
            const int rank = MIXED ? offSh[ss * (NUE + 1) + ue + 1]
                                        - offSh[ss * (NUE + 1) + ue] : D;
            if (bpg < nbatch && rank > 0) {
                const int nS = dMax * dMax;
                const int nPerUeOut = 3 * nS;                    // s-head + 2*(t-head)
                const size_t rBase = (static_cast<size_t>(bpg) * NUE + ue) * nPerUeOut;
                const size_t pBase = (static_cast<size_t>(bpg) * NUE + ue) * nS;  // float2 corner
                float Sr[D][D], Si[D][D], Tr[D][D], Ti[D][D];
                #pragma unroll
                for (int i = 0; i < D; ++i)
                {
                    #pragma unroll
                    for (int j = 0; j < D; ++j) {
                        if (MIXED && (i >= rank || j >= rank)) {
                            Sr[i][j] = 0.0f; Si[i][j] = 0.0f;
                            Tr[i][j] = 0.0f; Ti[i][j] = 0.0f;
                            continue;
                        }
                        const int e = i * dMax + j, eT = j * dMax + i;
                        const float sij = __half2float(raw[rBase + e]);
                        const float sji = __half2float(raw[rBase + eT]);
                        const float dSr = 0.5f * (sij + sji);    // Hermitian real
                        const float dSi = 0.5f * (sij - sji);    // Hermitian imag
                        const float dTr = __half2float(raw[rBase + nS + 2 * e]);
                        const float dTi = __half2float(raw[rBase + nS + 2 * e + 1]);
                        const float2 s0 = S0pad[pBase + e];
                        const float2 t0 = T0pad[pBase + e];
                        Sr[i][j] = s0.x + dSr;
                        Si[i][j] = s0.y + dSi;
                        Tr[i][j] = t0.x + dTr;
                        Ti[i][j] = t0.y + dTi;
                    }
                }
                // Inverse of the D x D Hermitian block, projected onto the PD
                // cone first. This kernel's own Cholesky below consumes S^-1,
                // and the body residual added to s0 above does not guarantee
                // definiteness; 1/(det + eps) is not a guard because det is
                // signed. See samples/include/physics/spd_inverse.h.
                // d = 1 and d = 2 keep their closed forms verbatim: they are what the
                // 8x2 / 16x2 deployment points run, and k_decode is reproduced
                // bit-for-bit against them. d >= 3 has no closed form (the span{I, M}
                // identity spdInverse2 exploits is special to 2x2), so it diagonalizes
                // via spdInverseN. Selected with `if constexpr` so no instantiation
                // carries the other path's code.
                float Ir[D][D], Ii[D][D];
                #pragma unroll
                for (int i = 0; i < D; ++i)
                {
                    #pragma unroll
                    for (int j = 0; j < D; ++j) { Ir[i][j] = 0.0f; Ii[i][j] = 0.0f; }
                }
                if constexpr (D == 1) {
                    Ir[0][0] = ml_bfw_1::samples::spd::spdInverse1(Sr[0][0]);
                } else if constexpr (D == 2) {  // [[a, b],[conj b, d]], a,d real
                    float I2r[2][2], I2i[2][2];
                    ml_bfw_1::samples::spd::spdInverse2(Sr[0][0], Sr[1][1], Sr[0][1],
                                                      Si[0][1], I2r, I2i);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                    {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) { Ir[i][j] = I2r[i][j]; Ii[i][j] = I2i[i][j]; }
                    }
                } else if constexpr (MIXED) {
                    ml_bfw_1::samples::spd::spdInverseRank<D>(rank, Sr, Si, Ir, Ii);
                } else {
                    // Same PD projection, reached by Jacobi. Sr/Si are read again
                    // below to build Tblk, and spdInverseN copies its input, so the
                    // block survives the call.
                    ml_bfw_1::samples::spd::spdInverseN<D>(Sr, Si, Ir, Ii);
                }
                #pragma unroll
                for (int i = 0; i < D; ++i)
                {
                    #pragma unroll
                    for (int j = 0; j < D; ++j) {
                        if (MIXED && (i >= rank || j >= rank))
                        {
                            continue;
                        }
                        sinv_b[i * D + j] = make_float2(Ir[i][j], Ii[i][j]);
                        tblk_b[i * D + j] = make_float2(Tr[i][j], Ti[i][j]);
                    }
                }
            }
        }
    }
    if constexpr (USE_QEXT)
    {
        __pipeline_wait_prior(0);
    }
    __syncthreads();

    // 2) G = Q @ T -> Z. The one full-Hermitian consumer of Q. PACK reads Q[a][bb]
    // so the compiler fully unrolls it and the K shared loads pipeline; `a` is warp-
    // uniform so the lower/upper select is branch-uniform (no divergence). NOT bit-
    // exact vs the square path (the conj reconstruction rounds the imag FMA ~1 ULP
    // differently) but far inside Gate-1 2% / 0.5 dB MI. Order (bb=0..K-1) unchanged.
    // T (dTblk) is structurally block-diagonal: only the D x D diagonal block of
    // each UE is ever non-zero (zero_blockdiag memsets the K*K buffer to exact 0,
    // k_decode writes only rows/cols [u*D, u*D+D) per UE u; the standalone
    // verifier's build_block_diag zeros then fills the same D x D blocks). So for
    // output column k the only non-zero T[bb][k] are the D rows bb in k's own UE
    // block [base, base+D), base=(k/D)*D. The other K-D contraction terms multiply
    // an EXACT zero and add exactly nothing (finite + 0.0 == finite), so summing
    // only those D rows -- in the same increasing-bb order -- is BIT-EXACT while
    // cutting the per-element contraction (and its T global-read traffic) from K to
    // D. D=kDStreams is a compile-time constexpr; the K-D skipped iterations were
    // provably-zero work, not a dropped/partial output.
    // FUSE reads T from the compact shared block instead of global dTblk: for
    // column k the D non-zero rows are k's own UE block, so T[bb][k] (bb=base+i)
    // maps to Tblk_sh[ue=k/D][row i][col k-base] -- bit-identical to the global
    // read it replaces.
    if constexpr (PACK) {
        for (int e = t; e < K * K; e += 64) {
            const int a = e / K, k = e % K;
            const int base = MIXED ? blkOfS[k] : (k / D) * D;
            const int rank = MIXED ? rkOfS[k] : D;
            const int ue = MIXED ? ueOfS[k] : (k / D);
            float2 acc = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int i = 0; i < D; ++i) {
                if constexpr (MIXED)
                {
                    if (i >= rank)
                    {
                        break;
                    }
                }
                const int bb = base + i;
                const bool lo = (bb <= a);
                const float2 v = q[lo ? qoff<K, PACK, PADSQ>(a, bb) : qoff<K, PACK, PADSQ>(bb, a)];
                const float2 qab = lo ? v : make_float2(v.x, -v.y);  // Q[a][bb]=conj(Q[bb][a])
                float2 tval;
                if constexpr (FUSE)
                {
                    tval = Tblk_sh[(s * NUE + ue) * (D * D) + i * D + (k - base)];
                }
                else
                {
                    tval = T[koff + bb * K + k];
                }
                acc = c_add(acc, c_mul(qab, tval));
            }
            z[e] = acc;
        }
    } else {
        for (int e = t; e < K * K; e += 64) {
            const int a = e / K, k = e % K;
            const int base = MIXED ? blkOfS[k] : (k / D) * D;
            const int rank = MIXED ? rkOfS[k] : D;
            const int ue = MIXED ? ueOfS[k] : (k / D);
            float2 acc = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int i = 0; i < D; ++i) {
                if constexpr (MIXED)
                {
                    if (i >= rank)
                    {
                        break;
                    }
                }
                const int bb = base + i;
                float2 tval;
                if constexpr (FUSE)
                {
                    tval = Tblk_sh[(s * NUE + ue) * (D * D) + i * D + (k - base)];
                }
                else
                {
                    tval = T[koff + bb * K + k];
                }
                acc = c_add(acc, c_mul(q[a * K + bb], tval));
            }
            z[e] = acc;
        }
    }
    __syncthreads();

    // 3) M = S^{-1} + (1/mu) Q  (Hermitian). PACK writes the lower triangle only
    // (Cholesky/solve read row>=col); S^{-1} is read from its square global layout.
    // FUSE splits this into a uniform (1/mu)Q pass and a compact block-diagonal
    // S^{-1} add read from shared -- bit-exact (si.x + inv_mu*qq.x == inv_mu*qq.x +
    // si.x; +kMEps last, same as before), and it drops the K x K global S^{-1} read
    // WITHOUT the divergent branch a per-element load-skip needs (gen10-0041).
    if constexpr (FUSE) {
        if constexpr (PACK) {
            for (int e = t; e < K * K; e += 64) {
                const int a = e / K, bb = e % K;
                if (bb > a)
                {
                    continue;
                }
                const int idx = qoff<K, PACK, PADSQ>(a, bb);
                float2 qq = q[idx];
                q[idx] = make_float2(inv_mu * qq.x, inv_mu * qq.y);
            }
        } else {
            for (int e = t; e < K * K; e += 64) {
                float2 qq = q[e];
                q[e] = make_float2(inv_mu * qq.x, inv_mu * qq.y);
            }
        }
        __syncthreads();
        float2* sinv_s = Sinv_sh + s * NUE * D * D;
        for (int c = t; c < NUE * D * D; c += 64) {
            const int u = c / (D * D), cc = c % (D * D), i = cc / D, j = cc % D;
            if constexpr (PACK)
            {
                if (j > i)
                {
                    continue;
                }
            } // PACK stores lower tri
            int a, bb;
            if constexpr (MIXED) {
                const int rank = offS[u + 1] - offS[u];
                if (i >= rank || j >= rank)
                {
                    continue;
                }
                a = offS[u] + i;
                bb = offS[u] + j;
            } else {
                a = u * D + i;
                bb = u * D + j;
            }
            const int idx = qoff<K, PACK, PADSQ>(a, bb);
            const float2 si = sinv_s[c];
            float2 m = q[idx];
            m.x += si.x;
            m.y += si.y;
            if (i == j)
            {
                m.x += Cfg::kMEps;
            }
            q[idx] = m;
        }
        if constexpr (MIXED) {
            const int kReal = offS[NUE];
            for (int k = t + kReal; k < K; k += 64)
            {
                q[qoff<K, PACK, PADSQ>(k, k)].x += Cfg::kMEps;
            }
        }
    } else if constexpr (PACK) {
        for (int e = t; e < K * K; e += 64) {
            const int a = e / K, bb = e % K;
            if (bb > a)
            {
                continue;
            }
            const int idx = qoff<K, PACK, PADSQ>(a, bb);
            float2 qq = q[idx], si = Sinv[koff + e];
            float2 m = make_float2(si.x + inv_mu * qq.x, si.y + inv_mu * qq.y);
            if (a == bb)
            {
                m.x += Cfg::kMEps;
            }
            q[idx] = m;
        }
    } else {
        for (int e = t; e < K * K; e += 64) {
            float2 qq = q[e], si = Sinv[koff + e];
            float2 m = make_float2(si.x + inv_mu * qq.x, si.y + inv_mu * qq.y);
            if ((e / K) == (e % K))
            {
                m.x += Cfg::kMEps;
            }
            q[e] = m;
        }
    }
    __syncthreads();

    constexpr bool TEMPORAL_OVL = HPRESTAGE;
    if constexpr (TEMPORAL_OVL) {
        constexpr int GRP = 2;
        constexpr int TU_FACT   = (K == 16) ? (K - 1) : 8;
        constexpr int JB_UNROLL = (K == 16) ? (K / GRP) : 1;
        float dacc = 0.0f;                                 // running diagonal accumulator (warp-0, lane owns row lane)
        #pragma unroll (JB_UNROLL)
        for (int jb = 0; jb < K; jb += GRP) {
            if (w2 == 0) {                                 // warp-0: Cholesky columns [jb, jb+GRP)
                #pragma unroll
                for (int jj = 0; jj < GRP; ++jj) {
                    const int j = jb + jj;
                    if (j >= K)
                    {
                        break;
                    }
                    chol_col<K, PACK, PADSQ, TU_FACT>(q, id, j, lane, dacc, FULL, Cfg::kDiagEps);
                    __syncwarp();                          // finalize column j before column j+1 reads it
                }
            } else if (lane < K) {                         // warp-1: forward steps [jb-GRP, jb) (prev group)
                #pragma unroll
                for (int jj = 0; jj < GRP; ++jj) {
                    const int i = jb - GRP + jj;
                    if (i < 0)
                    {
                        continue;
                    }
                    const int k = lane;
                    float2 sv = z[i * K + k];
                    for (int p = 0; p < i; ++p)
                    {
                        sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, p)], z[p * K + k]));
                    }
                    const float ri = id[i];
                    z[i * K + k] = make_float2(sv.x * ri, sv.y * ri);
                }
            }
            __syncthreads();                               // publish L cols [jb,jb+GRP) + forward z[jb-GRP,jb)
        }
        if (w2 == 1 && lane < K) {
            #pragma unroll
            for (int jj = 0; jj < GRP; ++jj) {
                const int i = K - GRP + jj;
                if (i < 0)
                {
                    continue;
                }
                const int k = lane;
                float2 sv = z[i * K + k];
                #pragma unroll
                for (int p = 0; p < i; ++p)
                {
                    sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, p)], z[p * K + k]));
                }
                const float ri = id[i];
                z[i * K + k] = make_float2(sv.x * ri, sv.y * ri);
            }
        }
        __syncthreads();                                   // full forward z published before back-solve

        if constexpr (K == 32) {
            constexpr int SR = 4;                          // exposed-tail rows [0,SR); [SR,K) hidden
            constexpr int LD = PADSQ ? (K + 1) : K;        // PADSQ always true under HPRESTAGE (SPB=1)
            float* Hr1 = Hpre + s * 2 * N * RLD;
            float* Hi1 = Hr1 + N * RLD;
            float* Zr1 = Zpre + s * 2 * K * RLD;
            float* Zi1 = Zr1 + K * RLD;
            const float2* tb = (FUSE) ? (Tblk_sh + s * NUE * D * D) : nullptr;
            if (w2 == 0 && lane < K) {
                const int k = lane;
                constexpr int GRP_B = 4;                       // (K-SR) % GRP_B == 0
                #pragma unroll
                for (int b = K - GRP_B; b >= SR; b -= GRP_B) {
                    float2 svt[GRP_B];
                    #pragma unroll
                    for (int jj = 0; jj < GRP_B; ++jj)
                    {
                        svt[jj] = z[(b + jj) * K + k];
                    }
#pragma unroll 4
                    for (int p = b + GRP_B; p < K; ++p) {
                        const float2 zp = z[p * K + k];
                        #pragma unroll
                        for (int jj = 0; jj < GRP_B; ++jj)
                        {
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[p * LD + (b + jj)], zp));
                        }
                    }
                    #pragma unroll
                    for (int m2 = GRP_B - 1; m2 >= 0; --m2) {
                        const int col = b + m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(svt[m2].x * rc, svt[m2].y * rc);
                        z[col * K + k] = yc;
                        #pragma unroll
                        for (int jj = 0; jj < m2; ++jj)
                        {
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[col * LD + (b + jj)], yc));
                        }
                    }
                }
            } else if (w2 == 1 && active) {
                for (int e = lane; e < N * K; e += 32) {
                    const float2 h = hb[e];
                    const int r = e / K, c = e % K;        // padded-row store (ldm = RLD)
                    Hr1[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.x);
                    Hi1[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.y);
                }
            }
            __syncthreads();                               // rows [SR,K) of Y + Hpre published
            if (w2 == 0 && lane < K) {
                const int k = lane;
                constexpr int GRP_B = 4;                       // SR == GRP_B: single block [0,SR)
                #pragma unroll
                for (int b = SR - GRP_B; b >= 0; b -= GRP_B) {
                    float2 svt[GRP_B];
                    #pragma unroll
                    for (int jj = 0; jj < GRP_B; ++jj)
                    {
                        svt[jj] = z[(b + jj) * K + k];
                    }
#pragma unroll 4
                    for (int p = b + GRP_B; p < K; ++p) {
                        const float2 zp = z[p * K + k];
                        #pragma unroll
                        for (int jj = 0; jj < GRP_B; ++jj)
                        {
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[p * LD + (b + jj)], zp));
                        }
                    }
                    #pragma unroll
                    for (int m2 = GRP_B - 1; m2 >= 0; --m2) {
                        const int col = b + m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(svt[m2].x * rc, svt[m2].y * rc);
                        z[col * K + k] = yc;
                        #pragma unroll
                        for (int jj = 0; jj < m2; ++jj)
                        {
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[col * LD + (b + jj)], yc));
                        }
                    }
                }
            } else if (w2 == 1) {
                for (int e = SR * K + lane; e < K * K; e += 32) {
                    const int a = e / K, kk = e % K;
                    const float2 y = z[e];
                    float2 inner = make_float2(-y.x, -y.y);
                    if constexpr (FUSE) {
                        if (a / D == kk / D) {             // on the block diagonal: += mu*T
                            const int u = a / D, ii = a % D, jj = kk % D;
                            const float2 tt = tb[u * D * D + ii * D + jj];
                            inner.x += muv * tt.x;
                            inner.y += muv * tt.y;
                        }
                    }
                    Zr1[a * RLD + kk] = nvcuda::wmma::__float_to_tf32(inner.x);
                    Zi1[a * RLD + kk] = nvcuda::wmma::__float_to_tf32(inner.y);
                }
            }
            __syncthreads();                               // rows [0,SR) of Y + Zpre[SR,K) published
            for (int e = t; e < SR * K; e += 64) {
                const int a = e / K, kk = e % K;
                const float2 y = z[e];
                float2 inner = make_float2(-y.x, -y.y);
                if constexpr (FUSE) {
                    if (a / D == kk / D) {
                        const int u = a / D, ii = a % D, jj = kk % D;
                        const float2 tt = tb[u * D * D + ii * D + jj];
                        inner.x += muv * tt.x;
                        inner.y += muv * tt.y;
                    }
                }
                Zr1[a * RLD + kk] = nvcuda::wmma::__float_to_tf32(inner.x);
                Zi1[a * RLD + kk] = nvcuda::wmma::__float_to_tf32(inner.y);
            }
            __syncthreads();                               // full Zpre + Y + Hpre visible to the recon
        } else {
            constexpr int SR = 4;                          // exposed-tail rows [0,SR); [SR,K) de-interleaved in-shadow
            float* Hr1 = Hpre + s * 2 * N * RLD;
            float* Hi1 = Hr1 + N * RLD;
            float* Zr1 = Zpre + s * 2 * K * RLD;
            float* Zi1 = Zr1 + K * RLD;
            const float2* tb = (FUSE) ? (Tblk_sh + s * NUE * D * D) : nullptr;
            if (w2 == 0 && lane < K) {
                const int k = lane;
                constexpr int GRP_B = 4;
                #pragma unroll
                for (int b = K - GRP_B; b >= SR; b -= GRP_B) {
                    float2 svt[GRP_B];
                    #pragma unroll
                    for (int jj = 0; jj < GRP_B; ++jj)
                    {
                        svt[jj] = z[(b + jj) * K + k];
                    }
#pragma unroll 4
                    for (int p = b + GRP_B; p < K; ++p) {
                        const float2 zp = z[p * K + k];
                        #pragma unroll
                        for (int jj = 0; jj < GRP_B; ++jj)
                        {
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(p, b + jj)], zp));
                        }
                    }
                    #pragma unroll
                    for (int m2 = GRP_B - 1; m2 >= 0; --m2) {
                        const int col = b + m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(svt[m2].x * rc, svt[m2].y * rc);
                        z[col * K + k] = yc;
                        #pragma unroll
                        for (int jj = 0; jj < m2; ++jj)
                        {
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, b + jj)], yc));
                        }
                    }
                }
            } else if (w2 == 1 && active) {
                for (int e = lane; e < N * K; e += 32) {
                    const float2 h = hb[e];
                    const int r = e / K, c = e % K;        // padded-row store (ldm = RLD)
                    Hr1[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.x);
                    Hi1[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.y);
                }
            }
            __syncthreads();                               // rows [SR,K) of Y + Hpre published
            if (w2 == 0 && lane < K) {
                const int k = lane;
                constexpr int GRP_B = 4;                       // SR == GRP_B: single block [0,SR)
                #pragma unroll
                for (int b = SR - GRP_B; b >= 0; b -= GRP_B) {
                    float2 svt[GRP_B];
                    #pragma unroll
                    for (int jj = 0; jj < GRP_B; ++jj)
                    {
                        svt[jj] = z[(b + jj) * K + k];
                    }
#pragma unroll 4
                    for (int p = b + GRP_B; p < K; ++p) {
                        const float2 zp = z[p * K + k];
                        #pragma unroll
                        for (int jj = 0; jj < GRP_B; ++jj)
                        {
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(p, b + jj)], zp));
                        }
                    }
                    #pragma unroll
                    for (int m2 = GRP_B - 1; m2 >= 0; --m2) {
                        const int col = b + m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(svt[m2].x * rc, svt[m2].y * rc);
                        z[col * K + k] = yc;
                        #pragma unroll
                        for (int jj = 0; jj < m2; ++jj)
                        {
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, b + jj)], yc));
                        }
                    }
                }
            } else if (w2 == 1) {
                for (int e = SR * K + lane; e < K * K; e += 32) {
                    const int a = e / K, kk = e % K;
                    const float2 y = z[e];
                    float2 inner = make_float2(-y.x, -y.y);
                    if constexpr (FUSE) {
                        if (a / D == kk / D) {             // on the block diagonal: += mu*T
                            const int u = a / D, ii = a % D, jj = kk % D;
                            const float2 tt = tb[u * D * D + ii * D + jj];
                            inner.x += muv * tt.x;
                            inner.y += muv * tt.y;
                        }
                    }
                    Zr1[a * RLD + kk] = nvcuda::wmma::__float_to_tf32(inner.x);
                    Zi1[a * RLD + kk] = nvcuda::wmma::__float_to_tf32(inner.y);
                }
            }
            __syncthreads();                               // rows [0,SR) of Y + Zpre[SR,K) published
            for (int e = t; e < SR * K; e += 64) {
                const int a = e / K, kk = e % K;
                const float2 y = z[e];
                float2 inner = make_float2(-y.x, -y.y);
                if constexpr (FUSE) {
                    if (a / D == kk / D) {
                        const int u = a / D, ii = a % D, jj = kk % D;
                        const float2 tt = tb[u * D * D + ii * D + jj];
                        inner.x += muv * tt.x;
                        inner.y += muv * tt.y;
                    }
                }
                Zr1[a * RLD + kk] = nvcuda::wmma::__float_to_tf32(inner.x);
                Zi1[a * RLD + kk] = nvcuda::wmma::__float_to_tf32(inner.y);
            }
            __syncthreads();                               // full Zpre + Y + Hpre visible to the recon
        }
    } else if constexpr (SPB == 2 && PACK) {   // K16 now PADSQ (row-major pad), K32 col-major PACK
        if constexpr (RECON_PRE) {
            // Fire tile-w2's cold channel-H load now, ahead of the serial Cholesky, so its
            // global latency overlaps the exposed factorization + forward/back-solve instead
            // of stalling the first recon MMA. Same address/values as the recon-entry load it
            // replaces (consumed via `hpre`) -> bit-identical result.
            const __half2* hb16_pre = H16 + (active ? hoff : 0);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int e = lane + 32 * i;
                hcur_pre[i] = hb16_pre[(w2 * 16 + e / K) * K + (e % K)];
            }
        }
        constexpr int GRP = 4;
        // K32 Cholesky trailing-update unroll width is residency-gated (FUSE_BS), mirroring the
        // back-solve GRP_B gate below. FUSE_BS=false (near-full co-scheduled B816) keeps the
        // measured TU=8 U-optimum that fits the 100-reg budget -- byte-identical to base. FUSE_BS=
        // true (grid-starved single-subset B408, ~0.5-0.8 residency wave) fully unrolls the
        // per-column trailing-update reduction (TU=K -> all columns j<=K-1<K fully unroll): with
        // few co-resident warps to hide the dependent shared-load latency of the older-term reads
        // q[i][p]/q[j][p], floating all of them into flight on warp-0's exposed serial Cholesky
        // chain shortens each column's critical path. Afforded by the 140-reg cap the same
        // FUSE_BS gate already raises in wood_maxnreg (base B408 kernel sits at 119/140). Pure
        // #pragma-unroll scheduling: the serial sv summation order (p ascending) is unchanged, so
        // this is bit-exact -- it only changes how many older-term loads are issued ahead.
        constexpr int TU_FACT   = (K == 16) ? (K - 1) : (FUSE_BS ? 16 : 8);
        constexpr int JB_UNROLL = K / GRP;   // K16: 16/4=4 (unchanged); K32: 32/4=8 (NEW: jb->compile-time)
        float dacc = 0.0f;                                 // running diagonal accumulator (warp-0, lane owns row lane)
        #pragma unroll (JB_UNROLL)
        for (int jb = 0; jb < K; jb += GRP) {
            if (w2 == 0) {                                 // warp-0: Cholesky columns [jb, jb+GRP)
                #pragma unroll
                for (int jj = 0; jj < GRP; ++jj) {
                    const int j = jb + jj;
                    if (j >= K)
                    {
                        break;
                    }
                    chol_col<K, PACK, PADSQ, TU_FACT>(q, id, j, lane, dacc, FULL, Cfg::kDiagEps);
                    __syncwarp();
                }
            } else if (lane < K) {                         // warp-1: forward steps [jb-GRP, jb) (prev group)
                if constexpr (!PADSQ) {
                    const int k = lane;
                    const int i0 = jb - GRP;                // first column of the previous group
                    if (i0 >= 0) {
                        float2 sv[GRP];
                        #pragma unroll
                        for (int jj = 0; jj < GRP; ++jj)
                        {
                            sv[jj] = z[(i0 + jj) * K + k];
                        }
#pragma unroll 4
                        for (int p = 0; p < i0; ++p) {
                            const float2 zp = z[p * K + k];
                            #pragma unroll
                            for (int jj = 0; jj < GRP; ++jj)
                            {
                                sv[jj] = c_sub(sv[jj], c_mul(q[qoff<K, PACK, PADSQ>(i0 + jj, p)], zp));
                            }
                        }
                        #pragma unroll
                        for (int m = 0; m < GRP; ++m) {
                            const int im = i0 + m;
                            const float rim = id[im];
                            const float2 zm = make_float2(sv[m].x * rim, sv[m].y * rim);
                            z[im * K + k] = zm;
                            #pragma unroll
                            for (int jj = m + 1; jj < GRP; ++jj)
                            {
                                sv[jj] = c_sub(sv[jj], c_mul(q[qoff<K, PACK, PADSQ>(i0 + jj, im)], zm));
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int jj = 0; jj < GRP; ++jj) {
                        const int i = jb - GRP + jj;
                        if (i < 0)
                        {
                            continue;
                        }
                        const int k = lane;
                        float2 sv = z[i * K + k];
                        for (int p = 0; p < i; ++p)
                        {
                            sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, p)], z[p * K + k]));
                        }
                        const float ri = id[i];
                        z[i * K + k] = make_float2(sv.x * ri, sv.y * ri);
                    }
                }
            }
            __syncthreads();
        }
        if constexpr (!PADSQ) {
            if (w2 == 0 && lane < K) {
                const int k = lane;
                constexpr int i0 = K - GRP;                    // first tail column (K32: 28)
                float2 svt[GRP];
                #pragma unroll
                for (int jj = 0; jj < GRP; ++jj)
                {
                    svt[jj] = z[(i0 + jj) * K + k];
                }
#pragma unroll 4
                for (int p = 0; p < i0; ++p) {
                    const float2 zp = z[p * K + k];
                    #pragma unroll
                    for (int jj = 0; jj < GRP; ++jj)
                    {
                        svt[jj] = c_sub(svt[jj], c_mul(q[qoff<K, PACK, PADSQ>(i0 + jj, p)], zp));
                    }
                }
                #pragma unroll
                for (int m = 0; m < GRP; ++m) {
                    const int im = i0 + m;
                    const float rim = id[im];
                    const float2 zm = make_float2(svt[m].x * rim, svt[m].y * rim);
                    z[im * K + k] = zm;
                    #pragma unroll
                    for (int jj = m + 1; jj < GRP; ++jj)
                    {
                        svt[jj] = c_sub(svt[jj], c_mul(q[qoff<K, PACK, PADSQ>(i0 + jj, im)], zm));
                    }
                }
                // K32 back-solve width is residency-gated (FUSE_BS, set only for the grid-starved
                // single-subset B408 where occupancy is grid-limited). FUSE_BS=false (near-full
                // co-scheduled B816) keeps the measured GRP_B=8 / 4-block ILP-saturation peak at
                // 100 regs. FUSE_BS=true takes GRP_B=16 / 2 descending blocks: half as many serial
                // block boundaries and 16-way (vs 8-way) cross-block fold ILP, at the cost of a
                // 32-reg svt block (afforded by the 140 cap gated in wood_maxnreg). The triangular
                // back-solve is unchanged; only the block grouping (and thus fp32 summation order,
                // ~1e-6 ULP) differs -- accuracy-gated by Gate-2, algebraically identical.
                constexpr int GRP_B = FUSE_BS ? 16 : 8;        // K32: descending blocks of GRP_B rows
                #pragma unroll
                for (int b = K - GRP_B; b >= 0; b -= GRP_B) {  // b compile-time (K/GRP_B blocks)
                    float2 svt[GRP_B];
                    #pragma unroll
                    for (int jj = 0; jj < GRP_B; ++jj)
                    {
                        svt[jj] = z[(b + jj) * K + k];
                    }
#pragma unroll 4
                    for (int p = b + GRP_B; p < K; ++p) {
                        const float2 zp = z[p * K + k];
                        #pragma unroll
                        for (int jj = 0; jj < GRP_B; jj += 2) {  // cols b+jj,b+jj+1 adjacent in tiled -> one float4
                            const float4 q4 = *reinterpret_cast<const float4*>(&q[qoff<K, PACK, PADSQ>(p, b + jj)]);
                            svt[jj]     = c_sub(svt[jj],     c_mul_conja(make_float2(q4.x, q4.y), zp));
                            svt[jj + 1] = c_sub(svt[jj + 1], c_mul_conja(make_float2(q4.z, q4.w), zp));
                        }
                    }
                    #pragma unroll
                    for (int m2 = GRP_B - 1; m2 >= 0; --m2) {
                        const int col = b + m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(svt[m2].x * rc, svt[m2].y * rc);
                        z[col * K + k] = yc;
                        int jj = 0;
                        #pragma unroll
                        for (; jj + 1 < m2; jj += 2) {           // cols b+jj,b+jj+1 adjacent -> one float4
                            const float4 q4 = *reinterpret_cast<const float4*>(&q[qoff<K, PACK, PADSQ>(col, b + jj)]);
                            svt[jj]     = c_sub(svt[jj],     c_mul_conja(make_float2(q4.x, q4.y), yc));
                            svt[jj + 1] = c_sub(svt[jj + 1], c_mul_conja(make_float2(q4.z, q4.w), yc));
                        }
                        if (jj < m2) // odd-count leftover (single column)
                        {
                            svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, b + jj)], yc));
                        }
                    }
                }
            }
        } else {
            if (w2 == 1 && lane < K) {                          // forward tail [K-GRP, K) on warp-1
                const int k = lane;
                if constexpr (FUSE_BS) {
                    // Grid-starved fused subset only: serve the most-recent term (p=i-1) from
                    // the register `prev` instead of a shared store->load RAW bubble. The
                    // summation order is unchanged (p=i-1 stays the last term) -> bit-exact.
                    // Gated to FUSE_BS via `if constexpr` (untaken branch is not compiled, so
                    // no register union): the occ-saturated unfused L16/B816 instantiation keeps
                    // the base non-prev form below, byte-identical to the champion, because the
                    // extra live `prev` there bumps registers and regressed those points.
                    float2 prev = make_float2(0.0f, 0.0f);
                    #pragma unroll
                    for (int jj = 0; jj < GRP; ++jj) {
                        const int i = K - GRP + jj;
                        if (i < 0)
                        {
                            continue;
                        }
                        float2 sv = z[i * K + k];
                        const int plim = (jj == 0) ? i : (i - 1);
                        #pragma unroll
                        for (int p = 0; p < plim; ++p)
                        {
                            sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, p)], z[p * K + k]));
                        }
                        if (jj > 0)
                        {
                            sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, i - 1)], prev));
                        }
                        const float ri = id[i];
                        prev = make_float2(sv.x * ri, sv.y * ri);
                        z[i * K + k] = prev;
                    }
                } else {
                    #pragma unroll
                    for (int jj = 0; jj < GRP; ++jj) {
                        const int i = K - GRP + jj;
                        if (i < 0)
                        {
                            continue;
                        }
                        float2 sv = z[i * K + k];
                        #pragma unroll
                        for (int p = 0; p < i; ++p)
                        {
                            sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, p)], z[p * K + k]));
                        }
                        const float ri = id[i];
                        z[i * K + k] = make_float2(sv.x * ri, sv.y * ri);
                    }
                }
            }
            __syncthreads();                                   // full forward z published before back-solve
            if (w2 == 0 && lane < K) {
                const int k = lane;
                if constexpr (K == 16 && FUSE_BS) {
                    // Fused two-block back-substitution (K16 = exactly two 8-row blocks).
                    // FUSE_BS gate: enabled only for grid-starved split subsets (small cnt);
                    // large subsets fall to the register-cheaper GRP_B=8 base below, whose
                    // recon-prefetch cold-load latency is already hidden by co-resident CTAs.
                    // The champion GRP_B=8 form ran block-hi [8,16), *stored* y[8..15] to
                    // shared z, then block-lo [0,8) re-read them as its p-loop operands --
                    // a store->load RAW bubble plus 8 dependent shared loads on the exposed
                    // (warp-1 idle) back-solve critical path. Here block-hi's y[col] is
                    // folded into block-lo's accumulators (slo) directly from the register
                    // yc as it is produced, so block-lo's cross-block reduction overlaps the
                    // block-hi m2 recurrence and needs no shared round-trip. The slo p-fold
                    // now runs in descending col order (15..8) instead of the prior 8..15:
                    // a fp32 FMA-order reassociation (~1e-6 ULP), accuracy-gated by Gate-2.
                    constexpr int HB = 8;                          // block half-width (K/2)
                    float2 shi[HB], slo[HB];
                    #pragma unroll
                    for (int jj = 0; jj < HB; ++jj)
                    {
                        shi[jj] = z[(HB + jj) * K + k];
                    }
#pragma unroll
                    for (int jj = 0; jj < HB; ++jj)
                    {
                        slo[jj] = z[jj * K + k];
                    }
#pragma unroll
                    for (int m2 = HB - 1; m2 >= 0; --m2) {         // block-hi rows 15..8
                        const int col = HB + m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(shi[m2].x * rc, shi[m2].y * rc);
                        z[col * K + k] = yc;
                        #pragma unroll
                        for (int jj = 0; jj < m2; ++jj) // block-hi within-block fan-out
                        {
                            shi[jj] = c_sub(shi[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, HB + jj)], yc));
                        }
#pragma unroll
                        for (int jj = 0; jj < HB; ++jj) // cross-block fold into block-lo (register-served)
                        {
                            slo[jj] = c_sub(slo[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, jj)], yc));
                        }
                    }
                    #pragma unroll
                    for (int m2 = HB - 1; m2 >= 0; --m2) {         // block-lo rows 7..0 (p-fold already applied)
                        const int col = m2;
                        const float rc = id[col];
                        const float2 yc = make_float2(slo[m2].x * rc, slo[m2].y * rc);
                        z[col * K + k] = yc;
                        #pragma unroll
                        for (int jj = 0; jj < m2; ++jj)
                        {
                            slo[jj] = c_sub(slo[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, jj)], yc));
                        }
                    }
                } else {
                    constexpr int GRP_B = 8;                       // K16: 2 descending blocks of 8 rows (ILP-saturation peak)
                    #pragma unroll
                    for (int b = K - GRP_B; b >= 0; b -= GRP_B) {  // b compile-time
                        float2 svt[GRP_B];
                        #pragma unroll
                        for (int jj = 0; jj < GRP_B; ++jj)
                        {
                            svt[jj] = z[(b + jj) * K + k];
                        }
#pragma unroll 4
                        for (int p = b + GRP_B; p < K; ++p) {
                            const float2 zp = z[p * K + k];
                            #pragma unroll
                            for (int jj = 0; jj < GRP_B; ++jj)
                            {
                                svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(p, b + jj)], zp));
                            }
                        }
                        #pragma unroll
                        for (int m2 = GRP_B - 1; m2 >= 0; --m2) {
                            const int col = b + m2;
                            const float rc = id[col];
                            const float2 yc = make_float2(svt[m2].x * rc, svt[m2].y * rc);
                            z[col * K + k] = yc;
                            #pragma unroll
                            for (int jj = 0; jj < m2; ++jj)
                            {
                                svt[jj] = c_sub(svt[jj], c_mul_conja(q[qoff<K, PACK, PADSQ>(col, b + jj)], yc));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    } else {
    if constexpr (HPRESTAGE) {
        if (w2 == 1 && active) {
            float* Hr = Hpre + s * 2 * N * RLD;
            float* Hi = Hr + N * RLD;
            for (int e = lane; e < (N / 2) * K; e += 32) {
                const float2 h = hb[e];
                const int r = e / K, c = e % K;              // padded-row store (ldm = RLD)
                Hr[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.x);
                Hi[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.y);
            }
        }
    }

    if (w2 == 0) {
        float dacc = 0.0f;                                   // running diagonal accumulator (lane owns row lane)
        for (int j = 0; j < K; ++j) {
            chol_col<K, PACK, PADSQ, 8>(q, id, j, lane, dacc, FULL, Cfg::kDiagEps);
            __syncwarp();
        }
    }
    __syncthreads();

    if constexpr (HPRESTAGE) {
        if (w2 == 1 && active) {
            float* Hr = Hpre + s * 2 * N * RLD;
            float* Hi = Hr + N * RLD;
            for (int e = (N / 2) * K + lane; e < N * K; e += 32) {
                const float2 h = hb[e];
                const int r = e / K, c = e % K;              // padded-row store (ldm = RLD)
                Hr[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.x);
                Hi[r * RLD + c] = nvcuda::wmma::__float_to_tf32(h.y);
            }
        }
    }

    // solve M Y = G on warp 0 (lane k owns column k). A both-warps column split was
    // measured (+~1.2% standalone K32) but REGRESSED the scored pipeline, so reverted.
    if (w2 == 0 && lane < K) {
        const int k = lane;
        if constexpr (K == 16) {
            float2 prev = make_float2(0.0f, 0.0f);
            for (int i = 0; i < K; ++i) {              // forward: L z = g
                float2 sv = z[i * K + k];
                for (int p = 0; p < i - 1; ++p) // older terms from shared (committed, MLP)
                {
                    sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, p)], z[p * K + k]));
                }
                if (i > 0) // most-recent term from register (breaks RAW)
                {
                    sv = c_sub(sv, c_mul(q[qoff<K, PACK, PADSQ>(i, i - 1)], prev));
                }
                const float ri = id[i];
                prev = make_float2(sv.x * ri, sv.y * ri);
                z[i * K + k] = prev;
            }
            prev = make_float2(0.0f, 0.0f);
            for (int i = K - 1; i >= 0; --i) {         // back: L^H y = z (reads rows p>i)
                float2 sv = z[i * K + k];
                if (i + 1 < K) // most-recent term (p=i+1, FIRST in order) from register
                {
                    sv = c_sub(sv, c_mul_conja(q[qoff<K, PACK, PADSQ>(i + 1, i)], prev));
                }
                for (int p = i + 2; p < K; ++p) // older terms from shared, in original order
                {
                    sv = c_sub(sv, c_mul_conja(q[qoff<K, PACK, PADSQ>(p, i)], z[p * K + k]));
                }
                const float ri = id[i];
                prev = make_float2(sv.x * ri, sv.y * ri);
                z[i * K + k] = prev;
            }
        } else {
            for (int i = 0; i < K; ++i) {                  // forward: L z = g
                float2 sv = z[i * K + k];
                if constexpr (PACK && !PADSQ) {            // col-major: q[(row i,col p)] walk
                    int oip = i;                            // qoff(i,0)=i
                    for (int p = 0; p < i; ++p) {
                        sv = c_sub(sv, c_mul(q[oip], z[p * K + k]));
                        oip += K - 1 - p;                   // qoff(i,p)->qoff(i,p+1)
                    }
                } else {                                    // row-major square (LD=K) or PADSQ (LD=K+1)
                    constexpr int LD = PADSQ ? (K + 1) : K;
                    const int ti = i * LD;
                    for (int p = 0; p < i; ++p)
                    {
                        sv = c_sub(sv, c_mul(q[ti + p], z[p * K + k]));
                    }
                }
                const float ri = id[i];
                z[i * K + k] = make_float2(sv.x * ri, sv.y * ri);
            }
            for (int i = K - 1; i >= 0; --i) {             // back: L^H y = z (reads column i = rows p>i)
                float2 sv = z[i * K + k];
                if constexpr (PACK && !PADSQ) {            // col-major: L[p][i] for p>i is CONTIGUOUS
                    int tp = cm_colbase<K>(i) + 1;          // qoff(i+1,i) = colbase(i)+1
                    for (int p = i + 1; p < K; ++p) {
                        sv = c_sub(sv, c_mul_conja(q[tp], z[p * K + k]));
                        ++tp;                               // qoff(p,i) -> qoff(p+1,i), stride 1
                    }
                } else {                                    // row-major square (LD=K) or PADSQ (LD=K+1)
                    constexpr int LD = PADSQ ? (K + 1) : K;
                    for (int p = i + 1; p < K; ++p)
                    {
                        sv = c_sub(sv, c_mul_conja(q[p * LD + i], z[p * K + k]));
                    }
                }
                const float ri = id[i];
                z[i * K + k] = make_float2(sv.x * ri, sv.y * ri);
            }
        }
    }
    __syncthreads();
    }  // end if constexpr (TEMPORAL_OVL) { overlap } else { champion two-phase }

    bool fuse_step6_into_recon = false;
    if constexpr (TF32 && FUSE)
    {
        fuse_step6_into_recon = (Vre != nullptr);
    }
    if (!fuse_step6_into_recon) {
        if constexpr (FUSE) {
            for (int e = t; e < K * K; e += 64) {
                float2 y = z[e];
                z[e] = make_float2(-y.x, -y.y);
            }
            __syncthreads();
            float2* tblk_s = Tblk_sh + s * NUE * D * D;
            for (int c = t; c < NUE * D * D; c += 64) {
                const int u = c / (D * D), cc = c % (D * D), i = cc / D, j = cc % D;
                int a, kk;
                if constexpr (MIXED) {
                    const int rank = offS[u + 1] - offS[u];
                    if (i >= rank || j >= rank)
                    {
                        continue;
                    }
                    a = offS[u] + i;
                    kk = offS[u] + j;
                } else {
                    a = u * D + i;
                    kk = u * D + j;
                }
                const int idx = a * K + kk;
                const float2 tt = tblk_s[c];
                float2 zz = z[idx];
                zz.x += muv * tt.x;
                zz.y += muv * tt.y;
                z[idx] = zz;
            }
        } else {
            for (int e = t; e < K * K; e += 64) {
                const int a = e / K, k = e % K;
                float2 tt = T[koff + a * K + k], y = z[e];
                z[e] = make_float2(muv * tt.x - y.x, muv * tt.y - y.y);
            }
        }
        __syncthreads();
    }

    // V_un reconstruction: V[n][k] = sum_a conj(H[n,a]) z[a,k], power-normalised. At
    // K16/K32 !STAGE with global scratch supplied, the K-deep serial scalar-complex FMA
    // chain is retired onto the tensor cores (wood_recon_wmma); each sample's 2 warps
    // cooperate. Otherwise the original scalar chain runs, bit-for-bit. K16 (N=64 > 2K)
    // needs a dedicated bf16 Hr/Hi buffer; K32 reuses z in place (Hsc unused, nullptr).
    bool wmma_done = false;
    if constexpr ((K == 16 || K == 32) && !STAGE) {
        if (Vre != nullptr) {
            if constexpr (TF32) {
                float* hcc_s = nullptr;
                if constexpr (K == 16 && !HPRESTAGE)
                {
                    hcc_s = Hcc + s * 4 * 16 * K;
                }
                const float* hpre_s = nullptr;
                if constexpr (HPRESTAGE)
                {
                    hpre_s = Hpre + s * 2 * N * RLD; // padded ldm = RLD
                }
                float* zpre_s = nullptr;
                if constexpr (HPRESTAGE)
                {
                    zpre_s = Zpre + s * 2 * K * RLD;
                }
                const float2* tblk_r = nullptr;
                if constexpr (FUSE)
                {
                    tblk_r = Tblk_sh + s * NUE * D * D;
                }
                if constexpr ((K == 32 && !HPRESTAGE) || (K == 16 && SPB == 2)) {
                    (void)hcc_s; (void)hpre_s; (void)zpre_s;
                    if constexpr (H16RECON) {
                        const __half2* hb16 = H16 + (active ? hoff : 0);
                        wood_recon_wmma_fp16<Cfg, FUSE, __half2, FUSE_BS>(hb16, z, q, Vre + hoff, Vim + hoff,
                                                  V + hoff, Vh ? Vh + hoff : nullptr, pw + s * 2, t,
                                                  w2, lane, active, muv, tblk_r,
                                                  RECON_PRE ? hcur_pre : nullptr);
                    } else {
                        wood_recon_wmma_fp16<Cfg, FUSE, float2, FUSE_BS>(hb, z, q, Vre + hoff, Vim + hoff,
                                                  V + hoff, Vh ? Vh + hoff : nullptr, pw + s * 2, t,
                                                  w2, lane, active, muv, tblk_r);
                    }
                } else {
                    wood_recon_wmma_tf32<Cfg, FUSE, HPRESTAGE, RECONPAD, HPRESTAGE>(hb, z, q, hcc_s, hpre_s, zpre_s, Vre + hoff, Vim + hoff, V + hoff,
                                              Vh ? Vh + hoff : nullptr, pw + s * 2, t,
                                              w2, lane, active, muv, tblk_r);
                }
            } else {
                __nv_bfloat16* Hsc = nullptr;
                if constexpr (K == 16)
                {
                    Hsc = Hbf + s * 2 * N * K;
                }
                wood_recon_wmma<Cfg>(hb, z, q, Vre + hoff, Vim + hoff, V + hoff,
                                     Vh ? Vh + hoff : nullptr, pw + s * 2, t,
                                     w2, lane, active, Hsc);
            }
            wmma_done = true;
        }
    }
    if (!wmma_done) {
        float ploc = 0.0f;
        if (active)
        {
            for (int e = t; e < N * K; e += 64) {
                const int n = e / K, k = e % K;
                float2 acc = make_float2(0.0f, 0.0f);
                for (int a = 0; a < K; ++a)
                {
                    acc = c_add(acc, c_mul_conja(hb[n * K + a], z[a * K + k]));
                }
                V[hoff + e] = acc;
                ploc += acc.x * acc.x + acc.y * acc.y;
            }
        }
        for (int o = 16; o > 0; o >>= 1)
        {
            ploc += __shfl_down_sync(FULL, ploc, o);
        }
        if (lane == 0)
        {
            pw[s * 2 + w2] = ploc;
        }
        __syncthreads();
        const float sf = 1.0f / sqrtf(pw[s * 2 + 0] + pw[s * 2 + 1] + Cfg::kNormEps);
        // Unnormalized acc above stays fp32 in V (read back here); only the FINAL
        // normalized store's destination differs. Vh != nullptr (intermediate stage)
        // writes V_1 as __half2 for the next WMMSE-aux call (bit-identical to the
        // fp32->aux-round path, half the V DRAM bytes; its fp32 write is dropped);
        // Vh == nullptr (final stage) writes fp32 V for the host / KPI read. Branch
        // hoisted out of the loop (loop-invariant) to preserve auto-unroll / ILP.
        if (active) {
            if (Vh) {
                for (int e = t; e < N * K; e += 64) {
                    const float2 v = V[hoff + e];
                    Vh[hoff + e] = __float22half2_rn(make_float2(v.x * sf, v.y * sf));
                }
            } else {
                for (int e = t; e < N * K; e += 64) {
                    const float2 v = V[hoff + e];
                    V[hoff + e] = make_float2(v.x * sf, v.y * sf);
                }
            }
        }
    }

    // Both Physics groups publish their final FP32 V before scratch is reused.
    // Each guard and compressor call is uniform across all SPB*64 threads,
    // including odd subset tails and inactive descriptors.
    __syncthreads();
    for(int packSample = 0; packSample < SPB; ++packSample)
    {
        const int packBatch = blockIdx.x * SPB + packSample;
        if (packBatch < nbatch)
        {
            ml_bfw::finishWeightsAndPack<K, SPB * 64>(
                entries, V, packBatch, shared.pack, threadIdx.x);
        }
        __syncthreads();
    }
}
#endif // CUPHY_ML_BFW_PG_PHYS_PACK_IMPL_CUH_INCLUDED_
