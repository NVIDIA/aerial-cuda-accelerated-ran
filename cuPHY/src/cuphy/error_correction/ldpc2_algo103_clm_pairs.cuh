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


#if !defined(LDPC2_ALGO103_CLM_PAIRS_CUH_INCLUDED_)
#define LDPC2_ALGO103_CLM_PAIRS_CUH_INCLUDED_

// Device code of the column-pair algo103 decoder (BG1, Z = 384, 4 parity
// rows, fp16x2, 2 codewords per CTA).  ldpc2_algo103_clm_pairs.cu launches it
// on compute capability 12.x.
//
// This header holds only the code whose APP addresses differ from
// ldpc2_algo103.cuh:
//  - the column-pair layout and its address helpers;
//  - inlane_post_p4_t and load_inlane_post_p4 (see the note at the struct);
//  - the edge passes, prefetch loads, row updates and iteration drivers.
//    Each keeps the name of its flat-layout counterpart in ldpc2_algo103.cuh,
//    visits the same edges in the same order, and leaves the design notes to
//    that counterpart.
// In the nested namespace algo103_clm_pairs, these names hide the flat
// versions from unqualified calls.  An unqualified call to a name that this
// header does not define binds to ldpc2_algo103.cuh.  The column-pair code
// calls only these ldpc2_algo103.cuh functions, none of which reads or writes
// an APP word:
//  - box_plus_identity, box_pair, h2_add, h2_sub, h2_mul_norm,
//    half2_from_raw and iter0_box_acc_pf, on register operands;
//  - wrap_z_shift, on entry indices;
//  - init_c2v_zero_reg_p4, norm_from_config, app_smem and
//    get_shmem_launch_required;
//  - find_block_tb_token_allwarp, in the loader.
// Before calling any other ldpc2_algo103.cuh function from the column-pair
// code, add its column-pair version here.

#include "ldpc2_algo103.cuh"

namespace
{
namespace algo103_clm_pairs
{

    //------------------------------------------------------------------
    // Column-pair APP layout
    //
    // The 22 systematic columns are stored as 11 word-interleaved pairs.
    // Pair k occupies APP words [2*Z*k, 2*Z*(k+1)); its first member A uses the
    // even words and its second member B the odd words:
    //
    //   APP word  2Zk   2Zk+1  2Zk+2  2Zk+3  ...  2Zk+2u  2Zk+2u+1
    //   holds     A[0]  B[0]   A[1]   B[1]   ...  A[u]    B[u]
    //
    // where A[u] is physical entry u of column A.  Column V's logical entry u
    // lives at physical entry (u - RHO[V]) mod Z, so an edge of shift SHIFT on
    // column V reads physical entry (z + SHIFT - RHO[V]) mod Z.
    //
    // RHO is chosen so that both members of a pair share one physical shift in
    // one row of the 4-row core (the pair's "aligned row"); there a single
    // LDS.64 / STS.64 serves both edges.  In the other rows each member takes
    // its own LDS.32 / STS.32, whose 32 lanes hit only the 16 banks of one
    // word parity, i.e., a 2-way bank conflict.  The pairs' combined footprint
    // is exactly 22*Z words, so parity columns 22..25 keep the flat V*Z layout.
    //
    //   pair   cols     aligned row   physical shift   RHO(first)
    //    0    ( 3,16)       0              106           263
    //    1    ( 6,11)       0              109           107
    //    2    (10,13)       0              357           315
    //    3    ( 2,12)       1              342           118
    //    4    ( 5,21)       1              112            32
    //    5    ( 7, 8)       1              331             0
    //    6    ( 0,19)       2              205             0
    //    7    ( 4, 9)       2               63           269
    //    8    (15,17)       2              131           306
    //    9    ( 1,20)       3               39            48
    //   10    (14,18)       3              271           325
    //

    // Word index of physical entry u of a paired column whose entry 0 is at
    // APP word base_word.
    __device__ __forceinline__ int pair_word(int base_word, int u)
    {
        return base_word + (2 * u);
    }

    // APP word index of column V's physical entry 0, and the column's rotation
    // RHO[V] (V < 22).
    __host__ __device__ constexpr int pair_base_word(int v)
    {
        constexpr int BASE_WORDS[ALGO103_INFO_NODES] = {
            4608, 6912, 2304,    0, 5376, 3072,  768, 3840, 3841, 5377, 1536,
             769, 2305, 1537, 7680, 6144,    1, 6145, 7681, 4609, 6913, 3073};
        return BASE_WORDS[v];
    }
    __host__ __device__ constexpr int pair_rho(int v)
    {
        constexpr int RHOS[ALGO103_INFO_NODES] = {
               0,   48,  118,  263,  269,   32,  107,    0,    0,    0,  315,
               0,    0,    0,  325,  306,    0,    0,    0,    0,    0,    0};
        return RHOS[v];
    }
    // True when the base words are 2Z*k and 2Z*k + 1 for each pair k < 11,
    // each used by exactly one column, and every RHO is in [0, Z).  A column
    // then fills every other word of its pair's 2Z words, so the 22 columns
    // fill APP words [0, 22*Z) without overlap.
    __host__ __device__ constexpr bool pair_layout_is_bijective()
    {
        bool used[ALGO103_INFO_NODES] = {};
        for(int v = 0; v < ALGO103_INFO_NODES; ++v)
        {
            const int pair   = pair_base_word(v) / (2 * ALGO103_Z);
            const int member = pair_base_word(v) % (2 * ALGO103_Z);
            if((member > 1) || (pair >= (ALGO103_INFO_NODES / 2)) || used[(2 * pair) + member] ||
               (pair_rho(v) < 0) || (pair_rho(v) >= ALGO103_Z))
            {
                return false;
            }
            used[(2 * pair) + member] = true;
        }
        return true;
    }
    static_assert(pair_layout_is_bijective(), "the 22 columns must fill the 11 column pairs");
    // {pair_base_word(V), pair_rho(V)} for the code that indexes V at run time:
    // the loader (V is warp-uniform there) and the APP dump.
#define ALGO103_PAIR_MAP_INIT(v) {pair_base_word(v), pair_rho(v)}
    __constant__ int2 c_pair_map[ALGO103_INFO_NODES] = {
        ALGO103_PAIR_MAP_INIT( 0), ALGO103_PAIR_MAP_INIT( 1), ALGO103_PAIR_MAP_INIT( 2),
        ALGO103_PAIR_MAP_INIT( 3), ALGO103_PAIR_MAP_INIT( 4), ALGO103_PAIR_MAP_INIT( 5),
        ALGO103_PAIR_MAP_INIT( 6), ALGO103_PAIR_MAP_INIT( 7), ALGO103_PAIR_MAP_INIT( 8),
        ALGO103_PAIR_MAP_INIT( 9), ALGO103_PAIR_MAP_INIT(10), ALGO103_PAIR_MAP_INIT(11),
        ALGO103_PAIR_MAP_INIT(12), ALGO103_PAIR_MAP_INIT(13), ALGO103_PAIR_MAP_INIT(14),
        ALGO103_PAIR_MAP_INIT(15), ALGO103_PAIR_MAP_INIT(16), ALGO103_PAIR_MAP_INIT(17),
        ALGO103_PAIR_MAP_INIT(18), ALGO103_PAIR_MAP_INIT(19), ALGO103_PAIR_MAP_INIT(20),
        ALGO103_PAIR_MAP_INIT(21)};
#undef ALGO103_PAIR_MAP_INIT

    // Physical shift of the edge (column V, shift SHIFT): (SHIFT - RHO[V]) mod Z
    // for a paired column, SHIFT for a parity column.
    template <int V, int SHIFT>
    __host__ __device__ constexpr int pair_phys_shift()
    {
        if constexpr (V < ALGO103_INFO_NODES)
        {
            return (SHIFT - pair_rho(V) + ALGO103_Z) % ALGO103_Z;
        }
        else
        {
            return SHIFT;
        }
    }

    // Address of the 2-word block that holds lane z's entry of the edge (column
    // V, shift SHIFT), V < 22.  The block holds that entry of both pair members.
    template <int V, int SHIFT, class T>
    __device__ __forceinline__
    T* pair_block_ptr(T* app, int z)
    {
        constexpr int S    = pair_phys_shift<V, SHIFT>();
        constexpr int BASE_WORD = pair_base_word(V);
        T* base = ((S != 0) && (z >= (ALGO103_Z - S)))
                      ? (app + 2 * z - 2 * ALGO103_Z)
                      : (app + 2 * z);
        return base + (BASE_WORD & ~1) + 2 * S;
    }

    // Address of the APP word an edge (column V, shift SHIFT) touches in lane z.
    template <int V, int SHIFT, class T>
    __device__ __forceinline__
    T* app_edge_ptr(T* app, int z)
    {
        constexpr int S = pair_phys_shift<V, SHIFT>();
        if constexpr (V < ALGO103_INFO_NODES)
        {
            return pair_block_ptr<V, SHIFT>(app, z) + (pair_base_word(V) & 1);
        }
        else
        {
            T* base = ((S != 0) && (z >= (ALGO103_Z - S)))
                          ? (app + z - ALGO103_Z)
                          : (app + z);
            return base + (V * ALGO103_Z) + S;
        }
    }

    // True when the edges (A, SA) and (B, SB) are the first and second members of
    // one pair at the same physical shift, i.e., one 2-word block serves both.
    template <int A, int SA, int B, int SB>
    __host__ __device__ constexpr bool is_aligned_pair()
    {
        if constexpr ((A < ALGO103_INFO_NODES) && (B < ALGO103_INFO_NODES))
        {
            return ((pair_base_word(A) % 2) == 0) &&
                   (pair_base_word(B) == pair_base_word(A) + 1) &&
                   (pair_phys_shift<A, SA>() == pair_phys_shift<B, SB>());
        }
        else
        {
            return false;
        }
    }

    // One LDS.64 for the edges (A, SA) and (B, SB) of an aligned pair.
    template <int A, int SA, int B, int SB>
    __device__ __forceinline__
    void pair_load(const word_t* app, int z, word_t& a, word_t& b)
    {
        static_assert(is_aligned_pair<A, SA, B, SB>(), "edges are not an aligned column pair");
        const uint2 w = *reinterpret_cast<const uint2*>(pair_block_ptr<A, SA>(app, z));
        a.u32         = w.x;
        b.u32         = w.y;
    }

    // One STS.64 of the posteriors of an aligned pair, which pipe_bwd_edge
    // returned with DEFER = true.
    template <int A, int SA, int B, int SB>
    __device__ __forceinline__
    void pair_store(word_t* app, int z, word_t a, word_t b)
    {
        static_assert(is_aligned_pair<A, SA, B, SB>(), "edges are not an aligned column pair");
        *reinterpret_cast<uint2*>(pair_block_ptr<A, SA>(app, z)) = make_uint2(a.u32, b.u32);
    }

    //------------------------------------------------------------------
    // Stores the flat APP words [word_idx, word_idx + 4) of one column, i.e., a
    // 16-byte chunk of the loader:
    //  - systematic column: 4 STS.32 into the column-pair layout;
    //  - parity column: 1 STS.128 at the flat address.
    // The 32 lanes of a warp store chunks of one column: lane l writes entries
    // [4l, 4l + 4) of the warp's 128 entries.  A paired column's consecutive
    // entries are 2 words apart, so if each lane stored its chunk in entry order,
    // the k-th STS.32 of lane l would land at bank (8l + 2k + c) mod 32, where
    // c is the same for the whole warp (a wrap at Z moves a word by 2Z, a
    // multiple of 32).  Lane l therefore starts at chunk word
    // first_word_idx = (l / 4) mod 4, which spreads each STS.32 from
    // 4 banks (8-way conflict) to 16 banks (2-way, the least for 32 lanes on
    // one word parity).  Banks at k = 0, c = 0:
    //
    //   lane l             0   1   2   3    4   5   6   7    8   9  10  11   12  13  14  15
    //   first_word_idx     0   0   0   0    1   1   1   1    2   2   2   2    3   3   3   3
    //   bank, entry order  0   8  16  24    0   8  16  24    0   8  16  24    0   8  16  24
    //   bank, rotated      0   8  16  24    2  10  18  26    4  12  20  28    6  14  22  30
    //
    // Lanes 16..31 repeat lanes 0..15.
    __device__ __forceinline__
    void store_app_chunk(char* smem, int word_idx, const uint4& store)
    {
        const int v = word_idx / ALGO103_Z;
        if(v < ALGO103_INFO_NODES)
        {
            uint32_t*  app            = reinterpret_cast<uint32_t*>(smem);
            const int2 map            = c_pair_map[v];
            const int  base_word      = map.x;
            const int  rho            = map.y;
            const int  first_word_idx = (static_cast<int>(threadIdx.x) >> 2) & 3;
            // Physical entry of chunk word 0: (logical entry - RHO) mod Z.
            int start_entry_of_chunk = (word_idx - (v * ALGO103_Z)) - rho;
            start_entry_of_chunk     = (start_entry_of_chunk < 0) ? (start_entry_of_chunk + ALGO103_Z) : start_entry_of_chunk;
            // Rotate the chunk so that words[k] is chunk word (k + first_word_idx) mod 4.
            uint4 rotated = store;
            if(0 != (first_word_idx & 1)) { rotated = make_uint4(rotated.y, rotated.z, rotated.w, rotated.x); }
            if(0 != (first_word_idx & 2)) { rotated = make_uint4(rotated.z, rotated.w, rotated.x, rotated.y); }
            const uint32_t words[4] = {rotated.x, rotated.y, rotated.z, rotated.w};
            #pragma unroll
            for(int k = 0; k < 4; ++k)
            {
                const int u = wrap_z_shift(start_entry_of_chunk, (k + first_word_idx) & 3);
                app[pair_word(base_word, u)] = words[k];
            }
        }
        else
        {
            *reinterpret_cast<uint4*>(smem + (word_idx * static_cast<int>(sizeof(word_t)))) = store;
        }
    }

    //------------------------------------------------------------------
    // inlane_post_p4_t and load_inlane_post_p4, the same as in
    // ldpc2_algo103.cuh: the posteriors of V22..V25 held in registers.  Every
    // column-pair edge pass and row update takes post.  If post had the flat
    // struct type, argument-dependent lookup would also find the flat function
    // of the same name and signature, and each call would be ambiguous.  A
    // struct type of this namespace keeps the calls unambiguous.
    struct inlane_post_p4_t
    {
        word_t p23;
        word_t p24;
        word_t p25;
        word_t p22; // V22 posterior at entry (z+1)%Z, carried row3 -> next row0
    };

    __device__ __forceinline__
    void load_inlane_post_p4(const word_t* app, int z, inlane_post_p4_t& post)
    {
        // Parity columns keep the flat layout.  p22 is defined by row 3 of
        // iteration 0 before its first read.
        post.p23 = app[(23 * ALGO103_Z) + z];
        post.p24 = app[(24 * ALGO103_Z) + z];
        post.p25 = app[(25 * ALGO103_Z) + z];
    }

    //------------------------------------------------------------------
    // Edge passes: pipe_fwd_edge and pipe_bwd_edge of ldpc2_algo103.cuh, with
    // every shared-memory posterior read or written at app_edge_ptr.
    //  - pipe_fwd_edge: v2c = posterior - c2v[R][POS], then the prefix box-plus.
    //  - pipe_bwd_edge: leave-one-out C2V, scale, posterior refresh, store.
    //    With DEFER = true it returns the refreshed posterior in *deferred
    //    instead of storing it, so pair_store can write it with its column-pair
    //    partner.
    template <int R, int POS, int V, int SHIFT, bool FIRST = false, bool PREFETCHED = false>
    __device__ __forceinline__
    void pipe_fwd_edge(const word_t*           app,
                       int                     z,
                       const inlane_post_p4_t& post,
                       c2v_store_t&            c2v,
                       word_t (&m)  [ALGO103_MAX_ROW_DEGREE],
                       word_t (&pre)[ALGO103_MAX_ROW_DEGREE],
                       word_t&                 accP,
                       word_t                  pf = word_t{})
    {
        word_t p;
        if constexpr      (PREFETCHED) { p = pf; }
        else if constexpr (V == 23) { p = post.p23; }
        else if constexpr (V == 24) { p = post.p24; }
        else if constexpr (V == 25) { p = post.p25; }
        // V22 (shift 1) at the FIRST row of an iteration is the in-lane hand-off
        // from the previous iteration's row3: read it from the carry register
        // instead of re-loading the entry the same lane just wrote.
        else if constexpr (R == 0 && V == 22) { p = post.p22; }
        else
        {
            p = *app_edge_ptr<V, SHIFT>(app, z);
        }
        const word_t mm = h2_sub(p, c2v[R][POS]);
        m[POS]   = mm;
        // box_plus(identity, x) == x exactly (identity = +max finite fp16), so
        // the first edge's prefix is the identity and its accumulator is m.
        // Skipping that box_pair shortens the serial chain.
        if constexpr (FIRST)
        {
            pre[POS] = box_plus_identity();
            accP     = mm;
        }
        else
        {
            pre[POS] = accP;             // prefix box-plus of positions < POS
            accP     = box_pair(accP, mm);
        }
    }

    template <int R, int POS, int V, int SHIFT, bool FIRST = false, bool LAST = false, bool DEFER = false>
    __device__ __forceinline__
    void pipe_bwd_edge(word_t*           app,
                       int               z,
                       __half2           norm,
                       inlane_post_p4_t& post,
                       c2v_store_t&      c2v,
                       const word_t (&m)  [ALGO103_MAX_ROW_DEGREE],
                       const word_t (&pre)[ALGO103_MAX_ROW_DEGREE],
                       word_t&           accS,
                       word_t*           deferred = nullptr)
    {
        const word_t mm = m[POS];
        // box_plus(identity, x) == x exactly (identity = +max finite fp16):
        //  - FIRST (highest POS): the suffix accumulator is the identity, so the
        //    leave-one-out is pre[POS] and the suffix becomes m.
        //  - LAST (POS 0): the prefix pre[0] is the identity, so the
        //    leave-one-out is accS, and accS is not updated because no later
        //    edge reads it.
        // Both skip a box_pair, which shortens the serial suffix chain.
        word_t cn;
        if constexpr (FIRST)
        {
            cn   = h2_mul_norm(pre[POS], norm);                 // leave-one-out
            accS = mm;
        }
        else if constexpr (LAST)
        {
            cn   = h2_mul_norm(accS, norm);                     // leave-one-out
        }
        else
        {
            cn   = h2_mul_norm(box_pair(pre[POS], accS), norm); // leave-one-out
            accS = box_pair(accS, mm);                          // suffix > POS
        }
        const word_t np = h2_add(mm, cn);                       // post' = v2c + c2v_new
        if constexpr      (V == 23) { post.p23 = np; }
        else if constexpr (V == 24) { post.p24 = np; }
        else if constexpr (V == 25) { post.p25 = np; }
        // V22 (shift 1) in the last row of an iteration: the posterior stays in
        // post.p22 and is not stored.  The next iteration's row 0 reads the same
        // entry in the same lane, and no row in between touches it.  After the
        // last iteration the shared V22 is stale; the hard-decision output reads
        // only V0..V21.
        else if constexpr (R == 3 && V == 22) { post.p22 = np; }
        else if constexpr (DEFER) { *deferred = np; }
        else
        {
            *app_edge_ptr<V, SHIFT>(app, z) = np;
        }
        c2v[R][POS] = cn;
    }

    //------------------------------------------------------------------
    // Row updates: process_layer_row0_p4 and process_layer_row0..3_p4_pf of
    // ldpc2_algo103.cuh.  Each visits the same edges in the same order as its
    // flat namesake.  For each column pair aligned in that row:
    //  - pair_load reads both posteriors with 1 LDS.64 before either edge, and
    //    the 2 forward edges take them as PREFETCHED;
    //  - the 2 backward edges return their posteriors with DEFER = true, and
    //    pair_store writes both with 1 STS.64 after the second of them.
    __device__
    void process_layer_row0_p4(word_t* app, int z, __half2 norm, c2v_store_t& c2v, inlane_post_p4_t& post)
    {
        word_t m[ALGO103_MAX_ROW_DEGREE];
        word_t pre[ALGO103_MAX_ROW_DEGREE];
        word_t accP = box_plus_identity();
        pipe_fwd_edge<0,  0,  0, 307, true>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0,  1,  1,  19>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0,  2, 23,   0>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0,  3, 22,   1>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0,  4, 21, 346>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0,  5, 20, 330>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0,  6, 19, 180>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0,  7, 18, 242>(app, z, post, c2v, m, pre, accP);
        word_t p3, p16;
        pair_load<3, 369, 16, 106>(app, z, p3, p16);
        word_t p6, p11;
        pair_load<6, 216, 11, 109>(app, z, p6, p11);
        word_t p10, p13;
        pair_load<10, 288, 13, 357>(app, z, p10, p13);
        pipe_fwd_edge<0,  8, 16, 106, false, true>(app, z, post, c2v, m, pre, accP, p16);
        pipe_fwd_edge<0,  9, 15, 215>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0, 10, 13, 357, false, true>(app, z, post, c2v, m, pre, accP, p13);
        pipe_fwd_edge<0, 11, 12,  17>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0, 12, 11, 109, false, true>(app, z, post, c2v, m, pre, accP, p11);
        pipe_fwd_edge<0, 13, 10, 288, false, true>(app, z, post, c2v, m, pre, accP, p10);
        pipe_fwd_edge<0, 14,  9, 317>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0, 15,  6, 216, false, true>(app, z, post, c2v, m, pre, accP, p6);
        pipe_fwd_edge<0, 16,  5, 181>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0, 17,  3, 369, false, true>(app, z, post, c2v, m, pre, accP, p3);
        pipe_fwd_edge<0, 18,  2,  50>(app, z, post, c2v, m, pre, accP);
        word_t accS = box_plus_identity();
        word_t np3{}, np16{}, np6{}, np11{}, np10{}, np13{};
        pipe_bwd_edge<0, 18,  2,  50, true>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0, 17,  3, 369, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np3);
        pipe_bwd_edge<0, 16,  5, 181>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0, 15,  6, 216, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np6);
        pipe_bwd_edge<0, 14,  9, 317>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0, 13, 10, 288, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np10);
        pipe_bwd_edge<0, 12, 11, 109, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np11);
        pair_store<6, 216, 11, 109>(app, z, np6, np11);
        pipe_bwd_edge<0, 11, 12,  17>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0, 10, 13, 357, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np13);
        pair_store<10, 288, 13, 357>(app, z, np10, np13);
        pipe_bwd_edge<0,  9, 15, 215>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  8, 16, 106, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np16);
        pair_store<3, 369, 16, 106>(app, z, np3, np16);
        pipe_bwd_edge<0,  7, 18, 242>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  6, 19, 180>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  5, 20, 330>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  4, 21, 346>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  3, 22,   1>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  2, 23,   0>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  1,  1,  19>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  0,  0, 307, false, true>(app, z, norm, post, c2v, m, pre, accS);
    }

    //------------------------------------------------------------------
    // Prefetch loads: pf_load_p4 and pf_load_row0..3 of ldpc2_algo103.cuh, the
    // same columns per row, read at app_edge_ptr.  In row 1 the aligned pair
    // (V7, V8) is read with pair_load.
    template <int V, int SHIFT>
    __device__ __forceinline__
    word_t pf_load_p4(const word_t* app, int z)
    {
        return *app_edge_ptr<V, SHIFT>(app, z);
    }

    __device__ __forceinline__
    pf_row1_t pf_load_row1(const word_t* app, int z)
    {
        pf_row1_t pf;
        pf.e6  = pf_load_p4<17, 114>(app, z);
        pf.e9  = pf_load_p4<14, 217>(app, z);
        pair_load<7, 331, 8, 331>(app, z, pf.e14, pf.e13);
        pf.e16 = pf_load_p4< 4, 288>(app, z);
        return pf;
    }

    __device__ __forceinline__
    pf_row2_t pf_load_row2(const word_t* app, int z)
    {
        pf_row2_t pf;
        pf.e1  = pf_load_p4< 1, 250>(app, z);
        pf.e4  = pf_load_p4<20,  13>(app, z);
        pf.e6  = pf_load_p4<18, 240>(app, z);
        pf.e10 = pf_load_p4<13, 200>(app, z);
        pf.e11 = pf_load_p4<10, 129>(app, z);
        pf.e15 = pf_load_p4< 6, 161>(app, z);
        return pf;
    }

    __device__ __forceinline__
    pf_row3_t pf_load_row3(const word_t* app, int z)
    {
        pf_row3_t pf;
        pf.e3  = pf_load_p4<22,   1>(app, z);
        pf.e4  = pf_load_p4<21, 357>(app, z);
        pf.e8  = pf_load_p4<16, 304>(app, z);
        pf.e11 = pf_load_p4<12, 231>(app, z);
        pf.e12 = pf_load_p4<11, 305>(app, z);
        pf.e18 = pf_load_p4< 3,   0>(app, z);
        return pf;
    }

    __device__ __forceinline__
    pf_row0_t pf_load_row0(const word_t* app, int z)
    {
        pf_row0_t pf;
        pf.e19 = pf_load_p4<19, 180>(app, z);
        pf.e15 = pf_load_p4<15, 215>(app, z);
        pf.e9  = pf_load_p4< 9, 317>(app, z);
        pf.e5  = pf_load_p4< 5, 181>(app, z);
        pf.e2  = pf_load_p4< 2,  50>(app, z);
        return pf;
    }

    //------------------------------------------------------------------
    __device__
    void process_layer_row1_p4_pf(word_t* app, int z, __half2 norm, c2v_store_t& c2v, inlane_post_p4_t& post, const pf_row1_t& pf)
    {
        word_t m[ALGO103_MAX_ROW_DEGREE];
        word_t pre[ALGO103_MAX_ROW_DEGREE];
        word_t accP = box_plus_identity();
        pipe_fwd_edge<1,  6, 17, 114, true,  true>(app, z, post, c2v, m, pre, accP, pf.e6);
        pipe_fwd_edge<1,  9, 14, 217, false, true>(app, z, post, c2v, m, pre, accP, pf.e9);
        pipe_fwd_edge<1, 13,  8, 331, false, true>(app, z, post, c2v, m, pre, accP, pf.e13);
        pipe_fwd_edge<1, 14,  7, 331, false, true>(app, z, post, c2v, m, pre, accP, pf.e14);
        pipe_fwd_edge<1, 16,  4, 288, false, true>(app, z, post, c2v, m, pre, accP, pf.e16);
        pipe_fwd_edge<1,  2, 23,   0>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<1,  1, 24,   0>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<1,  0,  0,  76>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<1,  3, 22,   0>(app, z, post, c2v, m, pre, accP);
        word_t p2, p12;
        pair_load<2, 76, 12, 342>(app, z, p2, p12);
        word_t p5, p21;
        pair_load<5, 144, 21, 112>(app, z, p5, p21);
        pipe_fwd_edge<1,  4, 21, 112, false, true>(app, z, post, c2v, m, pre, accP, p21);
        pipe_fwd_edge<1,  5, 19, 331>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<1,  7, 16, 354>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<1,  8, 15,  99>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<1, 10, 12, 342, false, true>(app, z, post, c2v, m, pre, accP, p12);
        pipe_fwd_edge<1, 11, 11, 295>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<1, 12,  9, 178>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<1, 15,  5, 144, false, true>(app, z, post, c2v, m, pre, accP, p5);
        pipe_fwd_edge<1, 17,  3,  73>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<1, 18,  2,  76, false, true>(app, z, post, c2v, m, pre, accP, p2);
        word_t accS = box_plus_identity();
        word_t np2{}, np12{}, np5{}, np21{}, np7{}, np8{};
        pipe_bwd_edge<1, 18,  2,  76, true,  false, true>(app, z, norm, post, c2v, m, pre, accS, &np2);
        pipe_bwd_edge<1, 17,  3,  73>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<1, 15,  5, 144, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np5);
        pipe_bwd_edge<1, 12,  9, 178>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<1, 11, 11, 295>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<1, 10, 12, 342, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np12);
        pair_store<2, 76, 12, 342>(app, z, np2, np12);
        pipe_bwd_edge<1,  8, 15,  99>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<1,  7, 16, 354>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<1,  5, 19, 331>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<1,  4, 21, 112, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np21);
        pair_store<5, 144, 21, 112>(app, z, np5, np21);
        pipe_bwd_edge<1,  3, 22,   0>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<1,  0,  0,  76>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<1,  1, 24,   0>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<1,  2, 23,   0>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<1, 16,  4, 288>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<1, 14,  7, 331, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np7);
        pipe_bwd_edge<1, 13,  8, 331, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np8);
        pair_store<7, 331, 8, 331>(app, z, np7, np8);
        pipe_bwd_edge<1,  9, 14, 217>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<1,  6, 17, 114, false, true>(app, z, norm, post, c2v, m, pre, accS);
    }

    __device__
    void process_layer_row2_p4_pf(word_t* app, int z, __half2 norm, c2v_store_t& c2v, inlane_post_p4_t& post, const pf_row2_t& pf)
    {
        word_t m[ALGO103_MAX_ROW_DEGREE];
        word_t pre[ALGO103_MAX_ROW_DEGREE];
        word_t accP = box_plus_identity();
        pipe_fwd_edge<2,  1,  1, 250, true,  true>(app, z, post, c2v, m, pre, accP, pf.e1);
        pipe_fwd_edge<2,  4, 20,  13, false, true>(app, z, post, c2v, m, pre, accP, pf.e4);
        pipe_fwd_edge<2,  6, 18, 240, false, true>(app, z, post, c2v, m, pre, accP, pf.e6);
        pipe_fwd_edge<2, 10, 13, 200, false, true>(app, z, post, c2v, m, pre, accP, pf.e10);
        pipe_fwd_edge<2, 11, 10, 129, false, true>(app, z, post, c2v, m, pre, accP, pf.e11);
        pipe_fwd_edge<2, 15,  6, 161, false, true>(app, z, post, c2v, m, pre, accP, pf.e15);
        pipe_fwd_edge<2,  2, 25,   0>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<2,  3, 24,   0>(app, z, post, c2v, m, pre, accP);
        word_t p0, p19;
        pair_load<0, 205, 19, 205>(app, z, p0, p19);
        word_t p4, p9;
        pair_load<4, 332, 9, 63>(app, z, p4, p9);
        word_t p15, p17;
        pair_load<15, 53, 17, 131>(app, z, p15, p17);
        pipe_fwd_edge<2,  0,  0, 205, false, true>(app, z, post, c2v, m, pre, accP, p0);
        pipe_fwd_edge<2,  5, 19, 205, false, true>(app, z, post, c2v, m, pre, accP, p19);
        pipe_fwd_edge<2,  7, 17, 131, false, true>(app, z, post, c2v, m, pre, accP, p17);
        pipe_fwd_edge<2,  8, 15,  53, false, true>(app, z, post, c2v, m, pre, accP, p15);
        pipe_fwd_edge<2,  9, 14,  88>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<2, 12,  9,  63, false, true>(app, z, post, c2v, m, pre, accP, p9);
        pipe_fwd_edge<2, 13,  8, 160>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<2, 14,  7, 267>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<2, 16,  5, 256>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<2, 17,  4, 332, false, true>(app, z, post, c2v, m, pre, accP, p4);
        pipe_fwd_edge<2, 18,  2, 328>(app, z, post, c2v, m, pre, accP);
        word_t accS = box_plus_identity();
        word_t np0{}, np19{}, np4{}, np9{}, np15{}, np17{};
        pipe_bwd_edge<2, 18,  2, 328, true>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<2, 17,  4, 332, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np4);
        pipe_bwd_edge<2, 16,  5, 256>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<2, 14,  7, 267>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<2, 13,  8, 160>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<2, 12,  9,  63, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np9);
        pair_store<4, 332, 9, 63>(app, z, np4, np9);
        pipe_bwd_edge<2,  9, 14,  88>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<2,  8, 15,  53, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np15);
        pipe_bwd_edge<2,  7, 17, 131, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np17);
        pair_store<15, 53, 17, 131>(app, z, np15, np17);
        pipe_bwd_edge<2,  5, 19, 205, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np19);
        pipe_bwd_edge<2,  0,  0, 205, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np0);
        pair_store<0, 205, 19, 205>(app, z, np0, np19);
        pipe_bwd_edge<2,  3, 24,   0>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<2,  2, 25,   0>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<2, 15,  6, 161>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<2, 11, 10, 129>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<2, 10, 13, 200>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<2,  6, 18, 240>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<2,  4, 20,  13>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<2,  1,  1, 250, false, true>(app, z, norm, post, c2v, m, pre, accS);
    }

    __device__
    void process_layer_row3_p4_pf(word_t* app, int z, __half2 norm, c2v_store_t& c2v, inlane_post_p4_t& post, const pf_row3_t& pf)
    {
        word_t m[ALGO103_MAX_ROW_DEGREE];
        word_t pre[ALGO103_MAX_ROW_DEGREE];
        word_t accP = box_plus_identity();
        pipe_fwd_edge<3,  3, 22,   1, true,  true>(app, z, post, c2v, m, pre, accP, pf.e3);
        pipe_fwd_edge<3,  4, 21, 357, false, true>(app, z, post, c2v, m, pre, accP, pf.e4);
        pipe_fwd_edge<3,  8, 16, 304, false, true>(app, z, post, c2v, m, pre, accP, pf.e8);
        pipe_fwd_edge<3, 11, 12, 231, false, true>(app, z, post, c2v, m, pre, accP, pf.e11);
        pipe_fwd_edge<3, 12, 11, 305, false, true>(app, z, post, c2v, m, pre, accP, pf.e12);
        pipe_fwd_edge<3, 18,  3,   0, false, true>(app, z, post, c2v, m, pre, accP, pf.e18);
        pipe_fwd_edge<3,  2, 25,   0>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<3,  0,  0, 276>(app, z, post, c2v, m, pre, accP);
        word_t p1, p20;
        pair_load<1, 87, 20, 39>(app, z, p1, p20);
        word_t p14, p18;
        pair_load<14, 212, 18, 271>(app, z, p14, p18);
        pipe_fwd_edge<3,  1,  1,  87, false, true>(app, z, post, c2v, m, pre, accP, p1);
        pipe_fwd_edge<3,  5, 20,  39, false, true>(app, z, post, c2v, m, pre, accP, p20);
        pipe_fwd_edge<3,  6, 18, 271, false, true>(app, z, post, c2v, m, pre, accP, p18);
        pipe_fwd_edge<3,  7, 17, 300>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<3,  9, 14, 212, false, true>(app, z, post, c2v, m, pre, accP, p14);
        pipe_fwd_edge<3, 10, 13, 341>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<3, 13, 10, 132>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<3, 14,  8,  56>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<3, 15,  7, 153>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<3, 16,  6, 199>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<3, 17,  4, 275>(app, z, post, c2v, m, pre, accP);
        word_t accS = box_plus_identity();
        word_t np1{}, np20{}, np14{}, np18{};
        pipe_bwd_edge<3, 17,  4, 275, true>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3, 16,  6, 199>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3, 15,  7, 153>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3, 14,  8,  56>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3, 13, 10, 132>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3, 10, 13, 341>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3,  9, 14, 212, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np14);
        pipe_bwd_edge<3,  7, 17, 300>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3,  6, 18, 271, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np18);
        pair_store<14, 212, 18, 271>(app, z, np14, np18);
        pipe_bwd_edge<3,  5, 20,  39, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np20);
        pipe_bwd_edge<3,  1,  1,  87, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np1);
        pair_store<1, 87, 20, 39>(app, z, np1, np20);
        pipe_bwd_edge<3,  0,  0, 276>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3,  2, 25,   0>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3, 18,  3,   0>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3, 12, 11, 305>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3, 11, 12, 231>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3,  8, 16, 304>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3,  4, 21, 357>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<3,  3, 22,   1, false, true>(app, z, norm, post, c2v, m, pre, accS);
    }

    //------------------------------------------------------------------
    __device__
    void process_layer_row0_p4_pf(word_t* app, int z, __half2 norm, c2v_store_t& c2v, inlane_post_p4_t& post, const pf_row0_t& pf)
    {
        word_t m[ALGO103_MAX_ROW_DEGREE];
        word_t pre[ALGO103_MAX_ROW_DEGREE];
        word_t accP = box_plus_identity();
        // Leading group: 5 prefetched shared + 2 lane-resident register columns.
        pipe_fwd_edge<0,  6, 19, 180, true,  true>(app, z, post, c2v, m, pre, accP, pf.e19);
        pipe_fwd_edge<0,  9, 15, 215, false, true>(app, z, post, c2v, m, pre, accP, pf.e15);
        pipe_fwd_edge<0, 14,  9, 317, false, true>(app, z, post, c2v, m, pre, accP, pf.e9);
        pipe_fwd_edge<0, 16,  5, 181, false, true>(app, z, post, c2v, m, pre, accP, pf.e5);
        pipe_fwd_edge<0, 18,  2,  50, false, true>(app, z, post, c2v, m, pre, accP, pf.e2);
        pipe_fwd_edge<0,  2, 23,   0>(app, z, post, c2v, m, pre, accP); // post.p23
        pipe_fwd_edge<0,  3, 22,   1>(app, z, post, c2v, m, pre, accP); // post.p22 (R==0&&V==22)
        // Trailing group: barrier-dependent shared columns (written by row3).
        pipe_fwd_edge<0,  0,  0, 307>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0,  1,  1,  19>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0,  4, 21, 346>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0,  5, 20, 330>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0,  7, 18, 242>(app, z, post, c2v, m, pre, accP);
        word_t p3, p16;
        pair_load<3, 369, 16, 106>(app, z, p3, p16);
        word_t p6, p11;
        pair_load<6, 216, 11, 109>(app, z, p6, p11);
        word_t p10, p13;
        pair_load<10, 288, 13, 357>(app, z, p10, p13);
        pipe_fwd_edge<0,  8, 16, 106, false, true>(app, z, post, c2v, m, pre, accP, p16);
        pipe_fwd_edge<0, 10, 13, 357, false, true>(app, z, post, c2v, m, pre, accP, p13);
        pipe_fwd_edge<0, 11, 12,  17>(app, z, post, c2v, m, pre, accP);
        pipe_fwd_edge<0, 12, 11, 109, false, true>(app, z, post, c2v, m, pre, accP, p11);
        pipe_fwd_edge<0, 13, 10, 288, false, true>(app, z, post, c2v, m, pre, accP, p10);
        pipe_fwd_edge<0, 15,  6, 216, false, true>(app, z, post, c2v, m, pre, accP, p6);
        pipe_fwd_edge<0, 17,  3, 369, false, true>(app, z, post, c2v, m, pre, accP, p3);
        word_t accS = box_plus_identity();
        word_t np3{}, np16{}, np6{}, np11{}, np10{}, np13{};
        pipe_bwd_edge<0, 17,  3, 369, true,  false, true>(app, z, norm, post, c2v, m, pre, accS, &np3);
        pipe_bwd_edge<0, 15,  6, 216, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np6);
        pipe_bwd_edge<0, 13, 10, 288, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np10);
        pipe_bwd_edge<0, 12, 11, 109, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np11);
        pair_store<6, 216, 11, 109>(app, z, np6, np11);
        pipe_bwd_edge<0, 11, 12,  17>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0, 10, 13, 357, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np13);
        pair_store<10, 288, 13, 357>(app, z, np10, np13);
        pipe_bwd_edge<0,  8, 16, 106, false, false, true>(app, z, norm, post, c2v, m, pre, accS, &np16);
        pair_store<3, 369, 16, 106>(app, z, np3, np16);
        pipe_bwd_edge<0,  7, 18, 242>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  5, 20, 330>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  4, 21, 346>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  1,  1,  19>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  0,  0, 307>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  3, 22,   1>(app, z, norm, post, c2v, m, pre, accS); // V22 -> shared (R==0)
        pipe_bwd_edge<0,  2, 23,   0>(app, z, norm, post, c2v, m, pre, accS); // V23 -> post.p23
        pipe_bwd_edge<0, 18,  2,  50>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0, 16,  5, 181>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0, 14,  9, 317>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  9, 15, 215>(app, z, norm, post, c2v, m, pre, accS);
        pipe_bwd_edge<0,  6, 19, 180, false, true>(app, z, norm, post, c2v, m, pre, accS);
    }

    //------------------------------------------------------------------
    // Iteration drivers: run_iter_pf_seed and run_iter_pf_carry of
    // ldpc2_algo103.cuh, the same row order, barriers and prefetch placement,
    // calling the column-pair row updates and prefetch loads.
    __device__ __forceinline__
    pf_row0_t run_iter_pf_seed(word_t* app, int z, __half2 norm, c2v_store_t& c2v, inlane_post_p4_t& post)
    {
        const pf_row1_t pf1 = pf_load_row1(app, z);   // cols row0 won't write
        process_layer_row0_p4(app, z, norm, c2v, post);
        __syncthreads();                              // row0 published
        const pf_row2_t pf2 = pf_load_row2(app, z);   // cols row1 won't write
        process_layer_row1_p4_pf(app, z, norm, c2v, post, pf1);
        __syncthreads();                              // row1 published
        const pf_row3_t pf3 = pf_load_row3(app, z);   // cols row2 won't write
        process_layer_row2_p4_pf(app, z, norm, c2v, post, pf2);
        __syncthreads();                              // row2 published
        const pf_row0_t pf0 = pf_load_row0(app, z);   // next row0's indep cols
        process_layer_row3_p4_pf(app, z, norm, c2v, post, pf3);
        __syncthreads();                              // iteration-boundary barrier
        return pf0;
    }

    __device__ __forceinline__
    pf_row0_t run_iter_pf_carry(word_t* app, int z, __half2 norm, c2v_store_t& c2v, inlane_post_p4_t& post, const pf_row0_t& pf0_in)
    {
        const pf_row1_t pf1 = pf_load_row1(app, z);   // cols row0 won't write
        process_layer_row0_p4_pf(app, z, norm, c2v, post, pf0_in);
        __syncthreads();                              // row0 published
        const pf_row2_t pf2 = pf_load_row2(app, z);   // cols row1 won't write
        process_layer_row1_p4_pf(app, z, norm, c2v, post, pf1);
        __syncthreads();                              // row1 published
        const pf_row3_t pf3 = pf_load_row3(app, z);   // cols row2 won't write
        process_layer_row2_p4_pf(app, z, norm, c2v, post, pf2);
        __syncthreads();                              // row2 published
        const pf_row0_t pf0 = pf_load_row0(app, z);   // next row0's indep cols
        process_layer_row3_p4_pf(app, z, norm, c2v, post, pf3);
        __syncthreads();                              // iteration-boundary barrier
        return pf0;
    }

    //------------------------------------------------------------------
    // First iteration with the punctured columns V0/V1 elided: iter0_load_post,
    // iter0_box_acc, iter0_store_post, process_layer_row1_p4_iter0,
    // process_layer_row2_p4_iter0_pf and run_layered_rows_iter0_punctured of
    // ldpc2_algo103.cuh, reading and writing the systematic columns at
    // app_edge_ptr.
    template <int V, int SHIFT>
    __device__ __forceinline__
    word_t iter0_load_post(const word_t* app, int z, const inlane_post_p4_t& post)
    {
        if constexpr      (V == 23) { return post.p23; }
        else if constexpr (V == 24) { return post.p24; }
        else if constexpr (V == 25) { return post.p25; }
        else
        {
            return *app_edge_ptr<V, SHIFT>(app, z);
        }
    }

    template <int V, int SHIFT>
    __device__ __forceinline__
    void iter0_box_acc(const word_t* app, int z, const inlane_post_p4_t& post, word_t& acc)
    {
        // c2v[R][POS]==0 at iter0, so v2c == loaded posterior; accumulate it
        // into the running box_plus.
        acc = box_pair(acc, iter0_load_post<V, SHIFT>(app, z, post));
    }

    template <int V, int SHIFT>
    __device__ __forceinline__
    void iter0_store_post(word_t* app, int z, word_t np)
    {
        *app_edge_ptr<V, SHIFT>(app, z) = np;
    }

    //------------------------------------------------------------------
    // Iteration-0 row 1: only V0's check output (POS0, V0 SHIFT 76).
    __device__
    void process_layer_row1_p4_iter0(word_t* app, int z, __half2 norm, c2v_store_t& c2v, inlane_post_p4_t& post)
    {
        word_t acc = box_plus_identity();
        iter0_box_acc<24,   0>(app, z, post, acc); // POS1
        iter0_box_acc<23,   0>(app, z, post, acc); // POS2
        iter0_box_acc<22,   0>(app, z, post, acc); // POS3
        iter0_box_acc<21, 112>(app, z, post, acc); // POS4
        iter0_box_acc<19, 331>(app, z, post, acc); // POS5
        iter0_box_acc<17, 114>(app, z, post, acc); // POS6
        iter0_box_acc<16, 354>(app, z, post, acc); // POS7
        iter0_box_acc<15,  99>(app, z, post, acc); // POS8
        iter0_box_acc<14, 217>(app, z, post, acc); // POS9
        iter0_box_acc<12, 342>(app, z, post, acc); // POS10
        iter0_box_acc<11, 295>(app, z, post, acc); // POS11
        iter0_box_acc< 9, 178>(app, z, post, acc); // POS12
        iter0_box_acc< 8, 331>(app, z, post, acc); // POS13
        iter0_box_acc< 7, 331>(app, z, post, acc); // POS14
        iter0_box_acc< 5, 144>(app, z, post, acc); // POS15
        iter0_box_acc< 4, 288>(app, z, post, acc); // POS16
        iter0_box_acc< 3,  73>(app, z, post, acc); // POS17
        iter0_box_acc< 2,  76>(app, z, post, acc); // POS18
        const word_t cn = h2_mul_norm(acc, norm);  // leave-one-out for V0
        iter0_store_post<0, 76>(app, z, cn);        // post' = v2c(0) + cn = cn
        c2v[1][0] = cn;
    }

    //------------------------------------------------------------------
    // Iteration-0 row 2: only V1's check output (POS1, V1 SHIFT 250).
    __device__
    void process_layer_row2_p4_iter0_pf(word_t* app,
                                       int z,
                                       __half2 norm,
                                       c2v_store_t& c2v,
                                       inlane_post_p4_t& post,
                                       const pf_row2_t& pf)
    {
        word_t acc = box_plus_identity();
        iter0_box_acc< 0, 205>(app, z, post, acc); // POS0  (V0, now non-zero from row1)
        iter0_box_acc<25,   0>(app, z, post, acc); // POS2
        iter0_box_acc<24,   0>(app, z, post, acc); // POS3
        iter0_box_acc_pf(pf.e4,  acc);              // POS4  V20
        iter0_box_acc<19, 205>(app, z, post, acc); // POS5
        iter0_box_acc_pf(pf.e6,  acc);              // POS6  V18
        iter0_box_acc<17, 131>(app, z, post, acc); // POS7
        iter0_box_acc<15,  53>(app, z, post, acc); // POS8
        iter0_box_acc<14,  88>(app, z, post, acc); // POS9
        iter0_box_acc_pf(pf.e10, acc);              // POS10 V13
        iter0_box_acc_pf(pf.e11, acc);              // POS11 V10
        iter0_box_acc< 9,  63>(app, z, post, acc); // POS12
        iter0_box_acc< 8, 160>(app, z, post, acc); // POS13
        iter0_box_acc< 7, 267>(app, z, post, acc); // POS14
        iter0_box_acc_pf(pf.e15, acc);              // POS15 V6
        iter0_box_acc< 5, 256>(app, z, post, acc); // POS16
        iter0_box_acc< 4, 332>(app, z, post, acc); // POS17
        iter0_box_acc< 2, 328>(app, z, post, acc); // POS18
        const word_t cn = h2_mul_norm(acc, norm);  // leave-one-out for V1
        iter0_store_post<1, 250>(app, z, cn);       // post' = v2c(1) + cn = cn
        c2v[2][1] = cn;
    }

    //------------------------------------------------------------------
    __device__ __forceinline__
    void run_layered_rows_iter0_punctured(word_t* app, int z, __half2 norm, c2v_store_t& c2v, inlane_post_p4_t& post)
    {
        // Row 0 is a no-op at iteration 0 and is skipped with its barrier.
        // Row 1 writes only V0 and row 2 only V1, so pf2 is loaded before
        // row 1 and pf3 before row 2.  pf2.e1 reads V1 before row 2 writes
        // it, but process_layer_row2_p4_iter0_pf does not use pf2.e1.
        // Nothing is prefetched for the next iteration; run_iter_pf_seed loads
        // its own.
        const pf_row2_t pf2 = pf_load_row2(app, z);
        process_layer_row1_p4_iter0(app, z, norm, c2v, post);
        __syncthreads();
        const pf_row3_t pf3 = pf_load_row3(app, z);
        process_layer_row2_p4_iter0_pf(app, z, norm, c2v, post, pf2);
        __syncthreads();
        process_layer_row3_p4_pf(app, z, norm, c2v, post, pf3);
        __syncthreads();
    }

} // namespace algo103_clm_pairs
} // namespace

#endif // !defined(LDPC2_ALGO103_CLM_PAIRS_CUH_INCLUDED_)
