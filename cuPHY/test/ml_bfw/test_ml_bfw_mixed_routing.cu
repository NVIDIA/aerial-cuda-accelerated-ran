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

/*
 * Cross-talk gate for multi-topology routing.
 *
 * THE PROPERTY
 *
 * A group in a mixed slot must receive exactly what it would have received
 * alone. Routing is allowed to change WHERE a group is solved -- which region of
 * the window, which body instance, which pack instantiation -- and nothing else.
 *
 * This is the only gate that catches the failures multi-topology introduces: a
 * region offset computed at the wrong stride, a body handed the wrong active
 * token count, an entry flag read from the wrong origin, a pack launched over a
 * neighbour's samples. All four produce plausible weights, and none of them is
 * visible to a single-topology parity run, because a single-topology run has one
 * region at origin 0 where every offset is zero and every wrong stride
 * multiplies it.
 *
 * WHY THE COMPRESSED OUTPUT AND NOT V
 *
 * The comparison is on each group's own BFP9 coefficient buffer rather than on
 * the model's internal weight window. That buffer is caller-owned and
 * per-group, so the comparison needs no knowledge of the window layout -- which
 * is the very thing under test, and using it to read the result would let a
 * layout bug cancel itself. It is also strictly stronger: it covers the pack,
 * whose instantiation is per point.
 *
 * CONTROLLING THE SPLIT
 *
 * A lone region may be split across streams while a mixed slot's regions never
 * are, and the split changes kernel variants -- legitimately. So the two arms
 * would differ for a reason that has nothing to do with routing. The gate
 * therefore runs below the split floor, where both arms take the single-subset
 * path, and refuses to run above it rather than reporting a difference it cannot
 * attribute. Separate split-path investigations use optional local parity
 * tools, which are not part of this retained routing test.
 *
 * THE CHANNEL
 *
 * Generated internally from a seed rather than read from a file. Both arms are
 * compared against each other, never against a reference solve, so the channel's
 * distribution is irrelevant here -- only that it is identical across arms,
 * well-conditioned enough that the solve does not degenerate, and different for
 * every sample and stream so a misrouted region cannot coincide with the right
 * answer. That makes the gate hermetic and runnable as a test. Realistic-channel
 * accuracy can be studied with the optional local score_mi.py tool, which is
 * kept on disk but not shipped or required by this test.
 *
 *   ml_bfw_mixed_routing [--mix 8x1,12x2,16x1] [--prgs 34] [--seed N]
 */

#include "ml_bfw_model.h"

#include <cuda.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

constexpr int kAntennas = static_cast<int>(ML_BFW_MODEL_GNB_ANT);
// Below planSplit's floor for either bucket, so a lone region stays on one
// stream and the two arms are comparable. See the header.
constexpr uint32_t kSplitFloor = 256;
// The BFP9 compressor's fixed-point prescaler, and the default
// bfw_beta_prescaler that cuphycontroller's YAML parser falls back to. It is not
// cosmetic: bfw_scale_compress_blockFP truncates `(int)(v * beta)`, and the
// solved weights are normalized to unit energy, so every coefficient of a
// beta=1 slot quantizes to zero and the output buffer stays as it was. That is
// why the optional local solve_parity.py tool never noticed -- it reads the
// weight window and never the packed bytes. That tool is not shipped.
constexpr float kBetaPrescaler = 16384.0F;
// ctest's default SKIP_RETURN_CODE convention. Distinct from 1 (a real failure)
// and 2 (the environment could not run the test at all).
constexpr int kSkipExitCode = 77;
// The model's UE and layout-slot ceilings, which bound each compiled canvas tier.
constexpr int kModelMaxUes     = static_cast<int>(ML_BFW_MODEL_MAX_UES);
constexpr int kModelMaxStreams = static_cast<int>(ML_BFW_MODEL_MAX_STREAMS);

// The narrowest compiled stream bucket that holds the requested blocks.
constexpr int canvasBucketOf(int width, int minUes)
{
    const int bucket = minUes * width <= 16 ? 16 : 32;
    return bucket <= kModelMaxStreams ? bucket : 0;
}
constexpr int canvasBlocksOf(int width, int minUes)
{
    const int bucket = canvasBucketOf(width, minUes);
    return bucket == 0 ? 0 : (kModelMaxUes < bucket / width ? kModelMaxUes
                                                            : bucket / width);
}

// The noise the model solves at, which is the only noise a comparison of two of
// its own runs may be scored at. Overridable the same way the model's own is, so
// a harness built against a different noise power still scores at its own.
#ifndef ML_BFW_MODEL_NOISE_POWER
#define ML_BFW_MODEL_NOISE_POWER 1.0F
#endif
constexpr double kHarnessNoisePower = static_cast<double>(ML_BFW_MODEL_NOISE_POWER);

/**
 * One group's shape: how many UEs, and how many streams each of them carries.
 *
 * `ranks` is always filled, so every consumer can read it uniformly. `uniform`
 * says which ABI the group is described through -- a uniform group declares a
 * single rank and leaves ue_ranks null, which is the only form contract v5 had,
 * and a non-uniform one declares the array. Keeping both live matters: the
 * uniform form has to stay byte-for-byte what it was, and the only way to know
 * that is to keep driving it.
 */
struct Topology final {
    int ues = 0;
    int rank = 0;              // the uniform rank, or the widest one present
    std::vector<int> ranks;    // ues entries
    bool uniform = true;

    [[nodiscard]] int streams() const
    {
        int total = 0;
        for(int r : ranks) total += r;
        return total;
    }
    [[nodiscard]] int block() const { return rank <= 1 ? 1 : (rank <= 2 ? 2 : 4); }
    // The bucket, derived exactly as resolvePoint does: it follows the PADDED
    // slot count, not the live stream count. This is the bucket the topology sits
    // on ALONE; a collapsed slot may put it on a wider one, which is what
    // slotCanvasBucket below computes and why there is no canvas() here.
    [[nodiscard]] int bucket() const { return ues * block() <= 16 ? 16 : 32; }
    [[nodiscard]] std::string name() const
    {
        if(uniform) return std::to_string(ues) + "x" + std::to_string(rank);
        std::string text = std::to_string(ranks[0]);
        for(size_t i = 1; i < ranks.size(); ++i) text += "+" + std::to_string(ranks[i]);
        return text;
    }
};

Topology uniformTopology(int ues, int rank)
{
    Topology topology;
    topology.ues = ues;
    topology.rank = rank;
    topology.ranks.assign(static_cast<size_t>(ues), rank);
    topology.uniform = true;
    return topology;
}

/** One group's descriptors, owned for the lifetime of both runs. */
struct Group final {
    Topology topology;
    uint32_t prgs = 0;
    std::vector<uint8_t> ueRanks; // what ue_ranks points at, for a non-uniform group
    std::vector<mlBfwSrsLayerInput> layers;
    std::vector<float> snrDb;
    CUdeviceptr output = 0;
    size_t outputBytes = 0;
    std::vector<uint8_t> mixed;
    std::vector<uint8_t> alone;
};

const char* statusName(ml_bfw::ModelStatus status)
{
    switch(status)
    {
    case ml_bfw::ModelStatus::kSuccess: return "success";
    case ml_bfw::ModelStatus::kInvalidArgument: return "invalid-argument";
    case ml_bfw::ModelStatus::kCudaError: return "cuda-error";
    case ml_bfw::ModelStatus::kRuntimeError: return "runtime-error";
    case ml_bfw::ModelStatus::kModelDataError: return "model-data-error";
    case ml_bfw::ModelStatus::kUnsupported: return "unsupported";
    }
    return "unknown";
}

const char* cudaErrorName(const CUresult status)
{
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    return message != nullptr ? message : "unknown CUDA error";
}

bool checkCapacityBoundaries()
{
    constexpr uint32_t kLargestSupportedCapacity = 65535U;
    for(const auto& [capacity, expected] : {
            std::pair{kLargestSupportedCapacity, ml_bfw::ModelStatus::kSuccess},
            std::pair{kLargestSupportedCapacity + 1U, ml_bfw::ModelStatus::kUnsupported}})
    {
        ml_bfw::IModel* model = ml_bfw::createModel();
        if(model == nullptr)
        {
            std::fprintf(stderr, "createModel failed during capacity validation\n");
            return false;
        }
        mlBfwStaticConfig config{};
        config.struct_size = sizeof(config);
        config.max_samples_capacity = capacity;
        config.n_ues = 8;
        config.rank = 2;
        const ml_bfw::ModelStatus actual = model->configure(config);
        if(actual != expected)
        {
            std::fprintf(stderr, "capacity %u: expected %s, got %s (%s)\n", capacity,
                         statusName(expected), statusName(actual), model->getLastError());
            ml_bfw::destroyModel(model);
            return false;
        }
        ml_bfw::destroyModel(model);
    }
    return true;
}

/**
 * A deterministic complex channel, Box-Muller over a 64-bit LCG.
 *
 * Reproducible across hosts and compilers because the generator is written out
 * rather than taken from <random>, whose engines are portable but whose
 * distributions are not.
 */
std::vector<__half2> generateChannel(size_t elements, uint64_t seed)
{
    std::vector<__half2> values(elements);
    uint64_t state = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    auto uniform = [&state]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        // Top 24 bits, shifted off zero so the log below stays finite.
        return (static_cast<double>(state >> 40) + 0.5) / 16777216.0;
    };
    for(size_t i = 0; i < elements; ++i)
    {
        const double radius = std::sqrt(-2.0 * std::log(uniform()));
        const double angle = 6.283185307179586 * uniform();
        // Unit average power per antenna-stream entry, matching what a
        // normalized SRS estimate carries into the FP16 input.
        values[i] = __floats2half2_rn(static_cast<float>(radius * std::cos(angle) * 0.7071068),
                                      static_cast<float>(radius * std::sin(angle) * 0.7071068));
    }
    return values;
}

std::vector<Topology> parseMix(const std::string& text)
{
    std::vector<Topology> mix;
    size_t start = 0;
    while(start <= text.size())
    {
        const size_t comma = text.find(',', start);
        const std::string token =
            text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if(token.find('+') != std::string::npos)
        {
            // A non-uniform group, written as its per-UE ranks: 2+2+1+1 is four
            // UEs carrying six streams in four 2-wide blocks. The UE count is the
            // list's length, so the token cannot disagree with itself.
            Topology topology;
            topology.uniform = false;
            size_t cursor = 0;
            while(cursor <= token.size())
            {
                const size_t plus = token.find('+', cursor);
                const std::string field = token.substr(
                    cursor, plus == std::string::npos ? std::string::npos : plus - cursor);
                const int rank = std::atoi(field.c_str());
                if(rank <= 0)
                {
                    std::fprintf(stderr, "--mix rank list '%s' has a non-positive entry\n",
                                 token.c_str());
                    std::exit(2);
                }
                topology.ranks.push_back(rank);
                topology.rank = std::max(topology.rank, rank);
                if(plus == std::string::npos) break;
                cursor = plus + 1;
            }
            topology.ues = static_cast<int>(topology.ranks.size());
            mix.push_back(topology);
            if(comma == std::string::npos) break;
            start = comma + 1;
            continue;
        }
        const size_t cross = token.find('x');
        if(cross == std::string::npos)
        {
            std::fprintf(stderr, "--mix expects UxR or R+R+R tokens, got '%s'\n",
                         token.c_str());
            std::exit(2);
        }
        const std::string_view ueText{token.data(), cross};
        const std::string_view rankText{token.data() + cross + 1, token.size() - cross - 1};
        int ues = 0;
        int rank = 0;
        const auto [ueEnd, ueError] =
            std::from_chars(ueText.data(), ueText.data() + ueText.size(), ues);
        const auto [rankEnd, rankError] =
            std::from_chars(rankText.data(), rankText.data() + rankText.size(), rank);
        if(ueError != std::errc{} || ueEnd != ueText.data() + ueText.size() || ues <= 0
           || rankError != std::errc{} || rankEnd != rankText.data() + rankText.size()
           || rank <= 0)
        {
            std::fprintf(stderr, "--mix token '%s' must use positive UxR values\n",
                         token.c_str());
            std::exit(2);
        }
        mix.push_back(uniformTopology(ues, rank));
        if(comma == std::string::npos) break;
        start = comma + 1;
    }
    return mix;
}

/** BFP9 bytes one group's coefficient buffer holds. */
size_t bundleBytes()
{
    return static_cast<size_t>(kAntennas) / 4 * 9 + 1;
}

/**
 * Fill one group's layer descriptors.
 *
 * Every group reads the SAME device SRS buffer at stride `srsStreams`, taking
 * its first `streams` columns. Sharing the source is deliberate: the two arms
 * have to see identical input down to the bit, and a per-arm copy would leave
 * that to be argued rather than guaranteed.
 */
void describeLayers(Group& group, CUdeviceptr srs, int srsStreams, uint32_t prgOrigin)
{
    const int streams = group.topology.streams();
    group.layers.resize(streams);
    for(int s = 0; s < streams; ++s)
    {
        mlBfwSrsLayerInput& layer = group.layers[s];
        layer = mlBfwSrsLayerInput{};
        layer.channel = reinterpret_cast<const __half2*>(srs)
                        + static_cast<size_t>(prgOrigin) * kAntennas * srsStreams + s;
        layer.strides[0] = kAntennas * srsStreams; // next PRB group = next sample
        layer.strides[1] = srsStreams;             // next antenna
        layer.strides[2] = 1;                      // unused: ue_layer_index is 0
        layer.element_size_bytes = ML_BFW_SRS_COMPLEX_FP16_BYTES;
        layer.start_prb_group_offset = 0;
        layer.prb_group_stride = 1;
        layer.channel_start_prb_group = 0;
        layer.start_valid_prg = 0;
        layer.n_valid_prg = static_cast<uint16_t>(group.prgs);
        layer.ue_layer_index = 0;
    }
}

/**
 * Every column of the solved window that no stream owns must be exactly zero.
 *
 * Two kinds of column qualify, and they are padded for different reasons. The
 * ones past the last UE belong to a UE the topology does not carry. The ones
 * inside a UE's block belong to a stream the UE does not fill, which happens
 * whenever the block is wider than some UE's rank -- a rank-3 UE on the 4-wide
 * layout, since there is no 3-wide block, and every narrower UE of a
 * non-uniform group.
 *
 * The window is indexed [sample][antenna][bucket] at the POINT's bucket rather
 * than the build's capacity: a region packs its samples at its own stride, which
 * is what lets a mixed slot carry regions of two different buckets in one
 * allocation. Reading it at the capacity's stride would walk a 16-stream point's
 * window at double pitch and call the second half of every row padding.
 *
 * `spans` gives the layout of each consecutive stretch of samples. Fixed-rank
 * legacy physics uses per-UE blocks; offsets-driven physics (non-uniform,
 * rank-3, or collapsed) compacts its live streams into a prefix.
 */
struct Span final {
    const Topology* topology;
    uint32_t samples;
    /**
     * The layout the group actually sat on, which is NOT recoverable from the
     * topology once a slot may be collapsed: the group then rides the slot's
     * pinned canvas, while offsets-driven physics reports its live streams as a
     * compact prefix. Reading either with the fixed-rank block rule would call
     * a live column padding and report a leak that is a harness bug.
     */
    int width;
    int bucket;
    // Offsets-driven physics writes live streams as a dense prefix [0, K).
    // Fixed-rank legacy physics retains the per-UE block layout.
    bool compact;
};

/**
 * Per-UE block mutual information of one sample, in bits.
 *
 * THE METRIC, AND WHY NOT L2
 *
 * V is determined only up to a per-UE unitary inside that UE's rank subspace --
 * a rank-2 UE decodes its two streams jointly, so a rotation between them costs
 * nothing operationally. Elementwise L2 penalizes exactly that rotation, and at
 * the former kModelNoisePower = 1e-3 diagnostic is ill-conditioned enough that
 * one FP16 ULP of input perturbation moves the weights ~300x more than it moves
 * the rate. Measured here: two arms differing only in their region's SAMPLE
 * COUNT -- which changes nothing but a few reduction orders -- sit at 1.2
 * relative L2 while their rate agrees to a fraction of a percent. The optional
 * local score_mi.py tool recorded the same finding against the checkpoint's
 * own metric; it is not part of the shipped test suite.
 *
 * So MI it is, in the block form the reference uses: for UE u carrying d
 * streams, with G = H^H V the effective channel over the live columns,
 *
 *   MI_u = log2 det(I + R^-1 S S^H) = log2 det(R + S S^H) - log2 det(R)
 *
 * where S is u's own d x d diagonal block of G and R = N I + sum over the
 * columns of OTHER UEs of their d-vector outer products -- the interference an
 * MMSE receiver on u's d antennas actually sees. Both determinants are of
 * Hermitian positive-definite d x d matrices, so each is the product of a
 * Cholesky diagonal, and d <= 4 keeps that exact and unrolled-small.
 */
double blockMi(const cuComplex* channelSample, const cuComplex* weightSample, int bucket,
               int width, const Topology& topology, double noise)
{
    // The live columns, UE-major, with each UE's span recorded so the blocks can
    // be cut out of G. Live columns are not a prefix: a rank-1 UE in a 2-wide
    // block leaves its second column dead.
    //
    // `width` is the block width of the LAYOUT the sample was solved on, which is
    // the group's own only while the slot did not collapse. On a canvas it is the
    // canvas's, and using the topology's would read another UE's coefficients as
    // this one's.
    std::vector<int> column;
    std::vector<int> firstOfUe(topology.ues, 0);
    for(int ue = 0; ue < topology.ues; ++ue)
    {
        firstOfUe[ue] = static_cast<int>(column.size());
        for(int lane = 0; lane < topology.ranks[static_cast<size_t>(ue)]; ++lane)
            column.push_back(ue * width + lane);
    }
    const int live = static_cast<int>(column.size());

    // G = H^H V over the live columns only. The dead ones carry exact zero in
    // both factors, so including them would add nothing but arithmetic.
    std::vector<std::complex<double>> g(static_cast<size_t>(live) * live);
    for(int i = 0; i < live; ++i)
    {
        for(int j = 0; j < live; ++j)
        {
            std::complex<double> sum{0.0, 0.0};
            for(int antenna = 0; antenna < kAntennas; ++antenna)
            {
                const cuComplex h =
                    channelSample[static_cast<size_t>(antenna) * bucket + column[i]];
                const cuComplex v =
                    weightSample[static_cast<size_t>(antenna) * bucket + column[j]];
                sum += std::conj(std::complex<double>(h.x, h.y))
                       * std::complex<double>(v.x, v.y);
            }
            g[static_cast<size_t>(i) * live + j] = sum;
        }
    }

    // log2 det of a Hermitian positive-definite d x d, by Cholesky. Returns
    // -infinity's stand-in (a large negative) on a non-positive pivot, which a
    // caller reads as "this UE carries nothing" rather than as a NaN.
    auto logDet = [](std::vector<std::complex<double>> a, int d) {
        double total = 0.0;
        for(int i = 0; i < d; ++i)
        {
            std::complex<double> diagonal = a[static_cast<size_t>(i) * d + i];
            double pivot = diagonal.real();
            for(int k = 0; k < i; ++k)
            {
                const std::complex<double> l = a[static_cast<size_t>(i) * d + k];
                pivot -= std::norm(l);
            }
            if(!(pivot > 0.0)) return -1.0e30;
            const double root = std::sqrt(pivot);
            a[static_cast<size_t>(i) * d + i] = std::complex<double>(root, 0.0);
            total += 2.0 * std::log2(root);
            for(int r = i + 1; r < d; ++r)
            {
                std::complex<double> value = a[static_cast<size_t>(r) * d + i];
                for(int k = 0; k < i; ++k)
                    value -= a[static_cast<size_t>(r) * d + k]
                             * std::conj(a[static_cast<size_t>(i) * d + k]);
                a[static_cast<size_t>(r) * d + i] = value / root;
            }
        }
        return total;
    };

    double mi = 0.0;
    for(int ue = 0; ue < topology.ues; ++ue)
    {
        const int d = topology.ranks[static_cast<size_t>(ue)];
        const int base = firstOfUe[ue];
        std::vector<std::complex<double>> r(static_cast<size_t>(d) * d,
                                            std::complex<double>(0.0, 0.0));
        for(int i = 0; i < d; ++i) r[static_cast<size_t>(i) * d + i] = noise;
        for(int j = 0; j < live; ++j)
        {
            if(j >= base && j < base + d) continue; // u's own streams are the signal
            for(int i = 0; i < d; ++i)
                for(int k = 0; k < d; ++k)
                    r[static_cast<size_t>(i) * d + k] +=
                        g[static_cast<size_t>(base + i) * live + j]
                        * std::conj(g[static_cast<size_t>(base + k) * live + j]);
        }
        std::vector<std::complex<double>> total = r;
        for(int i = 0; i < d; ++i)
            for(int k = 0; k < d; ++k)
            {
                std::complex<double> sum{0.0, 0.0};
                for(int m = 0; m < d; ++m)
                    sum += g[static_cast<size_t>(base + i) * live + base + m]
                           * std::conj(g[static_cast<size_t>(base + k) * live + base + m]);
                total[static_cast<size_t>(i) * d + k] += sum;
            }
        const double numerator = logDet(total, d);
        const double denominator = logDet(r, d);
        if(numerator < -1.0e29 || denominator < -1.0e29) continue;
        mi += numerator - denominator;
    }
    return mi;
}

bool checkPaddedZero(const std::vector<cuComplex>& window,
                     const std::vector<Span>& spans,
                     const std::string& label)
{
    size_t dirty = 0;
    int firstColumn = -1;
    int firstWidth = 1;
    bool firstCompact = false;
    const Topology* firstTopology = nullptr;
    uint32_t base = 0;
    for(const Span& span : spans)
    {
        const Topology& topology = *span.topology;
        const int ues = topology.ues;
        const int block = span.width;
        const int bucket = span.bucket;
        for(uint32_t s = 0; s < span.samples && dirty == 0; ++s)
        {
            for(int antenna = 0; antenna < kAntennas; ++antenna)
            {
                const size_t row = (static_cast<size_t>(base + s) * kAntennas + antenna)
                                   * static_cast<size_t>(bucket);
                for(int k = 0; k < bucket; ++k)
                {
                    const int ue = k / block;
                    const int lane = k - ue * block;
                    // Per UE, because a non-uniform group's live lanes end at a
                    // different place in each block.
                    const bool live =
                        span.compact
                            ? k < topology.streams()
                            : ue < ues
                                  && lane < topology.ranks[static_cast<size_t>(ue)];
                    if(live)
                        continue; // a live stream's own column
                    const cuComplex& value = window[row + static_cast<size_t>(k)];
                    if(value.x == 0.0F && value.y == 0.0F) continue;
                    if(firstColumn < 0)
                    {
                        firstColumn = k;
                        firstWidth = block;
                        firstCompact = span.compact;
                        firstTopology = &topology;
                    }
                    ++dirty;
                }
            }
        }
        base += span.samples;
    }
    if(dirty == 0) return true;
    if(firstCompact)
    {
        std::fprintf(stderr,
                     "%s: %zu padded weight components are non-zero, first at column %d "
                     "(compact live prefix has %d streams)\n",
                     label.c_str(), dirty, firstColumn, firstTopology->streams());
        return false;
    }
    const int ue = firstColumn / firstWidth;
    // Past the topology's last UE the column is canvas padding and there is no
    // rank to name, which is exactly the case a collapsed slot introduces: a
    // 8x1 group on the 16-block canvas leaves blocks 8..15 wholly dead.
    const int rank = ue < firstTopology->ues
                         ? firstTopology->ranks[static_cast<size_t>(ue)]
                         : 0;
    std::fprintf(stderr,
                 "%s: %zu padded weight components are non-zero, first at column %d "
                 "(UE %d lane %d of a %d-wide block carrying rank %d)\n",
                 label.c_str(), dirty, firstColumn, ue, firstColumn % firstWidth,
                 firstWidth, rank);
    return false;
}

mlBfwGroupInput describeGroup(const Group& group)
{
    mlBfwGroupInput input{};
    input.layers = group.layers.data();
    input.ue_snr_db = group.snrDb.data();
    input.bfw_comp_coef = reinterpret_cast<uint8_t*>(group.output);
    input.streams = static_cast<uint32_t>(group.topology.streams());
    input.rank = static_cast<uint16_t>(group.topology.rank);
    input.n_ues = static_cast<uint16_t>(group.topology.ues);
    // Null for a uniform group, so that form keeps going down the path it always
    // did rather than through the per-UE one.
    input.ue_ranks = group.topology.uniform ? nullptr : group.ueRanks.data();
    input.n_prb_groups = group.prgs;
    input.start_prb = 0;
    input.beam_id_offset = -1;
    return input;
}

/**
 * Solve one binding and copy each group's coefficients back.
 *
 * `defaultTopology` configures the instance's default point, which is what the
 * window split is planned against. The mixed arm names the first topology and
 * the reference arm names its own class's, so in both arms the group under test
 * is running on an instance configured for a point it is allowed to be.
 */
bool solve(const std::vector<mlBfwGroupInput>& inputs,
           std::vector<Group*>& targets,
           uint32_t capacity,
           uint32_t batch,
           const Topology& defaultTopology,
           bool mixedArm,
           const std::string& label,
           std::vector<cuComplex>* windowOut = nullptr,
           std::vector<cuComplex>* channelOut = nullptr,
           // Non-zero asks for a timed re-enqueue after the correctness one, and
           // suppresses this arm's printing. The median lands in *usOut.
           int benchIters = 0,
           double* usOut = nullptr,
           // The block width of the canvas this arm expects the slot to collapse
           // onto, or 0 for "each group on its own". Only the readback needs it:
           // the model decides the collapse for itself from
           // ML_BFW_COLLAPSE_FLOOR, and this is how the harness says which
           // layout it should therefore read the window at.
           int canvasWidth = 0)
{
    const bool quiet = benchIters > 0;
    ml_bfw::IModel* model = ml_bfw::createModel();
    if(model == nullptr)
    {
        std::fprintf(stderr, "createModel failed\n");
        return false;
    }
    auto check = [&](ml_bfw::ModelStatus status, const char* what) {
        if(status == ml_bfw::ModelStatus::kSuccess) return true;
        std::fprintf(stderr, "%s: %s (%s)\n", what, statusName(status), model->getLastError());
        return false;
    };

    mlBfwStaticConfig config{};
    config.struct_size = sizeof(config);
    config.max_samples_capacity = capacity;
    config.n_ues = static_cast<uint32_t>(defaultTopology.ues);
    config.rank = static_cast<uint32_t>(defaultTopology.rank);
    bool ok = check(model->configure(config), "configure") && check(model->initialize(), "initialize");

    uint32_t activeEntries = 0;
    if(ok)
    {
        mlBfwBinding binding{};
        binding.struct_size = sizeof(binding);
        binding.groups = inputs.data();
        binding.group_count = static_cast<uint32_t>(inputs.size());
        binding.normalization_selector = 0;
        binding.compression_bitwidth = 9;
        binding.beta = kBetaPrescaler;
        ok = check(model->bind(binding, activeEntries), "bind");
    }
    if(ok && activeEntries != batch)
    {
        std::fprintf(stderr, "bind selected %u of %u entries\n", activeEntries, batch);
        ok = false;
    }

    CUstream stream = nullptr;
    if(ok && cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS)
    {
        std::fprintf(stderr, "stream creation failed\n");
        ok = false;
    }
    if(ok) ok = check(model->enqueue(stream, batch), "enqueue");
    const CUresult solveStatus = ok ? cuStreamSynchronize(stream) : CUDA_SUCCESS;
    if(ok && solveStatus != CUDA_SUCCESS)
    {
        std::fprintf(stderr, "solve failed: %s\n", cudaErrorName(solveStatus));
        ok = false;
    }
    if(ok && benchIters > 0)
    {
        // The whole slot's enqueue, which is the quantity the collapse trades:
        // one masked region against several fused ones. Timed with events on the
        // model's own stream so the measurement covers the launches and not the
        // host-side binding, which happens once per slot either way.
        //
        // The MEDIAN of the repetitions, and the caller interleaves the two arms
        // rather than running one after the other. GPU clocks cannot be locked on
        // this machine -- nvidia-smi -lgc needs privileges the policy withholds --
        // so a block of one arm followed by a block of the other would let a clock
        // ramp masquerade as a difference between them.
        CUevent begin = nullptr, end = nullptr;
        std::vector<float> samples(static_cast<size_t>(benchIters), 0.0F);
        if(cuEventCreate(&begin, CU_EVENT_DEFAULT) != CUDA_SUCCESS
           || cuEventCreate(&end, CU_EVENT_DEFAULT) != CUDA_SUCCESS)
        {
            std::fprintf(stderr, "event creation failed\n");
            ok = false;
        }
        for(int i = 0; ok && i < 20; ++i)
            ok = model->enqueue(stream, batch) == ml_bfw::ModelStatus::kSuccess;
        if(ok) ok = cuStreamSynchronize(stream) == CUDA_SUCCESS;
        for(int i = 0; ok && i < benchIters; ++i)
        {
            ok = cuEventRecord(begin, stream) == CUDA_SUCCESS;
            if(!ok) break;
            ok = model->enqueue(stream, batch) == ml_bfw::ModelStatus::kSuccess;
            if(ok) ok = cuEventRecord(end, stream) == CUDA_SUCCESS;
            if(ok) ok = cuEventSynchronize(end) == CUDA_SUCCESS;
            if(ok) ok = cuEventElapsedTime(&samples[i], begin, end) == CUDA_SUCCESS;
        }
        if(ok)
        {
            std::sort(samples.begin(), samples.end());
            if(usOut != nullptr)
                *usOut = static_cast<double>(samples[samples.size() / 2]) * 1e3;
        }
        if(begin != nullptr) cuEventDestroy(begin);
        if(end != nullptr) cuEventDestroy(end);
    }
    if(ok && !quiet)
    {
        // The solved window, before the pack reads it. Reported so that an
        // all-zero coefficient buffer can be attributed: zero weights mean the
        // solve or its region offsets are wrong, non-zero weights with zero
        // coefficients mean the pack is.
        cuComplex* weights = nullptr;
        cuComplex* unusedChannel = nullptr;
        float* unusedSnr = nullptr;
        uint32_t* unusedFlags = nullptr;
        if(check(model->getBuffers(&unusedChannel, &unusedSnr, &weights, &unusedFlags),
                 "getBuffers"))
        {
            std::vector<cuComplex> window(static_cast<size_t>(batch)
                                          * static_cast<size_t>(kAntennas)
                                          * static_cast<size_t>(kModelMaxStreams));
            if(cuMemcpyDtoH(window.data(), reinterpret_cast<CUdeviceptr>(weights),
                            window.size() * sizeof(cuComplex))
               == CUDA_SUCCESS)
            {
                double peak = 0.0;
                for(const cuComplex& value : window)
                {
                    peak = std::max(peak, std::abs(static_cast<double>(value.x)));
                    peak = std::max(peak, std::abs(static_cast<double>(value.y)));
                }
                std::printf("  %-18s peak |V| = %.6g\n", label.c_str(), peak);

                // The alone arm is ONE region at origin 0, so its whole window
                // is on one known layout -- its own point, or the canvas the
                // caller named -- and the padded columns can be named.
                // The mixed arm cannot say that -- its regions have different
                // buckets and origins -- so the check is made here, where the
                // answer is unambiguous, and the mixed arm relies on the byte
                // comparison against it.
                //
                // Exact zero, because V is normalized by its Frobenius norm over
                // ALL the bucket's columns: a padded column carrying anything
                // rescales every live stream rather than only spoiling its own
                // slot. Measured, not argued -- 1e4 on one dead lane drives the
                // live peak to zero in the decode path.
                //
                // Offsets-driven output is compact, so its padding begins at K;
                // fixed-rank output retains the per-UE block rule. Confusing the
                // two makes a live compacted stream look like a dirty dead lane.
                std::vector<Span> spans;
                for(const Group* group : targets)
                {
                    const int width =
                        canvasWidth > 0 ? canvasWidth : group->topology.block();
                    int widest = 0;
                    for(const Group* target : targets)
                        widest = std::max(widest, target->topology.ues);
                    const int bucket = canvasWidth > 0 ? canvasBucketOf(canvasWidth, widest)
                                                       : group->topology.bucket();
                    const bool compact = canvasWidth > 0 || !group->topology.uniform
                                         || group->topology.rank == 3;
                    spans.push_back(
                        Span{&group->topology, group->prgs, width, bucket, compact});
                }
                if(!mixedArm && !checkPaddedZero(window, spans, label)) ok = false;
                if(windowOut != nullptr) *windowOut = window;
                if(channelOut != nullptr)
                {
                    channelOut->assign(window.size(), cuComplex{0.0F, 0.0F});
                    if(cuMemcpyDtoH(channelOut->data(),
                                    reinterpret_cast<CUdeviceptr>(unusedChannel),
                                    channelOut->size() * sizeof(cuComplex))
                       != CUDA_SUCCESS)
                    {
                        std::fprintf(stderr, "channel readback failed\n");
                        ok = false;
                    }
                }
            }
        }
        for(Group* group : targets)
        {
            std::vector<uint8_t>& into = mixedArm ? group->mixed : group->alone;
            into.assign(group->outputBytes, 0);
            if(cuMemcpyDtoH(into.data(), group->output, group->outputBytes) != CUDA_SUCCESS)
            {
                std::fprintf(stderr, "coefficient readback failed\n");
                ok = false;
            }
        }
    }
    if(stream != nullptr) cuStreamDestroy(stream);
    ml_bfw::destroyModel(model);
    return ok;
}

} // namespace

int main(int argc, char** argv)
{
    std::string mixText = "8x1,12x2,16x1";
    // Whether to add the third arm: the same slot solved with collapsing off and
    // then on, compared in FP32. The first two arms prove the routing is faithful
    // to itself under whatever collapse setting is in force; this one prices the
    // setting, by saying how far a collapsed region's weights move from the fused
    // ones the natural keying would have produced. It is off by default because
    // it doubles the run and because the answer is a measurement rather than a
    // pass/fail -- it is reported, and only a gross divergence fails.
    bool collapseParity = false;
    // Timed repetitions of the whole slot, collapse off against collapse on. Zero
    // is off; the arm reports and never fails, because what it measures is where
    // the trade turns over and that is a number to choose a default with, not a
    // property to assert.
    int benchIters = 0;
    uint32_t prgs = 34;
    uint64_t seed = 20260911;
    for(int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        const bool hasNext = i + 1 < argc;
        if(arg == "--mix" && hasNext) mixText = argv[++i];
        else if(arg == "--collapse-parity") collapseParity = true;
        else if(arg == "--bench" && hasNext) benchIters = std::atoi(argv[++i]);
        else if(arg == "--prgs" && hasNext) prgs = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if(arg == "--seed" && hasNext) seed = std::strtoull(argv[++i], nullptr, 10);
        else
        {
            std::fprintf(stderr,
                         "usage: %s [--mix 8x1,12x2,16x1] [--prgs N] [--seed N] "
                         "[--collapse-parity] [--bench ITERS]\n",
                         argv[0]);
            return 2;
        }
    }
    const std::vector<Topology> requested = parseMix(mixText);
    if(requested.size() < 2)
    {
        std::fprintf(stderr, "--mix needs at least two topologies to be a cross-talk test\n");
        return 2;
    }
    if(prgs == 0)
    {
        std::fprintf(stderr, "--prgs must be positive\n");
        return 2;
    }

    if(cuInit(0) != CUDA_SUCCESS)
    {
        std::fprintf(stderr, "no CUDA driver\n");
        return 2;
    }
    CUdevice probeDevice = 0;
    CUcontext probeContext = nullptr;
    if(cuDeviceGet(&probeDevice, 0) != CUDA_SUCCESS
       || cuDevicePrimaryCtxRetain(&probeContext, probeDevice) != CUDA_SUCCESS
       || cuCtxSetCurrent(probeContext) != CUDA_SUCCESS)
    {
        std::fprintf(stderr, "no CUDA device\n");
        return 2;
    }
    if(cuCtxSynchronize() != CUDA_SUCCESS)
    {
        std::fprintf(stderr, "CUDA context synchronization failed\n");
        return 2;
    }
    if(!checkCapacityBoundaries()) return 2;

    // Which of the requested topologies can this build actually serve?
    //
    // Asked before any work, because a mix may legitimately name one it cannot:
    // rank 3 needs a 4-wide per-UE block and therefore a PD=4 build. Single-UE
    // rank 2/3/4 points are offered when the configured model extents include
    // them. The same test command has to be honest on every build.
    //
    // Unservable topologies are DROPPED rather than failing the run, and the
    // remaining mix is still a cross-talk test of exactly the points that are
    // there. Dropping the whole run instead would trade one unservable point for
    // the coverage of thirty-one servable ones. Each drop is printed with the
    // build's own reason, so a green run never looks like coverage it did not get.
    std::vector<Topology> mix;
    for(const Topology& topology : requested)
    {
        ml_bfw::IModel* probe = ml_bfw::createModel();
        if(probe == nullptr)
        {
            std::fprintf(stderr, "createModel failed\n");
            return 2;
        }
        mlBfwStaticConfig config{};
        config.struct_size = sizeof(config);
        config.max_samples_capacity = static_cast<uint32_t>(requested.size()) * prgs;
        config.n_ues = static_cast<uint32_t>(topology.ues);
        config.rank = static_cast<uint32_t>(topology.rank);
        const ml_bfw::ModelStatus status = probe->configure(config);
        if(status == ml_bfw::ModelStatus::kSuccess)
        {
            mix.push_back(topology);
        }
        else if(status == ml_bfw::ModelStatus::kUnsupported)
        {
            std::printf("dropped %-5s not served by this build -- %s\n",
                        topology.name().c_str(), probe->getLastError());
        }
        else
        {
            std::fprintf(stderr, "configure %s: %s (%s)\n", topology.name().c_str(),
                         statusName(status), probe->getLastError());
            ml_bfw::destroyModel(probe);
            return 2;
        }
        ml_bfw::destroyModel(probe);
    }
    if(mix.size() < 2)
    {
        std::printf("SKIP: %zu of the %zu requested topologies are served, which is too "
                    "few for a cross-talk comparison\n",
                    mix.size(), requested.size());
        return kSkipExitCode;
    }

    const uint32_t batch = static_cast<uint32_t>(mix.size()) * prgs;
    if(batch >= kSplitFloor)
    {
        std::fprintf(stderr,
                     "%u samples is at or above the %u split floor: a lone region would "
                     "split across streams while the mixed slot's never do, and the arms "
                     "would differ for a reason other than routing. Lower --prgs.\n",
                     batch, kSplitFloor);
        return 2;
    }

    // One SRS buffer, wide enough for the widest topology in the mix and long
    // enough for every group to take a disjoint span of PRB groups. Disjoint
    // spans matter: if two groups read the same samples, a cross-talk bug that
    // swapped their regions would produce matching output and pass.
    int srsStreams = 0;
    for(const Topology& topology : mix) srsStreams = std::max(srsStreams, topology.streams());
    const size_t elements = static_cast<size_t>(batch) * kAntennas * srsStreams;

    const std::vector<__half2> srs = generateChannel(elements, seed);
    CUdeviceptr srsDevice = 0;
    if(cuMemAlloc(&srsDevice, srs.size() * sizeof(__half2)) != CUDA_SUCCESS
       || cuMemcpyHtoD(srsDevice, srs.data(), srs.size() * sizeof(__half2)) != CUDA_SUCCESS)
    {
        std::fprintf(stderr, "SRS upload failed\n");
        return 2;
    }

    std::vector<Group> groups(mix.size());
    uint32_t prgOrigin = 0;
    for(size_t g = 0; g < mix.size(); ++g)
    {
        Group& group = groups[g];
        group.topology = mix[g];
        group.prgs = prgs;
        group.snrDb.assign(group.topology.ues, 20.0F);
        group.ueRanks.clear();
        for(int rank : group.topology.ranks)
            group.ueRanks.push_back(static_cast<uint8_t>(rank));
        describeLayers(group, srsDevice, srsStreams, prgOrigin);
        prgOrigin += prgs;

        group.outputBytes = static_cast<size_t>(group.topology.streams()) * prgs * bundleBytes();
        if(cuMemAlloc(&group.output, group.outputBytes) != CUDA_SUCCESS)
        {
            std::fprintf(stderr, "coefficient allocation failed\n");
            return 2;
        }
    }

    std::printf("cross-talk gate: mix=%s prgs=%u batch=%u seed=%llu\n", mixText.c_str(), prgs,
                batch, static_cast<unsigned long long>(seed));

    // The mixed arm: every topology in one binding, one instance, one slot.
    {
        std::vector<mlBfwGroupInput> inputs;
        std::vector<Group*> targets;
        for(Group& group : groups)
        {
            inputs.push_back(describeGroup(group));
            targets.push_back(&group);
        }
        if(!solve(inputs, targets, batch, batch, mix[0], /*mixedArm=*/true, "mixed slot"))
        {
            std::fprintf(stderr, "mixed arm failed\n");
            return 1;
        }
    }

    // The reference arm: one REGION's worth of groups at a time, on its own
    // instance, at the same capacity and reading the same SRS spans. Zeroing the
    // buffers first means a group whose pack never ran cannot pass by leaving the
    // mixed arm's bytes behind.
    //
    // A region rather than a group, and that is not a convenience -- it is what
    // makes the comparison mean anything. The body picks its kernel variants from
    // the sample count it is handed: several `B >= tcCap` gates engage the
    // tensor-core forms of the attention and linear layers, and a further gate
    // folds the attention epilogue only below a batch. Those variants are not
    // bit-identical to the CUDA-core ones, by design. So a group solved in a
    // region of 28 samples and the same group solved in a region of 14 legitimately
    // differ in the last bits, and a reference arm that always used one group would
    // report that as a routing failure the moment a slot carried two groups of the
    // same topology.
    //
    // Holding the region's sample count fixed across the arms isolates the thing
    // this gate is actually for: whether the presence of OTHER regions in the slot
    // changes what this one receives.
    // Which families the model will collapse, decided exactly as bind() decides
    // it: a family is the set of topologies sharing a canvas, and it collapses
    // when the NATURAL keying would give it at least `collapseFloor` regions.
    //
    // Mirrored rather than queried because the model exposes no such report, and
    // reproducing the rule is what keeps this a routing test under collapsing
    // too: a collapsed family's members legitimately receive different bytes
    // than they would alone, so the reference arm has to run the family the same
    // way -- together, on one region -- and then the comparison is once again
    // about cross-talk between regions rather than about the collapse itself.
    //
    // The family is the WHOLE SLOT, on one PINNED canvas: the canvas is the
    // widest point of the slot's widest block width that the build serves, not
    // the widest member the slot happens to carry. So a 4x2 group, a 16x1 group
    // and a 16x2 group are one family -- the narrower two ride the 2-wide canvas
    // with their surplus lanes padded -- and the canvas a slot lands on is a
    // function of one number, its widest width. That is what lets the whole slot
    // be one region and therefore one captured graph, and what makes the
    // capturable set finite: one canvas per width rather than one per member.
    //
    // It also means the canvas is a property of the SLOT, so the reference arm
    // below has to bind the whole slot together rather than one topology at a
    // time; the class it builds is exactly that slot.
    int collapseFloor = 0;
    if(const char* floor = std::getenv("ML_BFW_COLLAPSE_FLOOR"))
    {
        const long parsed = std::strtol(floor, nullptr, 10);
        if(parsed > 0) collapseFloor = static_cast<int>(parsed);
    }
    // The slot's widest block width, which is the only input the pinned canvas
    // takes, and the canvas's bucket that follows from it. The bucket is what the
    // collapse-parity arm strides its merged window by, so it is computed
    // unconditionally: that arm sets the floor itself rather than inheriting the
    // environment's.
    int slotWidth = 0;
    int slotUes = 0;
    for(const Group& group : groups) slotWidth = std::max(slotWidth, group.topology.block());
    for(const Group& group : groups) slotUes = std::max(slotUes, group.topology.ues);
    const int slotCanvasBucket = slotWidth > 0 ? canvasBucketOf(slotWidth, slotUes) : 0;
    // Whether the slot CAN ride that canvas. A group with more UEs than the
    // canvas has blocks cannot, and then the slot keeps the natural keying
    // entirely -- the K=32 corner, where a 12-UE rank-2 group beside a rank-3 one
    // would want 12 four-wide blocks. bind() declines the fold for the whole slot
    // rather than folding part of it.
    const bool canvasFits = slotWidth > 0 && [&] {
        const int blocks = canvasBlocksOf(slotWidth, slotUes);
        for(const Group& group : groups)
            if(group.topology.ues > blocks) return false;
        return true;
    }();
    // One decision for the slot, mirroring bind(): the floor is counted over the
    // distinct regions the NATURAL keying would have opened.
    const bool collapsing = collapseFloor > 0 && canvasFits && [&] {
        int distinct = 0;
        for(size_t i = 0; i < groups.size(); ++i)
        {
            const Topology& a = groups[i].topology;
            bool seen = false;
            for(size_t j = 0; j < i && !seen; ++j)
            {
                const Topology& b = groups[j].topology;
                seen = b.ues == a.ues && b.block() == a.block()
                       && b.streams() == a.streams();
            }
            if(!seen) ++distinct;
        }
        return distinct >= collapseFloor;
    }();

    std::vector<std::vector<size_t>> classes;
    if(collapsing)
    {
        // One region for the slot, so one class: the reference arm binds every
        // group together and the comparison below is once again about cross-talk
        // rather than about the collapse itself.
        classes.emplace_back();
        for(size_t g = 0; g < groups.size(); ++g) classes.back().push_back(g);
    }
    else
    {
        for(size_t g = 0; g < groups.size(); ++g)
        {
            // The model keys an uncollapsed region on the point and the stream
            // count, so that is the key here too: same UE count, same block
            // width, same live streams.
            const Topology& self = groups[g].topology;
            bool placed = false;
            for(std::vector<size_t>& klass : classes)
            {
                const Topology& other = groups[klass.front()].topology;
                if(other.ues == self.ues && other.block() == self.block()
                   && other.streams() == self.streams())
                {
                    klass.push_back(g);
                    placed = true;
                    break;
                }
            }
            if(!placed) classes.push_back({g});
        }
    }

    for(const std::vector<size_t>& klass : classes)
    {
        std::vector<mlBfwGroupInput> inputs;
        std::vector<Group*> targets;
        uint32_t classBatch = 0;
        std::string label;
        for(size_t g : klass)
        {
            Group& group = groups[g];
            if(cuMemsetD8(group.output, 0, group.outputBytes) != CUDA_SUCCESS)
            {
                std::fprintf(stderr, "coefficient clear failed\n");
                return 2;
            }
            inputs.push_back(describeGroup(group));
            targets.push_back(&group);
            classBatch += group.prgs;
            label += (label.empty() ? "" : "+") + group.topology.name();
        }
        if(!solve(inputs, targets, batch, classBatch, groups[klass.front()].topology,
                  /*mixedArm=*/false, label + " alone", nullptr, nullptr, 0, nullptr,
                  /*canvasWidth=*/collapsing ? slotWidth : 0))
        {
            std::fprintf(stderr, "%s alone arm failed\n", label.c_str());
            return 1;
        }
    }

    // Before believing an equality, establish that there was something to
    // compare. Two arms that both produced nothing are bit-identical, and a pack
    // that never launched over a region is exactly the routing bug this gate is
    // for -- so the degenerate case is not hypothetical, it is the failure mode.
    // The coefficient buffer is zeroed before the reference arm, so an unwritten
    // region reads back as zeros in at least one arm.
    bool degenerate = false;
    for(const Group& group : groups)
    {
        const auto nonZero = [](const std::vector<uint8_t>& bytes) {
            return std::any_of(bytes.begin(), bytes.end(), [](uint8_t byte) { return byte != 0; });
        };
        if(!nonZero(group.mixed) || !nonZero(group.alone))
        {
            std::fprintf(stderr, "  %-6s produced an all-zero buffer: nothing packed it\n",
                         group.topology.name().c_str());
            degenerate = true;
        }
    }
    // Distinct groups read disjoint SRS spans, so identical coefficients between
    // two of them would mean the channel is not reaching the solve and a swapped
    // region would compare equal. Only same-width pairs are comparable.
    for(size_t a = 0; a < groups.size() && !degenerate; ++a)
    {
        for(size_t b = a + 1; b < groups.size(); ++b)
        {
            if(groups[a].mixed.size() != groups[b].mixed.size()) continue;
            if(std::memcmp(groups[a].mixed.data(), groups[b].mixed.data(),
                           groups[a].mixed.size())
               == 0)
            {
                std::fprintf(stderr,
                             "  %s and %s got identical coefficients from disjoint SRS "
                             "spans: a swapped region would pass this gate\n",
                             groups[a].topology.name().c_str(),
                             groups[b].topology.name().c_str());
                degenerate = true;
            }
        }
    }
    if(degenerate)
    {
        std::printf("FAIL (gate is degenerate; the comparison below proves nothing)\n");
        return 1;
    }

    bool allEqual = true;
    for(const Group& group : groups)
    {
        const bool equal = group.mixed.size() == group.alone.size()
                           && std::memcmp(group.mixed.data(), group.alone.data(),
                                          group.mixed.size())
                                  == 0;
        size_t firstDiff = group.mixed.size();
        size_t diffBytes = 0;
        for(size_t i = 0; i < std::min(group.mixed.size(), group.alone.size()); ++i)
        {
            if(group.mixed[i] != group.alone[i])
            {
                if(diffBytes == 0) firstDiff = i;
                ++diffBytes;
            }
        }
        std::printf("  %-6s K=%-3d %8zu bytes  %s",
                    group.topology.name().c_str(), group.topology.streams(),
                    group.mixed.size(), equal ? "bit-identical\n" : "DIFFERS");
        if(!equal)
        {
            std::printf(" (%zu bytes, first at %zu)\n", diffBytes, firstDiff);
            allEqual = false;
        }
    }

    // The third arm: what collapsing COSTS in accuracy, as opposed to whether the
    // routing stays faithful under it.
    //
    // Both windows are read element by element, which is only meaningful because
    // the two settings put the same group on sample s. Entries stack in
    // group-arrival order inside a region either way, so collapsing preserves the
    // order exactly when no natural region is INTERLEAVED with another: a mix of
    // A, B, A gives A A B uncollapsed -- the two A groups share a region -- and
    // A B A collapsed, which would compare one group against another. The stride
    // differs between the arms and that is handled per group below; the ORDER has
    // to agree, and it is checked rather than assumed.
    //
    // What legitimately differs is the body: a collapsed region runs the masked
    // variant on every sample and at a larger batch, and both change which kernel
    // forms the body picks. So the expectation is "close", not "equal", and the
    // number is printed so a regression in it is visible. The threshold is loose
    // on purpose -- it is there to catch a collapsed region solving the WRONG
    // problem (a misrouted UE count, a stale stride), which shows up as a
    // divergence of order one rather than of order the FP16 epsilon.
    if(collapseParity && !canvasFits)
    {
        // Nothing to compare: this slot does not fit the pinned canvas, so the
        // arm with the floor raised would run exactly the arm with it at zero.
        std::printf("collapse parity skipped: no canvas holds this slot, so raising the "
                    "floor changes nothing\n");
    }
    else if(collapseParity)
    {
        // The natural key, not the block width: what has to arrive contiguously
        // is each region the UNCOLLAPSED arm opens, which is keyed on the UE
        // count, the block width and the live stream count together.
        const auto sameRegion = [](const Topology& a, const Topology& b) {
            return a.ues == b.ues && a.block() == b.block() && a.streams() == b.streams();
        };
        bool contiguous = true;
        for(size_t a = 0; a + 2 < groups.size() && contiguous; ++a)
        {
            for(size_t b = a + 2; b < groups.size() && contiguous; ++b)
            {
                if(!sameRegion(groups[a].topology, groups[b].topology)) continue;
                for(size_t between = a + 1; between < b && contiguous; ++between)
                    contiguous = sameRegion(groups[a].topology, groups[between].topology);
            }
        }
        if(!contiguous)
        {
            std::printf("collapse parity skipped: the mix interleaves regions, so the two "
                        "settings do not lay the window out the same way\n");
        }
        else
        {
            std::vector<mlBfwGroupInput> inputs;
            std::vector<Group*> targets;
            for(Group& group : groups)
            {
                inputs.push_back(describeGroup(group));
                targets.push_back(&group);
            }
            std::vector<cuComplex> fused, merged, adapted, adaptedMerged;
            setenv("ML_BFW_COLLAPSE_FLOOR", "0", 1);
            bool ok = solve(inputs, targets, batch, batch, mix[0], true, "collapse off",
                            &fused, &adapted);
            setenv("ML_BFW_COLLAPSE_FLOOR", "2", 1);
            // Its own channel readback, because collapsing can widen the bucket a
            // group sits on and the channel is strided by that bucket too. The MI
            // has to be scored against the H the arm actually solved.
            ok = ok
                 && solve(inputs, targets, batch, batch, mix[0], true, "collapse on",
                          &merged, &adaptedMerged, 0, nullptr,
                          /*canvasWidth=*/slotWidth);
            // The sizes may legitimately DIFFER now: a widened bucket means more
            // columns per sample, so the two arms' buffers are different lengths
            // whenever collapsing moved a group to a wider bucket. Each arm is
            // read at its own stride below, so only emptiness is an error.
            if(!ok || fused.empty() || merged.empty())
            {
                std::fprintf(stderr, "collapse parity arm failed\n");
                return 1;
            }
            // Paired per sample: both arms solved the same channel, so the
            // per-sample MI DIFFERENCE is the statistic and the channel's own
            // spread cancels out of it. Scored at the noise the model solves at,
            // because scoring one arm at another operating point would measure
            // the convention rather than the collapse.
            double worstDrop = 0.0;
            bool anyMi = false;
            // Where each arm's window puts this group, in complex elements. NOT
            // the sample index times this group's stride: the model packs each
            // REGION at its own bucket back to back, so a group behind a
            // narrower region starts earlier than its sample index suggests. A
            // 16x2 group behind a 4x2 and an 8x2 region begins at 68 samples of
            // 16 columns, not 68 of 32, and reading it at the latter lands past
            // its weights entirely -- which showed up as an MI of exactly zero,
            // every Cholesky pivot failing on uninitialized memory.
            size_t fusedBase = 0;
            size_t mergedBase = 0;
            for(const Group& group : groups)
            {
                const Topology& topology = group.topology;
                // The two arms stride DIFFERENTLY, and that is the collapse
                // itself: with it off a group sits on its own bucket, with it on
                // it sits on the slot's pinned canvas. A 4x2 group is 16 columns
                // wide in one arm and 32 in the other, so one stride for both
                // would read the merged arm at the wrong offset and report a
                // collapse failure that is a harness bug.
                const int fusedBucket = topology.bucket();
                const int mergedBucket = slotCanvasBucket;
                const size_t fusedStride = static_cast<size_t>(kAntennas) * fusedBucket;
                const size_t mergedStride = static_cast<size_t>(kAntennas) * mergedBucket;
                double sumFused = 0.0, sumMerged = 0.0, worst = 0.0;
                for(uint32_t sample = 0; sample < group.prgs; ++sample)
                {
                    const size_t f = fusedBase + static_cast<size_t>(sample) * fusedStride;
                    const size_t m = mergedBase + static_cast<size_t>(sample) * mergedStride;
                    const double a = blockMi(&adapted[f], &fused[f], fusedBucket,
                                             topology.block(), topology,
                                             kHarnessNoisePower);
                    const double b = blockMi(&adaptedMerged[m], &merged[m], mergedBucket,
                                             slotWidth, topology, kHarnessNoisePower);
                    sumFused += a;
                    sumMerged += b;
                    worst = std::min(worst, b - a);
                }
                const double mean = sumFused / group.prgs;
                const double delta = (sumMerged - sumFused) / group.prgs;
                std::printf("    %-8s MI %8.4f -> %8.4f bits  (%+.3f%%, worst sample "
                            "%+.4f)\n",
                            topology.name().c_str(), mean, sumMerged / group.prgs,
                            mean != 0.0 ? 100.0 * delta / mean : 0.0, worst);
                if(mean > 0.0)
                {
                    anyMi = true;
                    worstDrop = std::min(worstDrop, delta / mean);
                }
                fusedBase += static_cast<size_t>(group.prgs) * fusedStride;
                mergedBase += static_cast<size_t>(group.prgs) * mergedStride;
            }
            // REPORTED, NOT GATED, and the reason is a measurement.
            //
            // Collapsing merges regions, so it necessarily changes the sample
            // count each region is solved at -- and the sample count ALONE moves
            // the result by more than any accuracy gate could allow. Measured on
            // the shipped 16x2 point with one fixed channel,
            // the same leading six samples read out of every dump:
            //
            //   solved in a batch of  6 -> MI 4.409 bits
            //   solved in a batch of 10, 20 or 40 -> 4.280
            //   solved in a batch of 41 or 42 -> 5.801
            //
            // Three answers, 35% apart, from a point this branch does not touch
            // and byte-for-byte reproducible at the committed HEAD. The body picks
            // kernel variants from the batch by design and the solve is
            // ill-conditioned at the former kModelNoisePower = 1e-3, so a reduction-order
            // change is amplified rather than averaged away.
            //
            // A threshold here would therefore be measuring that, not the
            // collapse. What DOES gate the collapse is the pair of arms above,
            // which hold the region's sample count fixed across the comparison and
            // demand bit-identity -- and that is the comparison that caught the
            // real bug this arm was written for, a collapsed region reading its
            // body variant off the canvas point and putting twelve live UEs
            // through the fused sixteen-UE body. With the count matched the same
            // case now reports exactly 0.000%.
            //
            // Only the degenerate outcome fails: an all-zero MI means nothing was
            // scored, which would make the report worthless rather than reassuring.
            if(!anyMi)
            {
                std::printf("  collapse parity    no topology produced a positive MI, so "
                            "there was nothing to score\n");
                allEqual = false;
            }
            else
            {
                std::printf("  collapse parity    worst topology %+.3f%% MI (reported, not "
                            "gated: the batch alone moves this by up to 35%%)\n",
                            100.0 * worstDrop);
            }
        }
    }

    // Where the trade turns over: one masked region on a wide canvas against the
    // several fused regions the natural keying gives. Both arms solve the SAME
    // slot, so the only difference is how bind() grouped it.
    //
    // Interleaved, three passes, and the median of each arm's three medians. The
    // GPU clock cannot be pinned on this machine, so the defence against a ramp
    // is ordering rather than a locked clock: off, on, off, on, off, on.
    if(benchIters > 0)
    {
        std::vector<mlBfwGroupInput> inputs;
        std::vector<Group*> targets;
        for(Group& group : groups)
        {
            inputs.push_back(describeGroup(group));
            targets.push_back(&group);
        }
        std::vector<double> offRuns, onRuns;
        bool timed = true;
        for(int pass = 0; pass < 3 && timed; ++pass)
        {
            double us = 0.0;
            setenv("ML_BFW_COLLAPSE_FLOOR", "0", 1);
            timed = solve(inputs, targets, batch, batch, mix[0], true, "bench off",
                          nullptr, nullptr, benchIters, &us);
            if(timed) offRuns.push_back(us);
            // 1, not 2, so that a SINGLE-topology slot is measured too. That is
            // the case the crossover is read from the wrong side of: a slot of one
            // topology is what the fused graphs exist for, and the number this arm
            // then prints is what it would PAY to ride the canvas instead. At a
            // floor of 2 such a slot declines to fold and the arm times the same
            // thing twice.
            setenv("ML_BFW_COLLAPSE_FLOOR", "1", 1);
            timed = timed
                    && solve(inputs, targets, batch, batch, mix[0], true, "bench on",
                             nullptr, nullptr, benchIters, &us);
            if(timed) onRuns.push_back(us);
        }
        if(!timed)
        {
            std::fprintf(stderr, "the bench arm failed to time the slot\n");
            allEqual = false;
        }
        else
        {
            std::sort(offRuns.begin(), offRuns.end());
            std::sort(onRuns.begin(), onRuns.end());
            const double off = offRuns[offRuns.size() / 2];
            const double on = onRuns[onRuns.size() / 2];
            // How many regions the natural keying produced, which is the axis the
            // crossover is a threshold ON. Counted the same way bind() does.
            int naturalRegions = 0;
            for(size_t i = 0; i < groups.size(); ++i)
            {
                bool seen = false;
                for(size_t j = 0; j < i && !seen; ++j)
                    seen = groups[j].topology.ues == groups[i].topology.ues
                           && groups[j].topology.block() == groups[i].topology.block()
                           && groups[j].topology.streams() == groups[i].topology.streams();
                if(!seen) ++naturalRegions;
            }
            std::printf("  bench %d regions   fused %8.2f us   collapsed %8.2f us   "
                        "%+.1f%%  %s\n",
                        naturalRegions, off, on, 100.0 * (on - off) / off,
                        on < off ? "collapse wins" : "fused wins");
        }
    }

    for(Group& group : groups)
    {
        if(group.output != 0) cuMemFree(group.output);
    }
    cuMemFree(srsDevice);

    std::printf("%s\n", allEqual ? "PASS" : "FAIL");
    return allEqual ? 0 : 1;
}
