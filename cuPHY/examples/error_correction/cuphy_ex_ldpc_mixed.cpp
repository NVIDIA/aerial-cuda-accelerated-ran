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

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <fstream>
#include <map>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "CLI/CLI.hpp"
#include "cuphy.hpp"
#include "error_correction/ldpc2_mixed.hpp"
#include "ldpc/ldpc_api.hpp"
#include "ldpc_decode_test_vec_gen.hpp"
#include "ldpc_mixed_rule_planner.hpp"

cudaError_t ldpc_mixed_parent_function(cudaFunction_t* function);

namespace
{
using clock_type = std::chrono::steady_clock;
static_assert(ldpc2::rule_codewords_per_pair == ldpc2::mixed_codewords_per_pair);

class help_formatter final : public CLI::Formatter
{
    std::string make_option_name(const CLI::Option* option, bool) const override
    {
        return option->get_name(false, true);
    }

    std::string make_option(const CLI::Option* option, bool) const override
    {
        return CLI::Formatter::make_option(option, true);
    }

    std::string make_option_opts(const CLI::Option* option) const override
    {
        std::string text = option->get_option_text();
        if(!option->get_default_str().empty())
        {
            text += " [" + option->get_default_str() + "]";
        }
        return text.empty() ? text : " " + text;
    }

    std::string make_footer(const CLI::App*) const override { return {}; }

    std::string make_help(const CLI::App* app, std::string name, CLI::AppFormatMode mode) const override
    {
        return CLI::Formatter::make_help(app, std::move(name), mode) + "\n" + app->get_footer() + "\n";
    }
};

void check(CUresult result)
{
    if(result != CUDA_SUCCESS)
    {
        const char* message = nullptr;
        cuGetErrorString(result, &message);
        throw std::runtime_error(message ? message : "CUDA driver failure");
    }
}

void check(cuphyStatus_t result)
{
    if(result != CUPHY_STATUS_SUCCESS)
    {
        throw std::runtime_error("cuPHY status " + std::to_string(static_cast<int>(result)));
    }
}

std::vector<int> parse_list(const std::string& value)
{
    std::vector<int> values;
    std::istringstream input(value);
    std::string token;
    while(std::getline(input, token, ','))
    {
        size_t end = 0;
        int number = std::stoi(token, &end);
        if(end != token.size()) { throw std::runtime_error("Invalid integer list"); }
        values.push_back(number);
    }
    if(values.empty()) { throw std::runtime_error("Empty integer list"); }
    return values;
}

std::string list_label(const std::vector<int>& values)
{
    std::string result;
    for(int value : values)
    {
        if(!result.empty()) { result += ';'; }
        result += std::to_string(value);
    }
    return result;
}

struct mixed_bin final
{
    int algo{}, BG{};
    ldpc2::mixed_pz_launch_config bg1{};
    ldpc2::mixed_bg2_launch_config bg2{};
    cuphyLDPCDecodeLaunchConfig_t& launch() { return BG == 2 ? bg2.launch : bg1.launch; }
};

// Legal Z and p range of an ALGO band.
struct algo_band final
{
    int min_z{std::numeric_limits<int>::max()}, max_z{};
    int p_min{std::numeric_limits<int>::max()}, p_max{};
    explicit algo_band(int algo)
    {
        for(const auto& group : ldpc2::rule_groups)
        {
            if(group.algo != algo) continue;
            min_z = std::min(min_z, group.z_lo);
            max_z = std::max(max_z, group.z_hi);
            p_min = std::min(p_min, group.p_lo);
            p_max = std::max(p_max, group.p_hi);
        }
    }
};

int algo_bg(int algo) { return algo == 205 || algo == 212 ? 2 : 1; }

// Distinct values in first-seen order, ';'-separated.
std::string distinct_label(const std::vector<int>& values)
{
    std::vector<int> distinct;
    for(int value : values)
        if(std::find(distinct.begin(), distinct.end(), value) == distinct.end()) distinct.push_back(value);
    return list_label(distinct);
}

struct resources final
{
    resources() = default;
    resources(const resources&) = delete;
    resources& operator=(const resources&) = delete;
    resources(resources&&) = delete;
    resources& operator=(resources&&) = delete;

    CUstream stream{};
    CUevent start{}, stop{};
    CUfunction parent_function{};
    CUdeviceptr parent_token{};
    std::vector<CUdeviceptr> allocations;
    std::vector<CUgraph> graphs;
    std::vector<CUgraphExec> executions;
    ~resources()
    {
        if(stream) { cuStreamSynchronize(stream); }
        for(auto execution : executions) { cuGraphExecDestroy(execution); }
        for(auto graph : graphs) { cuGraphDestroy(graph); }
        for(auto allocation : allocations) { cuMemFree(allocation); }
        if(start) { cuEventDestroy(start); }
        if(stop) { cuEventDestroy(stop); }
        if(stream) { cuStreamDestroy(stream); }
    }
    CUdeviceptr allocate(size_t bytes)
    {
        CUdeviceptr pointer{};
        check(cuMemAlloc(&pointer, bytes));
        allocations.push_back(pointer);
        return pointer;
    }
};

struct transport_block final
{
    std::unique_ptr<ldpc_decode_test_vec_gen> vector;
    CUdeviceptr original{}, mixed{};
    size_t words{};
    std::vector<uint32_t> reference;
};

struct graph_case final
{
    const char* name{};
    CUgraphExec execution{};
    size_t nodes{};
    double setup_us{};
    std::vector<CUgraphNode> kernel_nodes;
    std::vector<CUDA_KERNEL_NODE_PARAMS*> parameters;
    double prepare_us{}, update_us{};
    std::vector<double> gpu_samples, submit_samples;
};

graph_case make_graph(resources& res, const char* name,
                      const std::vector<CUDA_KERNEL_NODE_PARAMS*>& parameters, bool serial)
{
    const auto begin = clock_type::now();
    CUgraph graph{};
    check(cuGraphCreate(&graph, 0));
    res.graphs.push_back(graph);
    // A real kernel parent preserves the parent-to-LDPC relationship used by PUSCH.
    CUDA_KERNEL_NODE_PARAMS parent_params{};
    parent_params.func = res.parent_function;
    parent_params.gridDimX = parent_params.gridDimY = parent_params.gridDimZ = 1;
    parent_params.blockDimX = parent_params.blockDimY = parent_params.blockDimZ = 1;
    void* parent_args[] = {&res.parent_token};
    parent_params.kernelParams = parent_args;
    CUgraphNode parent{};
    check(cuGraphAddKernelNode(&parent, graph, nullptr, 0, &parent_params));
    CUgraphNode previous = parent;
    std::vector<CUgraphNode> nodes;
    for(auto* params : parameters)
    {
        CUgraphNode node{};
        const CUgraphNode dependency = serial ? previous : parent;
        check(cuGraphAddKernelNode(&node, graph, &dependency, 1, params));
        previous = node;
        nodes.push_back(node);
    }
    CUgraphNode root{};
    size_t root_count = 1, node_count{}, edge_count{};
    check(cuGraphGetRootNodes(graph, &root, &root_count));
    check(cuGraphGetNodes(graph, nullptr, &node_count));
    check(cuGraphGetEdges(graph, nullptr, nullptr, nullptr, &edge_count));
    if(root_count != 1 || root != parent || node_count != nodes.size() + 1 || edge_count != nodes.size())
        throw std::runtime_error("Unexpected common-parent graph topology");
    CUgraphExec execution{};
    check(cuGraphInstantiate(&execution, graph, 0));
    res.executions.push_back(execution);
    check(cuGraphUpload(execution, res.stream));
    check(cuStreamSynchronize(res.stream));
    return {.name = name, .execution = execution, .nodes = parameters.size(),
            .setup_us = std::chrono::duration<double, std::micro>(clock_type::now() - begin).count(),
            .kernel_nodes = std::move(nodes), .parameters = parameters,
            .gpu_samples = {}, .submit_samples = {}};
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    return (values[(values.size() - 1) / 2] + values[values.size() / 2]) * 0.5;
}

// Blocks the stream in a host callback until the host opens it, so all launches are queued before the start event.
struct launch_gate final
{
    std::atomic<bool> open{false}, timed_out{false};
    static void CUDA_CB wait(void* data)
    {
        auto* gate = static_cast<launch_gate*>(data);
        const auto limit = clock_type::now() + std::chrono::milliseconds(500);
        while(!gate->open.load(std::memory_order_acquire))
        {
            if(clock_type::now() > limit) { gate->timed_out = true; return; }
        }
    }
};

constexpr uint32_t sentinel = 0x6a5c93e7u;
constexpr size_t guard_words = 8;
}

int main(int argc, char** argv)
{
    try
    {
        int algorithm = 201;
        int iterations = 10, runs = 1, samples = 101;
        float snr = 10.0f;
        bool shared_graph = false, skip_serial = false, mixed_kernel_on_exact = false, hold_launch = false, rule_planner = false;
        int kb_option = 0;
        unsigned long long seed = 0;
        std::string lifting_list = "128", parity_list = "4,8,11", codeword_list = "1", csv_path, mixed_bin_list, mixed_mode = "auto", mixed_order = "given";
        std::string rule_order = "blocks", algo_list, kb_list;
        CLI::App app{"Compare mixed band decoding with exact_parallel and exact_serial on identical inputs.\n"
                     "BG1/BG2, punctured FP16 input, hard output; exact_serial is optional."};
        auto formatter = std::make_shared<help_formatter>();
        formatter->column_width(36);
        formatter->right_column_width(60);
        formatter->description_paragraph_width(96);
        app.formatter(formatter);
        app.add_option("-a,--algo", algorithm, "ALGO 201..205: legal Z=32..384; 211/212: legal Z=2..30.\n"
                       "Explicit exact baseline; no automatic algorithm selection.")
            ->option_text("ID")->capture_default_str()->check(CLI::IsMember({201, 202, 203, 204, 205, 211, 212}));
        auto* algos_option = app.add_option("--algos", algo_list, "ALGO per TB, comma-separated, matching --parities: TBs of several\n"
                                            "ALGOs in one graph. BG follows each ALGO; a bin or exact node holds one ALGO and one Kb.")
            ->option_text("ID_LIST")->excludes(app.get_option("-a"));
        app.add_option("--mixed-bins", mixed_bin_list,
                       "Explicit bin ID per input TB (0-based, contiguous IDs).\n"
                       "Matching p/Z within a bin uses the original kernel; other bins use mixed kernels.\n"
                       "At most 32 TBs and eight distinct Zs per bin; any TB count in total.")
            ->option_text("ID_LIST");
        app.add_flag("--mixed-kernel-on-exact", mixed_kernel_on_exact,
                     "Use the mixed kernel also for bins with one p/Z (A/B against the original kernel).");
        app.add_flag("--rule-planner", rule_planner,
                     "Bins from the measured rule planner (ldpc_mixed_rule_planner.hpp); default TB order descending.\n"
                     "Same bins and TB order as bench_mixed_group.py --plan-json with the rule plan.")
            ->excludes(app.get_option("--mixed-bins"));
        app.add_option("--rule-order", rule_order, "Rule planner bin IDs (node creation order). blocks: heaviest workload first.\n"
                       "z: fill order (group, Kb, part, Z, p). CUDA chooses kernel start order.")
            ->option_text("ORDER")->capture_default_str()->check(CLI::IsMember({"blocks", "z"}))
            ->needs(app.get_option("--rule-planner"));
        app.add_option("--Z", lifting_list, "Legal lifting size for the selected algorithm (see -a): one value for all TBs,\n"
                       "or a comma-separated list matching --parities.")
            ->option_text("Z_OR_LIST")->capture_default_str();
        app.add_option("--parities", parity_list, "Comma-separated parity counts, one per TB in the selected algorithm band;\n"
                       "at most 32 TBs without --mixed-bins. List positions identify the same TB.")
            ->option_text("P_LIST")->capture_default_str();
        app.add_option("--codewords", codeword_list, "Codewords per TB (1..40000): one value for all TBs,\n"
                       "or a comma-separated list matching --parities.")
            ->option_text("N_OR_LIST")->capture_default_str();
        app.add_option("--mixed-mode", mixed_mode, "auto: p for a common Z in each bin, otherwise pz.\n"
                       "p: require one Z per bin. pz: allow up to eight distinct Zs per bin.")
            ->option_text("MODE")->capture_default_str()->check(CLI::IsMember({"auto", "p", "pz"}));
        app.add_option("--mixed-order", mixed_order, "given: retain TB order. descending: sort mixed TBs\n"
                       "by decreasing p*Z; exact baseline order is unchanged.")
            ->option_text("ORDER")->capture_default_str()->check(CLI::IsMember({"given", "descending"}));
        app.add_option("--kb", kb_option, "Information columns Kb of all TBs: BG1 22, BG2 6/8/9/10.\n"
                       "0 uses the 38.212 value for each Z; TBs must share one Kb.")
            ->option_text("KB")->capture_default_str()->check(CLI::IsMember({0, 6, 8, 9, 10, 22}));
        app.add_option("--kbs", kb_list, "Kb per TB with --algos, comma-separated, matching --parities (BG1 22, BG2 6/8/9/10).")
            ->option_text("KB_LIST")->needs(algos_option)->excludes(app.get_option("--kb"));
        app.add_option("--iterations", iterations, "LDPC decoding iterations per codeword (1..32767).")
            ->option_text("N")->capture_default_str()->check(CLI::Range(1, 32767));
        app.add_option("--runs", runs, "Back-to-back graph replays per sample and mode,\n"
                       "averaged. 1 times an isolated launch; replayed\n"
                       "multi-node graphs settle at varying levels.")
            ->option_text("N")->capture_default_str()->check(CLI::PositiveNumber);
        app.add_option("--samples", samples, "Timing samples per mode; mode order is randomized\n"
                       "per sample. Reports median/min/max. Positive integer.")
            ->option_text("N")->capture_default_str()->check(CLI::PositiveNumber);
        app.add_option("--snr", snr, "SNR in dB for generated noisy input LLRs.")
            ->option_text("DB")->capture_default_str();
        app.add_option("--seed", seed, "Random seed for input generation and timing order.")
            ->option_text("N")->capture_default_str();
        app.add_option("--csv", csv_path, "Also write all per-sample results to this CSV file.")
            ->option_text("PATH");
        app.add_flag("--shared-graph", shared_graph,
                     "Time exact_parallel and mixed using one reusable executable graph.\n"
                     "Controls instance variation; includes disabled-slot costs and changes timing topology.");
        app.add_flag("--hold-launch", hold_launch, "Hold the stream until the launch of a sample is queued (requires --runs 1).\n"
                     "gpu_us then excludes host submission (cuGraphLaunch); submit_us still reports it.");
        app.add_flag("--skip-serial", skip_serial, "Do not build or time exact_serial; exact_parallel remains the baseline.");
        app.footer("Defaults appear in brackets. TB = transport block; CW = codeword.\n"
                   "List example: --parities 4,8 --codewords 250 means two TBs and 500 CW total.\n\n"
                   "Examples:\n"
                   "  Mix p at a common Z (500 CW total):\n"
                   "    cuphy_ex_ldpc_mixed --Z 384 --parities 4,8 --codewords 250 \\\n"
                   "      --mixed-mode p --mixed-order descending\n\n"
                   "  Mix p and Z (24 CW total), with repeated samples and CSV output:\n"
                   "    cuphy_ex_ldpc_mixed --Z 104,112,128 --parities 4,8,11 --codewords 8 \\\n"
                   "      --mixed-mode pz --runs 1000 --samples 8 --csv mixed-pz.csv\n\n"
                   "  Two bins, each mixing p at its own Z:\n"
                   "    cuphy_ex_ldpc_mixed --Z 128,128,384,384 --parities 4,8,4,8 \\\n"
                   "      --codewords 64 --mixed-bins 0,0,1,1\n\n"
                   "  Mix small Z values with the BG1 small-Z decoder (use -a 212 for BG2):\n"
                   "    cuphy_ex_ldpc_mixed -a 211 --Z 16,24 --parities 4,8 --codewords 64\n\n"
                   "  Two ALGOs in one graph, bins from the rule planner:\n"
                   "    cuphy_ex_ldpc_mixed --algos 201,201,205,205 --kbs 22,22,10,10 --Z 64,128,64,128 \\\n"
                   "      --parities 4,8,4,8 --codewords 4 --rule-planner");
        CLI11_PARSE(app, argc, argv);
        if(hold_launch && runs != 1) { throw std::runtime_error("--hold-launch requires --runs 1"); }
        const bool partitioned = rule_planner || !mixed_bin_list.empty();
        if(mixed_kernel_on_exact && mixed_bin_list.empty() && !rule_planner)
            throw std::runtime_error("--mixed-kernel-on-exact requires --mixed-bins or --rule-planner");
        if(rule_planner && app.get_option("--mixed-order")->count() == 0) mixed_order = "descending";
        const bool multi_algo = algos_option->count() != 0;
        const auto parities = parse_list(parity_list);
        auto counts = parse_list(codeword_list);
        auto liftings = parse_list(lifting_list);
        auto algos = multi_algo ? parse_list(algo_list) : std::vector<int>{algorithm};
        auto kbs = kb_list.empty() ? std::vector<int>{kb_option} : parse_list(kb_list);
        if(counts.size() == 1) { counts.resize(parities.size(), counts.front()); }
        if(liftings.size() == 1) { liftings.resize(parities.size(), liftings.front()); }
        if(algos.size() == 1) { algos.resize(parities.size(), algos.front()); }
        if(kbs.size() == 1) { kbs.resize(parities.size(), kbs.front()); }
        if(counts.size() != parities.size() || liftings.size() != parities.size())
        {
            throw std::runtime_error("Provide matching Z/parity/codeword lists");
        }
        if(algos.size() != parities.size() || kbs.size() != parities.size())
            throw std::runtime_error("Provide --algos and --kbs lists matching --parities");
        std::vector<int> bgs(parities.size()), modulations(parities.size());
        for(size_t i = 0; i < parities.size(); ++i)
        {
            const int algo = algos[i], BG = algo_bg(algo);
            bgs[i] = BG;
            modulations[i] = algo >= 211 ? CUPHY_QAM_2 : CUPHY_QAM_4;
            const algo_band band(algo);
            if(band.max_z == 0)
                throw std::runtime_error("Unsupported ALGO " + std::to_string(algo) + " in --algos");
            if(kbs[i] && (BG == 1) != (kbs[i] == 22)) { throw std::runtime_error("Require --kb 22 for BG1 and 6, 8, 9 or 10 for BG2"); }
            if(kbs[i] != 0 && kbs[i] != 6 && kbs[i] != 8 && kbs[i] != 9 && kbs[i] != 10 && kbs[i] != 22)
                throw std::runtime_error("Kb must be 0, 6, 8, 9, 10 or 22");
            const int min_z = band.min_z, max_z = band.max_z;
            if(parities[i] < band.p_min || parities[i] > band.p_max || counts[i] <= 0 || counts[i] > 40000)
            {
                throw std::runtime_error("Require p in the selected algorithm band and 1..40000 codewords per TB");
            }
            if(ldpc2::mixed_rule_planner::group_of({liftings[i], parities[i], BG, kbs[i], counts[i]}, algo) == ldpc2::rule_no_group)
            {
                std::string message = "Unsupported Z=" + std::to_string(liftings[i]) + " for TB " +
                                      std::to_string(i + 1) + " with ALGO " + std::to_string(algo) +
                                      " (legal lifting sizes in " + std::to_string(min_z) + ".." +
                                      std::to_string(max_z) + ").";
                if(liftings[i] >= 2 && liftings[i] < 32 && min_z == 32)
                    message += "\nFor legal Z<32, select -a " + std::to_string(BG == 1 ? 211 : 212) +
                               " (BG" + std::to_string(BG) + "); its parity-band limits also apply.";
                if(liftings[i] >= 32 && liftings[i] <= 384 && min_z < 32)
                    message += BG == 1 ? "\nFor legal Z>=32, select ALGO 201..204 according to parity count."
                                       : "\nFor legal Z>=32, select -a 205 (BG2).";
                message += "\nValid Z values for ALGO " + std::to_string(algo) + ":";
                int valid_count = 0;
                for(int z = min_z; z <= max_z; ++z)
                {
                    if(ldpc2::mixed_rule_planner::legal_lifting(z))
                    {
                        if(valid_count) { message += ','; }
                        message += valid_count % 10 == 0 ? "\n  " : " ";
                        message += std::to_string(z);
                        ++valid_count;
                    }
                }
                throw std::runtime_error(message);
            }
        }
        auto bin_ids = mixed_bin_list.empty() ? std::vector<int>(parities.size(), 0) : parse_list(mixed_bin_list);
        if(bin_ids.size() != parities.size() ||
           std::any_of(bin_ids.begin(), bin_ids.end(), [&](int bin) { return bin < 0 || static_cast<size_t>(bin) >= parities.size(); }))
            throw std::runtime_error("Provide one valid bin ID per TB");
        size_t num_bins = static_cast<size_t>(*std::max_element(bin_ids.begin(), bin_ids.end()) + 1);
        std::vector<int> bin_sizes(num_bins);
        for(int bin : bin_ids) ++bin_sizes[static_cast<size_t>(bin)];
        if(std::find(bin_sizes.begin(), bin_sizes.end(), 0) != bin_sizes.end())
            throw std::runtime_error("Bin IDs must be contiguous and every bin must be populated");
        const bool common_z = std::all_of(liftings.begin(), liftings.end(), [&](int z) { return z == liftings.front(); });
        if(mixed_mode == "p" && !common_z && !partitioned) { throw std::runtime_error("Mixed-p requires one common Z"); }
        const char* mixed_kind = partitioned ? "bins" : (mixed_mode == "pz" || !common_z ? "pz" : "p");

        check(cuInit(0));
        CUdevice device{};
        check(cuDeviceGet(&device, 0));
        check(cuDevicePrimaryCtxSetFlags(device, CU_CTX_SCHED_SPIN));
        cuphy::context context;
        cuphy::rng random(seed);
        cuphy::LDPC_decoder decoder(context);
        std::vector<transport_block> blocks(parities.size());
        for(size_t i = 0; i < blocks.size(); ++i)
        {
            test_vec_gen_params params(CUPHY_R_16F, bgs[i], liftings[i], parities[i], counts[i], -1, 0.0f, -1,
                                       modulations[i], snr, true, CUPHY_LDPC_CRC_NONE);
            params.Kb = kbs[i];
            blocks[i].vector = std::make_unique<ldpc_decode_test_vec_gen>(context, random, params);
            blocks[i].vector->generate();
        }

        for(size_t i = 0; i < blocks.size(); ++i) kbs[i] = blocks[i].vector->config().Kb;
        if(!multi_algo && std::any_of(kbs.begin(), kbs.end(), [&](int kb) { return kb != kbs.front(); }))
            throw std::runtime_error("TBs have different Kb (BG2 Kb depends on Z <= 64); select one with --kb");
        double planner_us = 0.0;
        if(rule_planner)
        {
            std::vector<ldpc2::rule_tb> input(blocks.size());
            for(size_t i = 0; i < blocks.size(); ++i) input[i] = {liftings[i], parities[i], bgs[i], kbs[i], counts[i]};
            ldpc2::mixed_rule_planner rules;
            const auto order = rule_order == "z" ? ldpc2::rule_order::z : ldpc2::rule_order::blocks;
            const auto result = rules.plan(input.data(), static_cast<int>(input.size()), order);
            if(!result) throw std::runtime_error("Invalid rule planner input");
            for(size_t i = 0; i < input.size(); ++i)
                if(rules.bin_algo(rules.bins()[i]) != algos[i]) throw std::runtime_error("Rule planner: TB outside the ALGO band");
            num_bins = static_cast<size_t>(*result);
            std::copy(rules.bins().begin(), rules.bins().end(), bin_ids.begin());
            std::vector<double> timings;
            int checksum = 0;
            for(int sample = 0; sample < 7; ++sample)
            {
                const auto begin = clock_type::now();
                for(int trial = 0; trial < 1000; ++trial)
                {
                    input[0].codewords = std::max(1, counts[0] - trial % 2);
                    const auto next = rules.plan(input.data(), static_cast<int>(input.size()), order);
                    if(!next) throw std::runtime_error("Invalid rule planner timing input");
                    checksum += *next;
                }
                timings.push_back(std::chrono::duration<double, std::micro>(clock_type::now() - begin).count() / 1000.0);
            }
            if(checksum == 0) throw std::runtime_error("Empty rule planner timing result");
            planner_us = median(timings);
            std::printf("Rule planner: %zu TBs -> %zu bins | order %s | %.3f us/call | bins %s\n",
                        blocks.size(), num_bins, rule_order.c_str(), planner_us, list_label(bin_ids).c_str());
        }
        using exact_key = std::array<int, 4>; // ALGO, Kb, Z, p
        std::vector<exact_key> keys; // exact_parallel nodes: at most 32 TBs per key and node, first-seen order
        std::vector<int> key_sizes, key_of(parities.size());
        for(size_t i = 0; i < parities.size(); ++i)
        {
            const exact_key key{algos[i], kbs[i], liftings[i], parities[i]};
            size_t node = 0;
            for(; node < keys.size(); ++node)
            {
                if(keys[node] == key && key_sizes[node] < CUPHY_LDPC_DECODE_DESC_MAX_TB) { break; }
            }
            if(node == keys.size()) { keys.push_back(key); key_sizes.push_back(0); }
            key_of[i] = static_cast<int>(node);
            ++key_sizes[node];
        }
        std::vector<mixed_bin> bins(num_bins);
        std::vector<int> bin_kbs(num_bins);
        for(size_t tb = 0; tb < bin_ids.size(); ++tb)
        {
            auto& bin = bins[static_cast<size_t>(bin_ids[tb])];
            auto& kb = bin_kbs[static_cast<size_t>(bin_ids[tb])];
            if(bin.algo == 0) { bin.algo = algos[tb]; bin.BG = bgs[tb]; kb = kbs[tb]; }
            if(bin.algo != algos[tb] || kb != kbs[tb])
                throw std::runtime_error("Bin " + std::to_string(bin_ids[tb]) + " mixes ALGOs or Kb values");
        }
        for(size_t bin = 0; bin < num_bins; ++bin)
        {
            const auto size = std::count(bin_ids.begin(), bin_ids.end(), static_cast<int>(bin));
            if(size > CUPHY_LDPC_DECODE_DESC_MAX_TB)
                throw std::runtime_error("Bin " + std::to_string(bin) + " has " + std::to_string(size) +
                                         " TBs; a bin holds at most 32 TBs, split it with --mixed-bins");
            int distinct[ldpc2::mixed_lifting_capacity]{}, amount = 0;
            for(size_t tb = 0; tb < bin_ids.size(); ++tb)
            {
                if(static_cast<size_t>(bin_ids[tb]) != bin ||
                   std::find(distinct, distinct + amount, liftings[tb]) != distinct + amount) continue;
                if(amount == ldpc2::mixed_lifting_capacity)
                    throw std::runtime_error("Bin " + std::to_string(bin) + " exceeds " +
                        std::to_string(ldpc2::mixed_lifting_capacity) + " distinct Z values; split it with --mixed-bins");
                distinct[amount++] = liftings[tb];
            }
        }
        resources res;
        cudaFunction_t parent_function{};
        if(ldpc_mixed_parent_function(&parent_function) != cudaSuccess)
            throw std::runtime_error("Failed to resolve the common parent kernel");
        res.parent_function = parent_function;
        res.parent_token = res.allocate(sizeof(unsigned));
        check(cuMemsetD32(res.parent_token, 0, 1));
        check(cuStreamCreate(&res.stream, CU_STREAM_NON_BLOCKING));
        CUstreamAttrValue sync_policy{};
        sync_policy.syncPolicy = CU_SYNC_POLICY_SPIN;
        check(cuStreamSetAttribute(res.stream, CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY,
                                  &sync_policy));
        check(cuEventCreate(&res.start, 0));
        check(cuEventCreate(&res.stop, 0));
        for(size_t i = 0; i < blocks.size(); ++i)
        {
            auto& block = blocks[i];
            const int stride_words = (kbs[i] * liftings[i] + 31) / 32;
            block.words = static_cast<size_t>(stride_words) * static_cast<size_t>(counts[i]);
            block.original = res.allocate((block.words + guard_words) * sizeof(uint32_t));
            block.mixed = res.allocate((block.words + guard_words) * sizeof(uint32_t));
            check(cuMemsetD32(block.original, sentinel, block.words + guard_words));
            check(cuMemsetD32(block.mixed, sentinel, block.words + guard_words));
        }

        const auto prepare_bin = [&](mixed_bin& bin)
        {
            auto& launch = bin.launch();
            auto& desc = launch.decode_desc;
            bool one_z = true, one_config = true;
            for(int tb = 1; tb < desc.num_tbs; ++tb)
            {
                one_z &= desc.tb_config[tb].Z == desc.tb_config[0].Z;
                one_config &= desc.tb_config[tb].Z == desc.tb_config[0].Z &&
                              desc.tb_config[tb].num_parity_nodes == desc.tb_config[0].num_parity_nodes;
            }
            if(partitioned && one_config && !mixed_kernel_on_exact)
            {
                desc.config.Z = static_cast<int16_t>(desc.tb_config[0].Z);
                desc.config.num_parity_nodes = static_cast<int16_t>(desc.tb_config[0].num_parity_nodes);
                return cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(decoder.handle(), &launch);
            }
            if(mixed_mode == "p" && !one_z) throw std::runtime_error("Mixed-p requires one Z per bin");
            const bool pz = mixed_mode == "pz" || !one_z;
            if(bin.algo == 211) return ldpc2::prepare_bg1_algo211_mixed_launch(decoder.handle(), bin.bg1, pz);
            if(bin.algo == 212) return ldpc2::prepare_bg2_algo212_mixed_launch(decoder.handle(), bin.bg2, pz);
            if(bin.algo == 205) return ldpc2::prepare_bg2_algo205_mixed_launch(decoder.handle(), bin.bg2, pz);
            if(bin.algo == 204) return ldpc2::prepare_bg1_algo204_mixed_launch(decoder.handle(), bin.bg1, pz);
            if(bin.algo == 203) return ldpc2::prepare_bg1_algo203_mixed_launch(decoder.handle(), bin.bg1, pz);
            if(bin.algo == 202) return ldpc2::prepare_bg1_algo202_mixed_launch(decoder.handle(), bin.bg1, pz);
            return pz ? ldpc2::prepare_bg1_mixed_pz_launch(decoder.handle(), bin.bg1)
                      : ldpc2::prepare_bg1_mixed_p_launch(decoder.handle(), launch);
        };
        const auto prepare_mixed = [&]()
        {
            for(auto& bin : bins) check(prepare_bin(bin));
        };
        const auto base_config = [&](int algo, int kb)
        {
            return cuphy::LDPC_decode_config(CUPHY_R_16F, 4, static_cast<int16_t>(liftings.front()), static_cast<int16_t>(iterations), 32.0f,
                                             static_cast<int16_t>(kb), 0.8125f, 0, static_cast<int16_t>(algo_bg(algo)), static_cast<int16_t>(algo));
        };
        // Per-TB entries in input order; each node copies at most 32 of them.
        std::vector<cuphyTransportBlockLLRDesc_t> llr_inputs(blocks.size());
        std::vector<cuphyTransportBlockDataDesc_t> tb_outputs(blocks.size());
        std::vector<cuphyLDPCDecodeTBConfigDesc_t> tb_configs(blocks.size());
        std::vector<cuphyLDPCDecodeLaunchConfig_t> exact(keys.size());
        for(size_t i = 0; i < blocks.size(); ++i)
        {
            auto& block = blocks[i];
            llr_inputs[i].addr = block.vector->LLR_addr();
            llr_inputs[i].stride_elements = block.vector->LLR_desc().get_stride(1);
            llr_inputs[i].num_codewords = counts[i];
            tb_outputs[i].addr = reinterpret_cast<uint32_t*>(block.mixed);
            tb_outputs[i].stride_words = (kbs[i] * liftings[i] + 31) / 32;
            tb_outputs[i].num_codewords = counts[i];
            tb_configs[i] = {.num_parity_nodes = static_cast<uint16_t>(parities[i]),
                             .Z = static_cast<uint16_t>(liftings[i])};
            auto& original = exact[static_cast<size_t>(key_of[i])].decode_desc;
            if(original.num_tbs == 0)
            {
                original.config = base_config(algos[i], kbs[i]);
                original.config.num_parity_nodes = static_cast<int16_t>(parities[i]);
                original.config.Z = static_cast<int16_t>(liftings[i]);
            }
            const int tb = original.num_tbs++;
            original.tb_config[tb] = tb_configs[i];
            original.llr_input[tb] = llr_inputs[i];
            original.tb_output[tb] = tb_outputs[i];
            original.tb_output[tb].addr = reinterpret_cast<uint32_t*>(block.original);
        }
        std::vector<size_t> permutation(blocks.size());
        std::iota(permutation.begin(), permutation.end(), size_t{0});
        // bench_mixed_group.py lists the TBs of a plan in (Z, p) order.
        if(rule_planner)
            std::stable_sort(permutation.begin(), permutation.end(), [&](size_t a, size_t b)
            {
                return std::pair{liftings[a], parities[a]} < std::pair{liftings[b], parities[b]};
            });
        if(mixed_order == "descending")
        {
            std::stable_sort(permutation.begin(), permutation.end(), [&](size_t a, size_t b)
            {
                return parities[a] * liftings[a] > parities[b] * liftings[b];
            });
        }
        for(size_t bin = 0; bin < num_bins; ++bin)
        {
            bins[bin].launch().decode_desc = {};
            bins[bin].launch().decode_desc.config = base_config(bins[bin].algo, bin_kbs[bin]);
        }
        for(const size_t source : permutation)
        {
            auto& desc = bins[static_cast<size_t>(bin_ids[source])].launch().decode_desc;
            const int dst = desc.num_tbs++;
            desc.tb_config[dst] = tb_configs[source];
            desc.llr_input[dst] = llr_inputs[source];
            desc.tb_output[dst] = tb_outputs[source];
        }
        prepare_mixed();
        std::vector<CUDA_KERNEL_NODE_PARAMS*> exact_parameters;
        for(auto& launch : exact)
        {
            check(cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(decoder.handle(), &launch));
            exact_parameters.push_back(&launch.kernel_node_params_driver);
        }
        std::vector<graph_case> cases;
        if(!skip_serial) cases.push_back(make_graph(res, "exact_serial", exact_parameters, true));
        cases.push_back(make_graph(res, "exact_parallel", exact_parameters, false));
        std::vector<CUDA_KERNEL_NODE_PARAMS*> mixed_parameters;
        std::vector<cuphyLDPCDecodeDesc_t> mixed_descs;
        for(auto& bin : bins)
        {
            mixed_parameters.push_back(&bin.launch().kernel_node_params_driver);
            mixed_descs.push_back(bin.launch().decode_desc);
        }
        cases.push_back(make_graph(res, "mixed", mixed_parameters, false));
        std::vector<cuphyLDPCDecodeDesc_t> original_descs;
        for(const auto& launch : exact) { original_descs.push_back(launch.decode_desc); }
        for(auto& candidate : cases)
        {
            std::vector<double> preparation, updates;
            for(int trial = 0; trial < 64; ++trial)
            {
                const auto begin = clock_type::now();
                const auto apply_shape = [trial](cuphyLDPCDecodeDesc_t& desc, const cuphyLDPCDecodeDesc_t& base)
                {
                    for(int tb = 0; tb < desc.num_tbs; ++tb)
                    {
                        const int count = base.llr_input[tb].num_codewords;
                        const int actual = trial % 2 ? std::max(1, count - 1) : count;
                        desc.llr_input[tb].num_codewords = actual;
                        desc.tb_output[tb].num_codewords = actual;
                    }
                };
                if(std::string_view(candidate.name) == "mixed")
                {
                    for(size_t i = 0; i < bins.size(); ++i)
                        apply_shape(bins[i].launch().decode_desc, mixed_descs[i]);
                    prepare_mixed();
                }
                else
                {
                    for(size_t i = 0; i < exact.size(); ++i)
                    {
                        apply_shape(exact[i].decode_desc, original_descs[i]);
                        check(cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(decoder.handle(), &exact[i]));
                    }
                }
                const auto prepared = clock_type::now();
                for(size_t i = 0; i < candidate.kernel_nodes.size(); ++i)
                {
                    check(cuGraphExecKernelNodeSetParams(candidate.execution, candidate.kernel_nodes[i], candidate.parameters[i]));
                }
                const auto updated = clock_type::now();
                if(trial >= 8)
                {
                    preparation.push_back(std::chrono::duration<double, std::micro>(prepared - begin).count());
                    updates.push_back(std::chrono::duration<double, std::micro>(updated - prepared).count());
                }
            }
            candidate.prepare_us = median(preparation);
            candidate.update_us = median(updates);
            for(size_t i = 0; i < bins.size(); ++i) bins[i].launch().decode_desc = mixed_descs[i];
            prepare_mixed();
            for(size_t i = 0; i < exact.size(); ++i)
            {
                exact[i].decode_desc = original_descs[i];
                check(cuphyErrorCorrectionLDPCDecodeGetLaunchDescriptor(decoder.handle(), &exact[i]));
            }
            for(size_t i = 0; i < candidate.kernel_nodes.size(); ++i)
            {
                check(cuGraphExecKernelNodeSetParams(candidate.execution, candidate.kernel_nodes[i], candidate.parameters[i]));
            }
        }
        check(cuCtxSynchronize());
        for(const auto& candidate : cases)
        {
            for(int warmup = 0; warmup < 20; ++warmup)
            {
                check(cuGraphLaunch(candidate.execution, res.stream));
            }
        }
        check(cuStreamSynchronize(res.stream));

        unsigned parent_token{};
        check(cuMemcpyDtoH(&parent_token, res.parent_token, sizeof(parent_token)));
        if(parent_token != 1) throw std::runtime_error("Common parent kernel did not execute");

        uint64_t mismatch_bits = 0, reference_errors = 0;
        std::map<int, std::array<uint64_t, 3>> per_algo; // ALGO: differing bits, reference CW errors, CWs
        for(size_t i = 0; i < blocks.size(); ++i)
        {
            const uint64_t bits_before = mismatch_bits, errors_before = reference_errors;
            auto& block = blocks[i];
            const int Z = liftings[i];
            const int Kb = kbs[i];
            const int stride_words = (Kb * Z + 31) / 32;
            block.reference.resize(block.words + guard_words);
            std::vector<uint32_t> actual(block.words + guard_words);
            check(cuMemcpyDtoH(block.reference.data(), block.original, block.reference.size() * sizeof(uint32_t)));
            check(cuMemcpyDtoH(actual.data(), block.mixed, actual.size() * sizeof(uint32_t)));
            std::vector<uint32_t> truth(static_cast<size_t>(stride_words));
            check(cuMemcpyDtoH(truth.data(), reinterpret_cast<CUdeviceptr>(block.vector->src_bits().addr()), truth.size() * sizeof(uint32_t)));
            for(int cw = 0; cw < counts[i]; ++cw)
            {
                bool error = false;
                for(int word = 0; word < stride_words; ++word)
                {
                    const size_t offset = static_cast<size_t>(cw) * static_cast<size_t>(stride_words) + static_cast<size_t>(word);
                    const int remainder = (Kb * Z) & 31;
                    const uint32_t mask = word == stride_words - 1 && remainder ? (1u << remainder) - 1u : ~0u;
                    mismatch_bits += static_cast<uint64_t>(std::popcount((actual[offset] ^ block.reference[offset]) & mask));
                    error |= ((truth[static_cast<size_t>(word)] ^ block.reference[offset]) & mask) != 0;
                }
                reference_errors += error ? 1u : 0u;
            }
            auto& tally = per_algo[algos[i]];
            tally[0] += mismatch_bits - bits_before;
            tally[1] += reference_errors - errors_before;
            tally[2] += static_cast<uint64_t>(counts[i]);
            for(size_t word = block.words; word < block.words + guard_words; ++word)
            {
                if(actual[word] != sentinel || block.reference[word] != sentinel)
                {
                    throw std::runtime_error("Output guard overwritten");
                }
            }
        }
        const auto print_per_algo = [&]()
        {
            if(!multi_algo) return;
            for(const auto& [algo, tally] : per_algo)
                std::printf("Validation ALGO %d: %llu differing bits | %llu/%llu reference CW errors\n", algo,
                            static_cast<unsigned long long>(tally[0]), static_cast<unsigned long long>(tally[1]),
                            static_cast<unsigned long long>(tally[2]));
        };
        if(mismatch_bits) { print_per_algo(); throw std::runtime_error("Mixed output differs from exact selected algorithm"); }

        int registers = 0, occupancy = 0;
        unsigned ctas = 0, shared_bytes = 0;
        for(auto& bin : bins)
        {
            int regs{}, resident{};
            const auto& params = bin.launch().kernel_node_params_driver;
            check(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, params.func));
            check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&resident, params.func,
                                                             static_cast<int>(params.blockDimX), params.sharedMemBytes));
            registers = std::max(registers, regs);
            occupancy = occupancy ? std::min(occupancy, resident) : resident;
            ctas += params.gridDimX;
            shared_bytes = std::max(shared_bytes, params.sharedMemBytes);
            if(partitioned)
                std::printf("Bin %zu: %d TBs | %u CTAs | %d registers | %u shared bytes | %d resident CTAs/SM\n",
                            static_cast<size_t>(&bin - bins.data()), bin.launch().decode_desc.num_tbs,
                            params.gridDimX, regs, params.sharedMemBytes, resident);
        }
        std::ofstream file;
        if(!csv_path.empty())
        {
            file.open(csv_path);
            if(!file.is_open()) { throw std::runtime_error("Cannot open CSV output"); }
            file << "Z,parities,codewords,iterations,snr,seed,mixed_kind,mixed_order,mode,sample,nodes,mixed_ctas,mixed_regs,mixed_smem,mixed_residency,gpu_us,submit_us,graph_create_us,prepare_us,graph_update_us,mismatch_bits,reference_block_errors,algo,BG,Kb,modulation_bits,mixed_bins,planner_us,shared_graph,mixed_kernel_on_exact,hold_launch\n";
        }
        for(auto& candidate : cases)
        {
            candidate.gpu_samples.reserve(static_cast<size_t>(samples));
            candidate.submit_samples.reserve(static_cast<size_t>(samples));
        }
        graph_case replay;
        if(shared_graph)
        {
            const auto largest = std::max_element(cases.begin(), cases.end(),
                [](const auto& a, const auto& b) { return a.nodes < b.nodes; });
            replay = make_graph(res, "shared_replay", largest->parameters, false);
            check(cuCtxSynchronize());
        }
        const auto validate_replay = [&](bool mixed_output)
        {
            for(size_t tb = 0; tb < blocks.size(); ++tb)
            {
                const auto& block = blocks[tb];
                std::vector<uint32_t> actual(block.words + guard_words);
                check(cuMemcpyDtoH(actual.data(), mixed_output ? block.mixed : block.original,
                                  actual.size() * sizeof(uint32_t)));
                const size_t stride = static_cast<size_t>((kbs[tb] * liftings[tb] + 31) / 32);
                const int remainder = (kbs[tb] * liftings[tb]) & 31;
                for(size_t word = 0; word < actual.size(); ++word)
                {
                    const uint32_t mask = word < block.words && word % stride == stride - 1 && remainder
                        ? (1u << remainder) - 1u : ~0u;
                    if(((actual[word] ^ block.reference[word]) & mask) != 0)
                        throw std::runtime_error("Shared replay output or guard differs from exact reference");
                }
            }
        };
        std::vector<size_t> order(cases.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::mt19937 ordering(static_cast<uint32_t>(seed));
        const auto p_label = list_label(parities), cw_label = list_label(counts);
        // CSV algo, BG, Kb and modulation: the common value, 0 if the TBs differ.
        const auto uniform = [](const std::vector<int>& values)
        {
            return std::all_of(values.begin(), values.end(), [&](int value) { return value == values.front(); }) ? values.front() : 0;
        };
        const auto z_label = common_z ? std::to_string(liftings.front()) : list_label(liftings);
        for(int sample = 0; sample < samples; ++sample)
        {
            std::shuffle(order.begin(), order.end(), ordering);
            for(size_t index : order)
            {
                auto& candidate = cases[index];
                CUgraphExec timing_execution = candidate.execution;
                if(shared_graph)
                {
                    const bool mixed_output = std::string_view(candidate.name) == "mixed";
                    for(const auto& block : blocks)
                        check(cuMemsetD32Async(mixed_output ? block.mixed : block.original, sentinel,
                                               block.words + guard_words, res.stream));
                    if(std::string_view(candidate.name) != "exact_serial")
                    {
                        for(size_t node = 0; node < replay.kernel_nodes.size(); ++node)
                        {
                            if(node < candidate.parameters.size())
                                check(cuGraphExecKernelNodeSetParams(replay.execution, replay.kernel_nodes[node], candidate.parameters[node]));
                            check(cuGraphNodeSetEnabled(replay.execution, replay.kernel_nodes[node],
                                                       node < candidate.parameters.size() ? 1u : 0u));
                        }
                        timing_execution = replay.execution;
                    }
                    for(int warmup = 0; warmup < 20; ++warmup) check(cuGraphLaunch(timing_execution, res.stream));
                    check(cuStreamSynchronize(res.stream));
                }
                launch_gate gate;
                clock_type::duration elapsed{};
                try
                {
                    // CUDA-DET-1.11: host callback retained to exclude host submission from this benchmark's GPU timing.
                    if(hold_launch) check(cuLaunchHostFunc(res.stream, launch_gate::wait, &gate));
                    check(cuEventRecord(res.start, res.stream));
                    const auto begin = clock_type::now();
                    for(int run = 0; run < runs; ++run) { check(cuGraphLaunch(timing_execution, res.stream)); }
                    elapsed = clock_type::now() - begin;
                    check(cuEventRecord(res.stop, res.stream));
                    gate.open.store(true, std::memory_order_release);
                    check(cuEventSynchronize(res.stop));
                }
                catch(...)
                {
                    if(hold_launch)
                    {
                        gate.open.store(true, std::memory_order_release);
                        cuStreamSynchronize(res.stream);
                    }
                    throw;
                }
                if(gate.timed_out) throw std::runtime_error("--hold-launch: submission waited for the GPU");
                float milliseconds{};
                check(cuEventElapsedTime(&milliseconds, res.start, res.stop));
                if(shared_graph) validate_replay(std::string_view(candidate.name) == "mixed");
                const double gpu_us = static_cast<double>(milliseconds) * 1000.0 / runs;
                const double submit_us = std::chrono::duration<double, std::micro>(elapsed).count() / runs;
                candidate.gpu_samples.push_back(gpu_us);
                candidate.submit_samples.push_back(submit_us);
                if(file.is_open())
                {
                    file << fmt::format("{},{},{},{},{:.3f},{},{},{},{},{},{},{},{},{},{},{:.6f},{:.6f},{:.3f},{:.3f},{:.3f},{},{},{},{},{},{},{},{:.3f},{},{},{}\n",
                        z_label.c_str(), p_label.c_str(), cw_label.c_str(), iterations, static_cast<double>(snr), seed,
                        mixed_kind,
                        mixed_order.c_str(), candidate.name, sample, candidate.nodes, ctas, registers, shared_bytes,
                        occupancy, gpu_us, submit_us, candidate.setup_us, candidate.prepare_us, candidate.update_us,
                        static_cast<unsigned long long>(mismatch_bits), static_cast<unsigned long long>(reference_errors), uniform(algos), uniform(bgs), uniform(kbs), uniform(modulations), list_label(bin_ids).c_str(),
                        planner_us, shared_graph ? 1 : 0,
                        mixed_kernel_on_exact ? 1 : 0, hold_launch ? 1 : 0);
                    file.flush();
                }
            }
        }
        const auto total_cw = std::accumulate(counts.begin(), counts.end(), uint64_t{0});
        std::printf("\nALGO %s | BG%s | Kb=%s | Qm=%s | FP16 | hard output | mixed mode: %s | order: %s\n",
                    distinct_label(algos).c_str(), distinct_label(bgs).c_str(), distinct_label(kbs).c_str(),
                    distinct_label(modulations).c_str(), mixed_kind, mixed_order.c_str());
        std::printf("Iterations: %d | SNR: %.3f dB | seed: %llu | TBs: %zu | total CWs: %llu\n\n",
                    iterations, static_cast<double>(snr), seed, counts.size(), static_cast<unsigned long long>(total_cw));
        std::printf("Selected mixed bins (input TB order, 0-based IDs):\n  --mixed-bins ");
        for(size_t tb = 0; tb < bin_ids.size(); ++tb)
        {
            std::printf("%s%d", tb == 0 ? "" : ",", bin_ids[tb]);
        }
        std::printf("\n\nInput TBs (before mixed ordering):\n%6s %6s %6s %10s %6s\n", "TB", "Z", "p", "CWs", "Bin");
        for(size_t tb = 0; tb < counts.size(); ++tb)
        {
            std::printf("%6zu %6d %6d %10d %6d\n", tb + 1, liftings[tb], parities[tb], counts[tb], bin_ids[tb]);
        }
        std::printf("\nMixed-bin members (0-based bins, input TB numbers):\n");
        for(size_t bin = 0; bin < num_bins; ++bin)
        {
            std::printf("  Bin %zu: ", bin);
            bool first = true;
            for(size_t tb = 0; tb < bin_ids.size(); ++tb)
            {
                if(static_cast<size_t>(bin_ids[tb]) != bin) continue;
                std::printf("%sTB %zu (Z=%d, p=%d)", first ? "" : ", ", tb + 1, liftings[tb], parities[tb]);
                first = false;
            }
            std::printf("\n");
        }
        const double parallel_us = median(std::find_if(cases.begin(), cases.end(), [](const graph_case& c)
            { return std::string_view(c.name) == "exact_parallel"; })->gpu_samples);
        std::printf("\nGPU whole-batch timings (us) | samples: %d | replays/sample: %d\n", samples, runs);
        std::printf("%-16s %8s %12s %12s %12s %12s\n",
                    "Mode", "Kernels", "Median", "Min", "Max", "vs parallel");
        for(const auto& candidate : cases)
        {
            const double gpu_us = median(candidate.gpu_samples);
            const auto bounds = std::minmax_element(candidate.gpu_samples.begin(), candidate.gpu_samples.end());
            std::printf("%-16s %8zu %12.3f %12.3f %12.3f %+11.2f%%\n", candidate.name, candidate.nodes,
                        gpu_us, *bounds.first, *bounds.second, 100.0 * (gpu_us / parallel_us - 1.0));
        }
        std::printf("Min/max are sample averages, not individual replay latency tails.\n");
        if(shared_graph)
            std::printf("Parallel/mixed timings use one executable graph; retargeting and warmup are excluded.\n"
                        "CPU setup timings below describe the dedicated per-mode graphs.\n"
                        "Compare timings only with the same graph topology.\n");
        std::printf("\nCPU timings (us):\n%-16s %12s %12s %12s %14s\n",
                    "Mode", "Prepare", "Graph update", "Submit", "Graph create");
        for(const auto& candidate : cases)
        {
            std::printf("%-16s %12.3f %12.3f %12.3f %14.3f\n", candidate.name,
                        candidate.prepare_us, candidate.update_us, median(candidate.submit_samples), candidate.setup_us);
        }
        std::printf("Prepare excludes grouping/sorting; graph creation is a startup cost.\n");
        std::printf("\nMixed bins: %u total CTAs | %d max registers/thread | %u max shared bytes/CTA | %d min resident CTAs/SM\n",
                    ctas, registers, shared_bytes, occupancy);
        print_per_algo();
        std::printf("Validation: %llu differing bits | %llu/%llu reference CW errors | output guards intact\n",
                    static_cast<unsigned long long>(mismatch_bits), static_cast<unsigned long long>(reference_errors),
                    static_cast<unsigned long long>(total_cw));
        if(file.is_open()) { std::printf("CSV samples: %s\n", csv_path.c_str()); }
        return 0;
    }
    catch(const std::exception& error)
    {
        std::fprintf(stderr, "ERROR: %s\n", error.what());
        return 1;
    }
}
