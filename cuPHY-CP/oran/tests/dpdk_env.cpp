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

#include <array>
#include <memory>
#include <string>
#include <string_view>

#include <rte_eal.h>
#include <unistd.h> // for getpid

#include <fmt/format.h>
#include <gsl-lite/gsl-lite.hpp>
#include <gtest/gtest.h>

#include "nvlog.hpp"

namespace {

// Bring up a minimal DPDK EAL that the buffer-management tests (dpdk_buf_tests
// and CPlaneMessageMbufTest) need in order to allocate mempools/mbufs.
//
// Unlike the aerial-framework's original oran_fapi_tests (labeled
// requires_nic/integration_test and depending on Mellanox HW + hugepages), this
// lane is a pure unit-test binary. It runs in unprivileged containers with no
// /dev/hugepages permissions and no NIC binding, so we ask EAL for:
//   --no-huge               : back mempools with anonymous mmap; no
//                             /dev/hugepages access needed.
//   -m 512                  : cap anonymous memory at 512 MiB (plenty for
//                             mbuf pools; unit tests never approach this).
//   -l 0                    : pin to lcore 0.
//   -a 0000:00:00.0         : allowlist the null PCI address so EAL skips real
//                             NIC probing.
//   --iova-mode=va          : force VA mode (no IOMMU/VFIO needed).
//   --file-prefix <pid>     : namespace multi-process socket under /tmp/dpdk
//                             so parallel ctest lanes don't collide.
// Note: --in-memory is intentionally NOT set here because the container's DPDK
// build enables --legacy-mem by default, and --in-memory conflicts with it.
// DPDK's socket/config paths under /tmp/dpdk are already user-writable, so
// --in-memory buys nothing here.
class DpdkTestEnv : public ::testing::Environment {
public:
    /**
     * Initialise nvlog and a hugepage-free DPDK EAL for the unit-test process.
     */
    void SetUp() override {
#ifdef NVIPC_FMTLOG_ENABLE
        // Per-process name: nvlog writes under /tmp and truncates, so concurrent runs of this
        // binary must not share a file. nvlog keeps the pointer, so the string lives in the object.
        log_file_ = fmt::format("oran_unit_tests_{}.log", getpid());
        ASSERT_NE(
                nvlog_fmtlog_init(nullptr, log_file_.c_str(), nullptr), static_cast<pthread_t>(-1))
                << "nvlog was already initialised";
        nvlog_fmtlog_thread_init();
        // With no yaml, nvlog_fmtlog_init (in libnvlog.so) sets every tag to WRN. Reading WRN
        // here proves this binary and libnvlog.so share one g_nvlog_component_levels. If the
        // visibility pragma in lib/src/oran_log.hpp is lost, the binary gets a private copy that
        // stays 0 and the yaml levels silently stop applying.
        ASSERT_EQ(
                g_nvlog_component_levels[nvlog_get_component_id(NVLOG_TAG_BASE_ORAN + 1)],
                static_cast<int>(fmtlog::WRN))
                << "oran's nvlog level array is not shared with libnvlog.so";
        // Debug level for every oran tag ("ORAN", "ORAN.CPLANE", ...) so debug-only code paths
        // in oran are exercised by the tests.
        // NVLOG_FMTLOG_NUM_TAGS counts g_nvlog_component_ids entries, and
        // g_nvlog_component_levels has the same size. The loop keeps i in range
        // for both arrays; i is an array index, not a numeric tag ID.
        for (std::size_t i = 0; i < NVLOG_FMTLOG_NUM_TAGS; ++i) {
            if (std::string_view{gsl_lite::at(g_nvlog_component_ids, i).name}.starts_with("ORAN")) {
                gsl_lite::at(g_nvlog_component_levels, i) = fmtlog::DBG;
            }
        }
#endif

        constexpr std::size_t NUM_EAL_ARGS = 12;
        const std::string file_prefix = fmt::format("oran_test_{}", getpid());
        std::array<std::string, NUM_EAL_ARGS> eal_args{
                "oran_fapi_tests",
                "--file-prefix",
                file_prefix,
                "--no-huge",
                "-m",
                "512",
                "-l",
                "0",
                "-a",
                "0000:00:00.0",
                "--iova-mode=va",
                "--"};
        std::array<char *, NUM_EAL_ARGS> eal_argv{};
        std::size_t idx = 0;
        // rte_eal_init mutates argv in place; eal_args must stay mutable.
        for (auto &arg : eal_args) { // cppcheck-suppress constVariableReference
            // False positive: assigning C-string pointer into argv array.
            // cppcheck-suppress AssignmentAddressToInteger
            eal_argv.at(idx) = arg.data();
            ++idx;
        }

        if (rte_eal_init(static_cast<int>(eal_argv.size()), eal_argv.data()) < 0) {
            FAIL() << "rte_eal_init failed";
        }
    }

    /**
     * Tear down the DPDK EAL initialised in SetUp.
     */
    void TearDown() override {
        const int rc = rte_eal_cleanup();
#ifdef NVIPC_FMTLOG_ENABLE
        nvlog_fmtlog_close();
#endif
        if (rc != 0) {
            FAIL() << "rte_eal_cleanup failed";
        }
    }

private:
#ifdef NVIPC_FMTLOG_ENABLE
    std::string log_file_; //!< nvlog log file name, kept alive for nvlog
#endif
};

// NOLINTNEXTLINE(cert-err58-cpp,cppcoreguidelines-owning-memory,readability-identifier-naming)
const auto *const g_env =
        ::testing::AddGlobalTestEnvironment(std::make_unique<DpdkTestEnv>().release());

} // namespace
