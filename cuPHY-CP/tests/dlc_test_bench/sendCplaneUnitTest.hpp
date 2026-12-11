/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <iostream>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>

// Include cuphydriver headers first to establish their symbols
#include "fh.hpp"
#include "yamlparser.hpp"

// Include aerial_fh headers after cuphydriver headers
#include "peer.hpp"
#include "nic.hpp"
#include "fronthaul.hpp"

#include "aerial-fh-driver/api.hpp"
#include <slot_command/slot_command.hpp>
#include "slot_command/slot_command_test_layout.hpp"
#include <rte_mbuf.h>
#include <rte_mempool.h>
#include <rte_eal.h>
#include <rte_lcore.h>

#include "testmac_setup_service.hpp"

#include <gtest/gtest.h>
#include <tuple>

#define TAG_UNIT_TB_BASE    NVLOG_TAG_BASE_DLC_TESTBENCH
#define TAG_UNIT_TB_COMMON  TAG_UNIT_TB_BASE + 1
#define TAG_UNIT_TB_DLC     TAG_UNIT_TB_BASE + 2

// Forward declarations
class PhyDriverCtx;

namespace aerial_fh
{

// Global configuration struct for command line arguments
struct TestConfig {
    std::string pattern_number{};     // Default pattern number
    bool enable_pcap{false};    // Default: pcap disabled
    bool enable_benchmark{false};    // Default: benchmarking disabled (in testing mode)
    bool verify_cplane{true};   // Default: RUE verification of cplane packets
    bool use_perf_profiler{false};   // Default: Disable perf-profiling while running benchmarks
    std::string pcap_file_name{"cplane_packets.pcap"};   // Default: RUE verification of cplane packets
    static TestConfig& instance() {
        static TestConfig config;
        return config;
    }
    TestMacPatternMode pattern_mode() const {
        try {
            const int num = std::stoi(pattern_number);
            if (num >= 90000 && num < 100000) {
                return TestMacPatternMode::NrSim;
            }
        } catch (...) {
        }
        return TestMacPatternMode::F08SingleCell;
    }
    bool is_nrsim() const { return pattern_mode() == TestMacPatternMode::NrSim; }
};

// Single cell until SendCPlaneUnitTest::Setup supports multi-cell (see TODO there).
inline constexpr uint32_t kDefaultFixtureCellCount = 1U;

struct LocalFapiMessage {
    static constexpr size_t FAPI_PAYLOAD_BUFFER_SIZE = 64 * 1024;
    scf_fapi_dl_tti_req_t* dl_tti_req; 
    scf_fapi_ul_dci_t* ul_dci_req;
    // scf_fapi_ul_tti_req_t* ul_tti_req; 

    LocalFapiMessage(const LocalFapiMessage&) = delete;
    LocalFapiMessage& operator=(const LocalFapiMessage&) = delete;

    LocalFapiMessage() 
    {
        dl_tti_req = static_cast<scf_fapi_dl_tti_req_t*>(std::malloc(sizeof(scf_fapi_dl_tti_req_t) + FAPI_PAYLOAD_BUFFER_SIZE));
        ul_dci_req = static_cast<scf_fapi_ul_dci_t*>(std::malloc(sizeof(scf_fapi_ul_dci_t) + FAPI_PAYLOAD_BUFFER_SIZE));

        if (dl_tti_req == nullptr || ul_dci_req == nullptr) {
            if (dl_tti_req != nullptr) {
                std::free(dl_tti_req);
                dl_tti_req = nullptr;
            }
            if (ul_dci_req != nullptr) {
                std::free(ul_dci_req);
                ul_dci_req = nullptr;
            }
            throw std::bad_alloc();
        }

        dl_tti_req->num_pdus = 0;
        ul_dci_req->num_pdus = 0; 
        // ul_tti_req = new (8*1024); 
    }

    void Reset() {
        if (dl_tti_req) {
            dl_tti_req->num_pdus = 0; 
        }
        if (ul_dci_req) {
            ul_dci_req->num_pdus = 0; 
        }
    }
    
    ~LocalFapiMessage() 
    {
        if (dl_tti_req) {
            std::free(dl_tti_req); 
            dl_tti_req = nullptr; 
        }
        if (ul_dci_req) {
            std::free(ul_dci_req);
            ul_dci_req = nullptr; 
        }
    }
    
    void print_dl_tti_req_params() {

        std::size_t offset = 0; 

        for (int i = 0; i < dl_tti_req->num_pdus; ++i) {
            if (offset + sizeof(scf_fapi_generic_pdu_info_t) > FAPI_PAYLOAD_BUFFER_SIZE) {
                NVLOGE_FMT(TAG_UNIT_TB_COMMON, AERIAL_INVALID_PARAM_EVENT,
                           "DL_TTI_REQ payload bounds exceeded while printing at offset={}", offset);
                break;
            }
            auto& pdu    = *(reinterpret_cast<scf_fapi_generic_pdu_info_t*>(&dl_tti_req->payload[0 + offset]));
            const uint32_t pdu_size = static_cast<uint32_t>(pdu.pdu_size);
            if (offset + pdu_size > FAPI_PAYLOAD_BUFFER_SIZE) {
                NVLOGE_FMT(TAG_UNIT_TB_COMMON, AERIAL_INVALID_PARAM_EVENT,
                           "DL_TTI_REQ pdu_size out of bounds while printing: offset={} pdu_size={}", offset, pdu_size);
                break;
            }

            NVLOGD_FMT(TAG_UNIT_TB_COMMON, "DL_TTI_REQ SFN,Slot: {}.{} "
               "numPDUS: {} "
               "PDUType: {} "
               "PDUSize: {} ",
               (int) dl_tti_req->sfn, (int)dl_tti_req->slot,
               static_cast<unsigned>(dl_tti_req->num_pdus),
               (int) pdu.pdu_type,
               (int) pdu.pdu_size);

            offset += pdu_size;
        }

        offset = 0;
        for (int i = 0; i < ul_dci_req->num_pdus; ++i) {
            if (offset + sizeof(scf_fapi_generic_pdu_info_t) > FAPI_PAYLOAD_BUFFER_SIZE) {
                NVLOGE_FMT(TAG_UNIT_TB_COMMON, AERIAL_INVALID_PARAM_EVENT,
                           "UL_DCI_REQ payload bounds exceeded while printing at offset={}", offset);
                break;
            }
            auto& pdu    = *(reinterpret_cast<scf_fapi_generic_pdu_info_t*>(&ul_dci_req->payload[0 + offset]));
            const uint32_t pdu_size = static_cast<uint32_t>(pdu.pdu_size);
            if (offset + pdu_size > FAPI_PAYLOAD_BUFFER_SIZE) {
                NVLOGE_FMT(TAG_UNIT_TB_COMMON, AERIAL_INVALID_PARAM_EVENT,
                           "UL_DCI_REQ pdu_size out of bounds while printing: offset={} pdu_size={}", offset, pdu_size);
                break;
            }

            NVLOGD_FMT(TAG_UNIT_TB_COMMON, "UL_DCI_REQ SFN,Slot: {}.{} "
               "numPDUS: {} "
               "PDUType: {} "
               "PDUSize: {} ",
               (int) ul_dci_req->sfn, (int)ul_dci_req->slot,
               ul_dci_req->num_pdus,
               (int) pdu.pdu_type,
               (int) pdu.pdu_size);

            offset += pdu_size;
        }
        
    }
};

class SendCPlaneUnitTest {

public:
    SendCPlaneUnitTest ();
    ~SendCPlaneUnitTest(); 
    // std::shared_ptr<FhProxy> fh_proxy_; 

    void Setup(int); 
    void print_ctx_cfg (); 
    void parse_eAxC(yaml::node node, std::vector<uint16_t> &vec); 
    void Setup_OneTimeConfigs(); 
    void TearDown(); 
    void Run(slot_command_api::slot_indication &slot_info); 
    void Reset() { 
        cell_group_.fh_params.total_num_pdsch_pdus = 0;
        cell_group_.reset(); 
        cell_cmd_.reset();
        singleton_.Reset(); 
    }

    [[nodiscard]] std::tuple<bool,bool> GenerateFapiMessagesForSlot(uint16_t sfn, uint16_t slot);
    void TestUpdateCellCommand(slot_command_api::slot_indication &slot_info); 
    void TestSendCPlaneComplete(slot_command_api::slot_indication &slot_ind);

    slot_command_api::cell_sub_command &get_cell_cmd() { return cell_cmd_; }
    slot_command_api::cell_group_command &get_cell_group_cmd() { return cell_group_; }
    
    uint16_t get_cell_dl_comp_meth(int cell_index) { return static_cast<uint16_t>(mplane_configs.at(cell_index).dl_comp_meth); }
    const context_config &get_ctx_cfg () { return ctx_cfg_; }

private:
    std::string ctx_config_file_;
    YamlParser yaml_parser_;
    context_config ctx_cfg_{};
    std::vector<::cell_mplane_info> mplane_configs{};

    // RU Emulator instance for test functionality (using opaque pointer to avoid header conflicts)
    void* ru_emulator_;
        
    // Create cell_group_command and cell_sub_command objects (use slot_command_api namespace)
    slot_command_api::cell_group_command cell_group_{slot_command_api::make_test_slot_command_layout()};
    slot_command_api::cell_sub_command cell_cmd_{};

    aerial_fh::FronthaulHandle fronthaul;

    aerial_fh::NicInfo nic_info{};
    aerial_fh::NicHandle nic{};
    aerial_fh::PeerHandle peer{};
    aerial_fh::PeerInfo peer_info{};
    peer_id_t  peer_id_{}; 

    std::unique_ptr<PhyDriverCtx> ctx_;
    std::unique_ptr<TestMacSetupService> testmac_service_;
    LocalFapiMessage singleton_;
    CUdevice cuDevice_{}; //!< GPU device handle for primary context release in TearDown
}; // class SendCPlaneUnitTest

// Inherits from Peer to allow for intercepting the FH C-Plane flow right before the NIC send. 
class MockPeer : public Peer {
public:
    /**
     * @brief Construct a MockPeer with an empty ULPI-A eAxC list.
     *
     * @param nic            NIC handle owning the peer.
     * @param info           Peer configuration (MAC, VLAN, compression, etc.).
     * @param eAxC_list_ul   UL eAxC ID list.
     * @param eAxC_list_srs  SRS eAxC ID list.
     * @param eAxC_list_dl   DL eAxC ID list.
     */
    MockPeer(Nic* nic, PeerInfo const* info, std::vector<uint16_t>& eAxC_list_ul, std::vector<uint16_t>& eAxC_list_srs, std::vector<uint16_t>& eAxC_list_dl)
        : Peer(nic, info, eAxC_list_ul, eAxC_list_srs, {}, eAxC_list_dl) {}

    /**
     * @brief Intercept DL C-plane packets before NIC transmission.
     * @param mbufs_bfw      BFW C-plane MBUFs.
     * @param mbufs_regular  Regular C-plane MBUFs.
     * @param mbufs          Array of raw MBUFs to send.
     * @param num_packets    Number of MBUFs in the array.
     * @param created_pkts   Number of packets created for this slot.
     */
    void send_cplane_packets_dl(MbufArray& mbufs_bfw, MbufArray& mbufs_regular, rte_mbuf* mbufs[], size_t num_packets, size_t created_pkts) override;

    /**
     * @brief Intercept UL C-plane packets before NIC transmission.
     * @param mbufs_bfw      BFW C-plane MBUFs.
     * @param mbufs_regular  Regular C-plane MBUFs.
     * @param mbufs          Array of raw MBUFs to send.
     * @param num_packets    Number of MBUFs in the array.
     * @param created_pkts   Number of packets created for this slot.
     */
    void send_cplane_packets_ul(MbufArray& mbufs_bfw, MbufArray& mbufs_regular, rte_mbuf* mbufs[], size_t num_packets, size_t created_pkts) override;

    /**
     * @brief Enqueue C-plane MBUFs directly to the NIC TX queue.
     * @param txq         TX queue to enqueue on.
     * @param mbufs       Array of MBUFs to enqueue.
     * @param num_packets Number of MBUFs to enqueue.
     */
    void send_cplane_enqueue_nic(Txq *txq, rte_mbuf* mbufs[], size_t num_packets);

    /**
     * @brief Factory helper: allocate and register a MockPeer on a NIC.
     * @param nic           Opaque NIC handle.
     * @param info          Peer configuration.
     * @param output_handle Output opaque handle for the created peer.
     * @param eAxC_list_ul  UL eAxC ID list.
     * @param eAxC_list_srs SRS eAxC ID list.
     * @param eAxC_list_dl  DL eAxC ID list.
     */
    static void add_mock_peer(void* nic, PeerInfo const* info, void** output_handle, std::vector<uint16_t>& eAxC_list_ul, std::vector<uint16_t>& eAxC_list_srs, std::vector<uint16_t>& eAxC_list_dl);

private:
    void capture_packets(rte_mbuf** mbufs, size_t num_packets, bool dump_pcap);
};

// This summarizes the test result using the nvlog framework.
class SummaryLogger : public ::testing::EmptyTestEventListener {
public:
    void OnTestProgramEnd(const ::testing::UnitTest& unit_test) override {
        int num_tests = unit_test.total_test_count();
        int passed_tests = unit_test.successful_test_count();
        int failed_tests = unit_test.failed_test_count();
        
        NVLOGC_FMT(TAG_UNIT_TB_COMMON, "SendCPlaneUnitTest test result.. \n#Total Tests:{} \n#Passed Tests:{} \n#Failed Tests:{}",
                   num_tests, passed_tests, failed_tests);
    }
};



// Dynamic test and benchmark registration functions
// Call these from main() after CLI parsing to ensure pattern_number is available
void RegisterDynamicBenchmarks();

}  // namespace aerial_fh

