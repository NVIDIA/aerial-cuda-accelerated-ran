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

#include "framework_cplane_service.hpp"

#include "direct_uplane_modcomp.hpp"
#include "context.hpp"
#include "cell.hpp"
#include "slot_map_dl.hpp"
#include "slot_map_ul.hpp"
#include "nv_phy_mac_transport.hpp"
#include "nv_phy_utils.hpp"
#include "app_config.hpp"
#include "constant.hpp"
#include "time.hpp"
#include "nvlog.hpp"
#include "aerial-fh-driver/api.hpp"
#include "aerial-fh-driver/partial_uplane_slot_info.hpp"
#include "cuphydriver_api.hpp"
#include "ulpi_profile.hpp"
#include <aerial/casts/casts.hpp>

#include <oran/cplane_generator.hpp>
#include <oran/dpdk_buf.hpp>
#include <oran/numerology.hpp>
#include <oran/ssb_utils.hpp>
#include <oran/prach_utils.hpp>
#include <oran/pmi_beam_utils.hpp>
#include <oran/fapi_to_cplane.hpp>
#include <oran/ulpi_ext_utils.hpp>
#include "oran/oran_common.hpp"

#include "memtrace.h"

#include <array>
#include <atomic>

#include <aerial/containers/static_vector.hpp>
#include <oran/bfw_utils.hpp>

#include <rte_ether.h>
#include <rte_ethdev.h>
#include <rte_memory.h>

#include <algorithm>
#include <mutex>
#include <array>
#include <concepts>
#include <limits>
#include <span>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <fmt/format.h>

#undef  TAG
#define TAG (NVLOG_TAG_BASE_CUPHY_DRIVER + 4) // DRV.API

static_assert(
        aerial::oran::MAX_DYNAMIC_BFW_SOURCES_PER_SLOT ==
        static_cast<std::size_t>(slot_command_api::MAX_DL_UL_BF_UE_GROUPS));
static_assert(aerial::oran::MAX_DYN_BFW_TRACKING_PORTS == MAX_AP_PER_SLOT_SRS);
static_assert(aerial::oran::MAX_ORAN_CPLANE_MSGS_PER_SLOT == MAX_CPLANE_MSGS_PER_SLOT);
static_assert(aerial::oran::MAX_ORAN_CPLANE_SECTIONS_PER_SLOT == MAX_CPLANE_SECTIONS_PER_SLOT);
static_assert(
        aerial::oran::MAX_PDSCH_PDUS_PER_SLOT ==
        static_cast<std::size_t>(slot_command_api::MAX_ALLOWED_PDSCH_PDUS_PER_SLOT));
static_assert(
        aerial::oran::MAX_PDSCH_PDUS_PER_SLOT >=
        static_cast<std::size_t>(slot_command_api::MAX_PDSCH_UE_PER_TTI));

// --------------------------------------------------------------------------
// Record-store types and pure helpers (used by the Impl record store below)
// --------------------------------------------------------------------------

namespace {

// Prior-slot BFW completions / coefficient headers per cell-ring entry. Bounded
// by the framework's per-slot dynamic-BFW group reserve; static_vector keeps the
// producer recording path allocation-free.
using BfwCompletionVec =
    aerial::static_vector<aerial::oran::DynamicBfwCompletionRecord,
                          slot_command_api::MAX_DL_UL_BF_UE_GROUPS>;
using BfwHeaderVec =
    aerial::static_vector<uint8_t*, slot_command_api::MAX_DL_UL_BF_UE_GROUPS>;

// One (sfn,slot) ring entry: the BFW completions recorded by the producer in
// slot N-1, consumed by send_dl/ul_cplane in slot N. Lives in the per-cell ring
// at index (slot % MAX_BFW_COFF_STORE_INDEX); overwritten when a new (sfn,slot)
// reuses the same ring index (see record_bfw_cvi).
struct DirectBfwRecordSlot {
    // 3GPP frame/slot this entry was recorded for. Together they are the ring
    // entry's identity: records_for_slot() returns this entry only when both
    // match the requested (sfn,slot), so a stale slot sharing the ring index is
    // never mistaken for the current one. 0xFFFF = "never written".
    uint16_t          sfn{0xFFFF};
    uint16_t          slot{0xFFFF};
    // True once populated for (sfn,slot); cleared by release_headers() after the
    // consumer (send_dl/ul_cplane) has consumed and released this slot. A false
    // value makes records_for_slot() return nullptr even on an (sfn,slot) match.
    bool              valid{false};
    // Absolute dynamic beam-ID counter base for this slot (from ue.beamIdOffset
    // at record time). Copied into BfwSlotParams.slot_dynamic_beam_id_start so
    // the generator allocates bundle beam IDs from the same base the cuPHY BFW
    // kernel used; 0 means "no dynamic base / unused this slot".
    uint16_t          slot_dynamic_beam_id_start{};
    // One DynamicBfwCompletionRecord per recorded UE group (capacity-bounded,
    // no heap). host_bfws/device_bfws inside each record are NON-OWNING pointers
    // into the cuPHY bfwCoeff_mem_info ring; that backing memory must stay valid
    // until generate_*_packets() has consumed it (chaining holds it longer than
    // the inline copy path). Passed to prepare_dl/ul as a std::span (no copy).
    BfwCompletionVec  completion_records;
    // Unique BFW_COFF_MEM headers for the buffers referenced above (deduped via
    // append_unique_header so each backing buffer is freed exactly once).
    // release_headers() flips each from BUSY->FREE via fh_bfw_coeff_usage_done_fn
    // at consumer scope exit; never released on the stale-overwrite path, since
    // the producer has already reused (and re-marked BUSY) the ring entry.
    BfwHeaderVec      coeff_headers;
};

// Per-transaction C-plane send scratch (reused every slot, no per-slot alloc).
// Match legacy fhproxy limit (ORAN_ALL_SYMBOLS * MAX_AP_PER_SLOT); mMIMO BFW
// chaining can exceed 160 packets/slot/cell (observed 161 in phase-4 logs).
inline constexpr std::size_t MAX_CPLANE_PACKETS_PER_SLOT = MAX_CPLANE_MSGS_PER_SLOT;
inline constexpr std::size_t MAX_CPLANE_CHAIN_MBUFS_PER_SLOT =
    MAX_CPLANE_PACKETS_PER_SLOT * aerial::oran::MAX_CHAIN_MBUFS_PER_PACKET;

using ChainMbufVec = aerial::static_vector<rte_mbuf*, MAX_CPLANE_CHAIN_MBUFS_PER_SLOT>;

struct CPlaneSendBuffers {
    aerial::static_vector<rte_mbuf*,       MAX_CPLANE_PACKETS_PER_SLOT> mbufs{};        ///< Packet head mbufs alloc'd from the sender
    aerial::static_vector<aerial::oran::MBuf, MAX_CPLANE_PACKETS_PER_SLOT> mbuf_wrappers{}; ///< ORAN wrappers over mbufs[], handed to generate_*_packets
    ChainMbufVec                                                        chain_mbufs{};   ///< ext11 BFW chain tails (mMIMO only); empty on the 4T4R path
};

// Resolve a virtual address to its IOVA, or 0 when not translatable. 0 tells the
// serializer to resolve the address lazily at attach time.
[[nodiscard]] uint64_t direct_bfw_iova_or_zero(const void* ptr) noexcept
{
    if (ptr == nullptr) {
        return 0;
    }
    const rte_iova_t iova = rte_mem_virt2iova(ptr);
    return iova == RTE_BAD_IOVA ? 0 : static_cast<uint64_t>(iova);
}

// Append a coefficient header once; duplicate headers within a slot are skipped
// so release_headers frees each backing buffer exactly once.
void append_unique_header(BfwHeaderVec& headers, uint8_t* header)
{
    if (header == nullptr) {
        return;
    }
    if (std::find(headers.begin(), headers.end(), header) == headers.end()) {
        headers.push_back(header);
    }
}

} // namespace

// --------------------------------------------------------------------------
// Impl definition
// --------------------------------------------------------------------------

struct FrameworkCPlaneService::Impl {
    Config config;
    PhyDriverCtx* pdctx{};
    std::size_t max_concurrent_transactions{1};

    std::unique_ptr<aerial::oran::CPlaneGenerator> cplane_gen;
    std::unordered_map<uint32_t, std::size_t> cell_index_by_phy_id;
    std::vector<std::vector<aerial_fh::CplaneSender>> dl_senders;
    std::vector<std::vector<aerial_fh::CplaneSender>> ul_senders;

    // Empty: the sender slot holds a default CplaneSender and no TX queue.
    // Live: make_cplane_sender has run for that cell.
    enum class CplaneSenderState : std::uint8_t { Empty, Live };

    // Release-stored last in ensure_shell(). An acquire load sees the map,
    // sender vectors, and pdctx. A relaxed load does not.
    std::atomic<bool> shell_ready_{false};
    bool bf_enabled_{false};
    bool precoding_enabled_{false};
    std::vector<CplaneSenderState> dl_sender_state_;
    std::vector<CplaneSenderState> ul_sender_state_;

    // Per-cell DL/UL BFW record rings, keyed slot % MAX_BFW_COFF_STORE_INDEX.
    // Outer vector sized once in ensure_shell() from the runtime cell count; a
    // cell's ring is allocated on its first install and stays null until then.
    // Inner array + static_vector storage is allocation-free per slot.
    using BfwRing = std::array<DirectBfwRecordSlot,
                               slot_command_api::MAX_BFW_COFF_STORE_INDEX>;
    std::vector<std::unique_ptr<BfwRing>> dl_bfw_records_;
    std::vector<std::unique_ptr<BfwRing>> ul_bfw_records_;

    // Per-transaction send scratch, sized once in init() to
    // max_concurrent_transactions; each in-flight tx_id owns one slot exclusively.
    std::vector<CPlaneSendBuffers> send_buffers_;

    // One cache line per cell so a neighbor's send does not bounce this line.
    // users is the in-flight send count. generation bumps on every arm so a
    // second arm during try_reinstall_cell is not cleared. installed is set by
    // the cell's first successful install_cell(); until then the cell has no
    // generator slot and no PHY settings to build from. bfw_reset_pending is set
    // at cell start; the next send clears the sent flags on its own thread.
    // install_failures bounds Busy retries after install_cell() errors; blocked
    // is a terminal state once that budget is exhausted (cleared on the next
    // arm_replace). skip_sends is the single send-path guard: set before any
    // other arm store, cleared only after a successful commit. replace_state_mu_
    // serializes arm_replace with the success/exhausted commit so a newer arm
    // cannot be cleared by a stale retry.
    static constexpr std::size_t kMaxReplaceCells = 64;
    static constexpr std::uint32_t kMaxInstallRetries = 16;
    struct alignas(64) CellReplaceState final {
        std::atomic<std::uint32_t> users{0};
        std::atomic<std::uint32_t> generation{0};
        std::atomic<std::uint32_t> install_failures{0};
        std::atomic<bool> installed{false};
        std::atomic<bool> bfw_reset_pending{false};
        std::atomic<bool> blocked{false};
        std::atomic<bool> skip_sends{false};
    };
    std::array<CellReplaceState, kMaxReplaceCells> cell_replace_{};
    std::size_t replace_cell_count_{0};
    std::atomic<std::uint64_t> replace_pending_{};
    std::mutex replace_state_mu_;

    [[nodiscard]] bool try_begin_use(std::size_t index) noexcept;
    void end_use(std::size_t index) noexcept;
    [[nodiscard]] static std::uint64_t replace_bit(std::size_t index) noexcept;

    class CellUseGuard final {
    public:
        CellUseGuard(Impl& impl, std::size_t index) noexcept;
        ~CellUseGuard();
        CellUseGuard(const CellUseGuard&) = delete;
        CellUseGuard& operator=(const CellUseGuard&) = delete;
        explicit operator bool() const noexcept { return held_; }

    private:
        Impl* impl_{};
        std::size_t index_{};
        bool held_{};
    };

    // Record store API (only access path to the rings — DOP/Tell-Don't-Ask).
    /// Validate + convert a producer record and append it to its (sfn,slot) ring
    /// entry. @return 0 on success, -1 on unknown cell, capacity, or bad fields.
    [[nodiscard]] int record_bfw_cvi(uint16_t cell_id, const direct_bfw_cvi_record& record);
    /// Look up the ring entry for (cell,dir,sfn,slot). @return the entry only when
    /// valid and the slot identity matches, else nullptr (stale / never written).
    [[nodiscard]] DirectBfwRecordSlot* records_for_slot(uint16_t cell_id,
                                                        direct_bfw_direction direction,
                                                        uint16_t sfn, uint16_t slot);
    /// Hand the coefficient headers back to the FH (BUSY->FREE) and reset the
    /// entry. Called once the consumer is done with the slot (via the RAII guard).
    void release_headers(direct_bfw_direction direction, DirectBfwRecordSlot& records);
};

// --------------------------------------------------------------------------
// Impl record-store method definitions
// --------------------------------------------------------------------------

int FrameworkCPlaneService::Impl::record_bfw_cvi(const uint16_t cell_id,
                                                 const direct_bfw_cvi_record& record)
{
    auto& table = record.direction == direct_bfw_direction::dl
        ? dl_bfw_records_
        : ul_bfw_records_;

    if (cell_id >= table.size()) {
        return -1;
    }

    if (table[cell_id] == nullptr) {
        return -1;
    }

    auto& slot_records =
        (*table[cell_id])[record.slot % slot_command_api::MAX_BFW_COFF_STORE_INDEX];

    if (!slot_records.valid ||
        slot_records.sfn != record.sfn ||
        slot_records.slot != record.slot) {
        // New (sfn,slot) reusing this ring entry: the producer has already reused
        // the coefficient ring slot and marked its header BUSY, so we only drop
        // the stale metadata here (no header release — that would free the live
        // slot's BFW output before C-plane consumes it).
        slot_records.sfn = record.sfn;
        slot_records.slot = record.slot;
        slot_records.valid = true;
        slot_records.slot_dynamic_beam_id_start = record.slot_dynamic_beam_id_start;
        slot_records.completion_records.clear();
        slot_records.coeff_headers.clear();
        // The recorded SFN is only 10 bits, so a completion left from an earlier SFN
        // cycle would alias onto this reservation. Drop it; only a recording made
        // after this point can satisfy the gate for (record.sfn, record.slot).
        if (record.direction == direct_bfw_direction::dl) {
            pdctx->invalidateDlBFWCompletion(static_cast<int>(record.slot));
        } else {
            pdctx->invalidateUlBFWCompletion(static_cast<int>(record.slot));
        }
    } else if (slot_records.slot_dynamic_beam_id_start !=
               record.slot_dynamic_beam_id_start) {
        // All groups of one slot must share a beam-ID base; a mismatch means the
        // producer disagrees with itself within the slot, so reject the record.
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
            "direct BFW record beam base mismatch cell={} sfn={} slot={} existing={} new={}",
            cell_id, record.sfn, record.slot,
            slot_records.slot_dynamic_beam_id_start, record.slot_dynamic_beam_id_start);
        return -1;
    }

    // A header is "new" only if we haven't seen this exact buffer in the slot yet
    // (one header can back several UE groups).
    const bool new_header =
        record.header != nullptr &&
        std::find(slot_records.coeff_headers.begin(),
                  slot_records.coeff_headers.end(),
                  record.header) == slot_records.coeff_headers.end();

    // Capacity guard: bail before push_back so static_vector never fail-fasts.
    if (slot_records.completion_records.size() ==
            slot_records.completion_records.capacity() ||
        (new_header &&
         slot_records.coeff_headers.size() == slot_records.coeff_headers.capacity())) {
        return -1;
    }

    // Which coefficient buffer the serializer consumes depends only on the
    // chaining mode (BFW chaining is supported for both DL and UL): GPU chaining
    // consumes the device buffer (the host buffer is legitimately null in that
    // mode), while NO/CPU chaining consume the host buffer. Validation below then
    // requires whichever buffer is actually used.
    const auto chaining_mode = pdctx->getFhProxy()->getBfwCPlaneChainingMode();
    const bool use_device_bfws =
        chaining_mode == aerial_fh::BfwCplaneChainingMode::GPU_CHAINING;
    const bool have_usable_bfws =
        use_device_bfws ? (record.device_bfws != nullptr)
                        : (record.host_bfws != nullptr);

    // Reject malformed producer records up front (no usable coeff buffer, zero
    // geometry, wrong IQ width, or a layer span that overflows the shared group).
    // Report the exact offending field + value so a rejected record is diagnosable.
    if (!have_usable_bfws ||
        record.num_prgs == 0 ||
        record.prg_size == 0 ||
        record.n_gnb_ant == 0 ||
        record.bfw_iq_bitwidth != DIRECT_BFW_DYNAMIC_IQ_BITWIDTH ||
        record.group_num_layers == 0 ||
        record.num_layers == 0 ||
        record.num_layers > DIRECT_BFW_MAX_LAYERS ||
        record.layer_base + record.num_layers > record.group_num_layers) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
            "record_bfw_cvi reject cell={} sfn={} slot={} pdu={} rnti={}: "
            "host_present={} device_present={} use_device={} num_prgs={} prg_size={} "
            "n_gnb_ant={} iq_bw={} group_num_layers={} num_layers={} layer_base={}",
            cell_id, record.sfn, record.slot, record.target_pdu_index, record.rnti,
            (record.host_bfws != nullptr) ? 1 : 0,
            (record.device_bfws != nullptr) ? 1 : 0,
            use_device_bfws ? 1 : 0,
            record.num_prgs, record.prg_size,
            record.n_gnb_ant, static_cast<uint16_t>(record.bfw_iq_bitwidth),
            static_cast<uint16_t>(record.group_num_layers),
            static_cast<uint16_t>(record.num_layers),
            static_cast<uint16_t>(record.layer_base));
        return -1;
    }

    aerial::oran::DynamicBfwCompletionRecord completion{};
    completion.target_pdu_index = record.target_pdu_index;
    completion.rnti = record.rnti;
    completion.rb_start = record.rb_start;
    completion.rb_size = record.rb_size;
    completion.num_prgs = record.num_prgs;
    completion.prg_size = record.prg_size;
    completion.layer_base = record.layer_base;
    completion.num_layers = record.num_layers;
    completion.group_num_layers = record.group_num_layers;
    completion.host_bfws = record.host_bfws;

    // The device buffer is attached only on the GPU-chaining path; when chaining
    // is active (CPU or GPU) we resolve the IOVA now so the serializer can attach
    // the buffer to the mbuf.
    completion.device_bfws = use_device_bfws ? record.device_bfws : nullptr;
    const bool bfw_chaining =
        chaining_mode != aerial_fh::BfwCplaneChainingMode::NO_CHAINING;
    if (bfw_chaining) {
        if (completion.device_bfws != nullptr) {
            completion.device_bfws_iova = direct_bfw_iova_or_zero(completion.device_bfws);
        } else {
            completion.host_bfws_iova = direct_bfw_iova_or_zero(completion.host_bfws);
        }
    }
    completion.bfw_iq_bitwidth = record.bfw_iq_bitwidth;
    completion.num_antenna_ports = record.n_gnb_ant;

    std::copy_n(record.ue_layer_indices.begin(),
                static_cast<std::size_t>(record.num_layers),
                completion.ue_layer_indices.begin());

    slot_records.completion_records.push_back(completion);
    append_unique_header(slot_records.coeff_headers, record.header);
    return 0;
}

DirectBfwRecordSlot* FrameworkCPlaneService::Impl::records_for_slot(
    const uint16_t cell_id, const direct_bfw_direction direction, const uint16_t sfn, const uint16_t slot)
{
    auto& table = direction == direct_bfw_direction::dl
        ? dl_bfw_records_
        : ul_bfw_records_;

    if (cell_id >= table.size()) {
        return nullptr;
    }

    if (table[cell_id] == nullptr) {
        return nullptr;
    }

    auto& records = (*table[cell_id])[slot % slot_command_api::MAX_BFW_COFF_STORE_INDEX];
    if (!records.valid || records.sfn != sfn || records.slot != slot) {
        return nullptr;
    }
    return &records;
}

void FrameworkCPlaneService::Impl::release_headers(const direct_bfw_direction direction,
                                                   DirectBfwRecordSlot& records)
{
    slot_command_api::dl_slot_callbacks dl_cb_local{};
    slot_command_api::ul_slot_callbacks ul_cb_local{};
    const bool have_dl_cb =
        direction == direct_bfw_direction::dl && pdctx->getDlCb(dl_cb_local);
    const bool have_ul_cb =
        direction == direct_bfw_direction::ul && pdctx->getUlCb(ul_cb_local);

    for (auto* header : records.coeff_headers) {
        if (header == nullptr) {
            continue;
        }
        if (have_dl_cb && dl_cb_local.fh_bfw_coeff_usage_done_fn != nullptr) {
            dl_cb_local.fh_bfw_coeff_usage_done_fn(
                dl_cb_local.fh_bfw_coeff_usage_done_fn_context, header);
        } else if (have_ul_cb && ul_cb_local.fh_bfw_coeff_usage_done_fn != nullptr) {
            ul_cb_local.fh_bfw_coeff_usage_done_fn(
                ul_cb_local.fh_bfw_coeff_usage_done_fn_context, header);
        }
    }
    records.coeff_headers.clear();
    records.completion_records.clear();
    records.valid = false;
    records.sfn = 0xFFFF;
    records.slot = 0xFFFF;
}

// --------------------------------------------------------------------------
// Anonymous-namespace helpers (extracted from PoC context.cpp)
// --------------------------------------------------------------------------

namespace {

[[nodiscard]] std::array<uint8_t, RTE_ETHER_ADDR_LEN>
resolve_direct_cplane_src_mac(const Cell& cell)
{
    // Prefer the selected peer's create-time SA so C-plane TX matches U-plane
    // RX after OAM NIC moves (including custom-source A→B→A round-trips).
    if (const auto peer_mac = cell.getEffectivePeerSrcMac()) {
        return *peer_mac;
    }

    auto src_mac = cell.getSrcEthAddr();
    const bool use_nic_mac = std::all_of(
        src_mac.begin(), src_mac.end(), [](const uint8_t octet) { return octet == 0; });
    if (!use_nic_mac) {
        return src_mac;
    }

    uint16_t port_id{};
    const auto nic_name = cell.getNicName();
    const int port_ret = rte_eth_dev_get_port_by_name(nic_name.c_str(), &port_id);
    if (port_ret != 0) {
        throw std::runtime_error(fmt::format(
            "CPlaneGenerator: cannot resolve NIC {} port for zero source MAC: ret={}",
            nic_name, port_ret));
    }

    rte_ether_addr nic_mac{};
    const int mac_ret = rte_eth_macaddr_get(port_id, &nic_mac);
    if (mac_ret != 0) {
        throw std::runtime_error(fmt::format(
            "CPlaneGenerator: cannot read NIC {} MAC for zero source MAC: ret={}",
            nic_name, mac_ret));
    }

    std::ranges::copy(nic_mac.addr_bytes, src_mac.begin());
    return src_mac;
}

std::string mac_to_string(const std::array<uint8_t, 6>& mac)
{
    return fmt::format("{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
                       mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
}

std::vector<aerial::oran::AntennaPortId>
to_antenna_port_ids(const std::vector<uint16_t>& ids)
{
    std::vector<aerial::oran::AntennaPortId> result;
    result.reserve(ids.size());
    for (auto id : ids) {
        result.emplace_back(aerial::oran::AntennaPortId{id});
    }
    return result;
}

// Massive-MIMO vs regular port-mask policy, driven by the YAML mMIMO flag.
[[nodiscard]] aerial::oran::MimoMode to_oran_mimo_mode(const PhyDriverCtx& pdctx) noexcept
{
    return pdctx.getmMIMO_enable() != 0 ? aerial::oran::MimoMode::MassiveMimo
                                        : aerial::oran::MimoMode::Regular;
}

// Port count for one flow category = its eAxC vector size (mMIMO: layer count;
// 4T4R: physical antennas, since the eAxC vector size equals nTxAnt there).
// Throws on an empty or oversized vector so misconfiguration fails loudly at init.
[[nodiscard]] uint16_t checked_eaxc_count(std::span<const uint16_t> ids,
                                          std::string_view category,
                                          uint32_t cell_id)
{
    if (ids.empty()) {
        throw std::runtime_error(fmt::format(
            "CPlaneGenerator: {} eAxC vector is empty for cell {}", category, cell_id));
    }
    if (ids.size() > std::numeric_limits<uint16_t>::max()) {
        throw std::runtime_error(fmt::format(
            "CPlaneGenerator: {} eAxC count {} exceeds uint16_t for cell {}",
            category, ids.size(), cell_id));
    }
    return static_cast<uint16_t>(ids.size());
}

static_assert(aerial::oran::MAX_ULPI_LAYERS == MAX_ULPI_LAYERS);
static_assert(aerial::oran::MAX_ULPI_EAXC_GROUPS == MAX_ULPI_EAXC_GROUPS);
static_assert(aerial::oran::ULPI_UDCOMP_IQ_WIDTH == ULPI_CPLANE_IQ_BITWIDTH);
static_assert(aerial::oran::ULPI_UEID_NON_UE_SENTINEL == ULPI_UEID_NON_UE_SENTINEL);
static_assert(aerial::oran::ULPI_CPLANE_FLAGS_DISABLED == ULPI_FLAGS_DISABLED);
static_assert(aerial::oran::ULPI_CPLANE_FLAGS_ENABLED == ULPI_FLAGS_ENABLED);
static_assert(
        aerial::oran::ULPI_UEID_MAX ==
        static_cast<std::uint16_t>((1U << MAX_ULPI_UEID_BITS) - 2U));

// Copy the cell's resolved ULPI-A profile into the ORAN generator config.
// oran must not include ulpi_profile.hpp; this is the only hop that sees both.
void configure_ulpi(aerial::oran::CPlaneGeneratorCellConfig& cc, const Cell& cell)
{
    cc.ulpi = {};
    cc.eaxc.ulpi.clear();
    if (cell.get_ulpi_flags() == ULPI_FLAGS_DISABLED) {
        return;
    }

    const auto& profile_opt = cell.get_ulpi_profile();
    if (!profile_opt.has_value()) {
        throw std::runtime_error(fmt::format(
                "CPlaneGenerator: cell {} has ulpi_flags set but no resolved ULPI profile",
                cell.getIdx()));
    }
    const auto& profile = *profile_opt;
    if (profile.rx_eaxc_id_groups.empty() ||
        profile.rx_eaxc_id_groups.size() > aerial::oran::MAX_ULPI_EAXC_GROUPS) {
        throw std::runtime_error(fmt::format(
                "CPlaneGenerator: cell {} ULPI rx-eaxc-id-group count {} is outside [1, {}]",
                cell.getIdx(),
                profile.rx_eaxc_id_groups.size(),
                aerial::oran::MAX_ULPI_EAXC_GROUPS));
    }

    cc.ulpi.flags = cell.get_ulpi_flags();
    cc.ulpi.ueid_layer_bits_configured = profile.ueid_layer_bits_configured;
    cc.ulpi.max_num_ues_supported = profile.max_num_ues_supported;
    cc.ulpi.rx_eaxc_id_groups.reserve(profile.rx_eaxc_id_groups.size());

    std::vector<uint16_t> representatives;
    representatives.reserve(profile.rx_eaxc_id_groups.size());
    for (const auto& group : profile.rx_eaxc_id_groups) {
        aerial::oran::UlpiEaxcGroupConfig oran_group{};
        oran_group.representative_rx_eaxc_id = group.representative_rx_eaxc_id;
        oran_group.member_rx_eaxc_id = group.member_rx_eaxc_id;
        cc.ulpi.rx_eaxc_id_groups.push_back(std::move(oran_group));
        representatives.push_back(group.representative_rx_eaxc_id);
    }
    cc.eaxc.ulpi = to_antenna_port_ids(representatives);
    cc.port_mask_config.num_ulpi_ports =
            checked_eaxc_count(representatives, "ULPI", cell.getIdx());
}

[[nodiscard]] bool vectors_equal(const std::vector<uint16_t>& lhs,
                                 const std::vector<uint16_t>& rhs) noexcept
{
    return lhs.size() == rhs.size() && std::equal(lhs.begin(), lhs.end(), rhs.begin());
}

// Map the FAPI DL compression method to the ORAN generator compression enum.
// Returns nullopt for methods the generator does not model (leaves default None).
[[nodiscard]] std::optional<aerial::oran::CompressionMethod>
to_oran_dl_compression(uint16_t method) noexcept
{
    using aerial_fh::UserDataCompressionMethod;
    switch (static_cast<UserDataCompressionMethod>(method)) {
    case UserDataCompressionMethod::NO_COMPRESSION:
        return aerial::oran::CompressionMethod::None;
    case UserDataCompressionMethod::BLOCK_FLOATING_POINT:
        return aerial::oran::CompressionMethod::BlockFloatingPoint;
    case UserDataCompressionMethod::MODULATION_COMPRESSION:
        return aerial::oran::CompressionMethod::ModulationCompression;
    default:
        return std::nullopt;
    }
}

// mMIMO-only generator config: DL modcomp, BFW beam-ID ranges/send policy, and
// owned DBT PDU payloads. Also enforces the framework's single-UL-flow-vector
// constraint (PUCCH eAxC == PUSCH eAxC). 4T4R never calls this.
void configure_mmimo(aerial::oran::CPlaneGeneratorCellConfig& cc,
                     const Cell& cell,
                     PhyDriverCtx& pdctx,
                     const Cell::EaxcSnapshot& eaxc)
{
    if (!vectors_equal(eaxc.pucch, eaxc.pusch)) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "CPlaneGenerator mMIMO requires PUCCH eAxC IDs to match PUSCH eAxC IDs "
            "for cell {} (framework carries a single UL flow vector)", cell.getIdx());
        throw std::runtime_error(fmt::format(
            "CPlaneGenerator: mMIMO PUCCH/PUSCH eAxC mismatch for cell {}", cell.getIdx()));
    }

    if (const auto dl_compression = to_oran_dl_compression(cell.getDLCompMeth())) {
        cc.dl_compression_method = *dl_compression;
    }

    FhProxy* fh = pdctx.getFhProxy();
    cc.bfw_config.static_beam_id_start  = fh->getStaticBeamIdStart();
    cc.bfw_config.static_beam_id_end    = fh->getStaticBeamIdEnd();
    cc.bfw_config.dynamic_beam_id_start = fh->getDynamicBeamIdStart();
    cc.bfw_config.dynamic_beam_id_end   = fh->getDynamicBeamIdEnd();
    cc.bfw_config.send_once_per_beam    = (pdctx.get_send_static_bfw_wt_all_cplane() == 0);

    cc.bfw_dbt_config.pdus.clear();
    cc.bfw_dbt_config.pdus.reserve(cell.getBfwDbtPduPayloads().size());
    for (const auto& pdu : cell.getBfwDbtPduPayloads()) {
        cc.bfw_dbt_config.pdus.push_back(aerial::oran::BfwDbtPduConfig{.payload = pdu});
    }
}

[[nodiscard]] aerial::oran::CPlaneGeneratorCellConfig build_one_cell_config(
        PhyDriverCtx* pdctx,
        Cell& cell,
        CplaneBeamformingFlags flags,
        aerial::oran::MimoMode mimo_mode,
        const Cell::EaxcSnapshot* eaxc_override)
{
    const auto* eaxc = eaxc_override != nullptr ? eaxc_override : cell.eaxc_snapshot();
    if (eaxc == nullptr) {
        throw std::runtime_error(fmt::format(
            "CPlaneGenerator: cell {} has no published eAxC snapshot", cell.getIdx()));
    }
    aerial::oran::CPlaneGeneratorCellConfig cc{};
    const auto resolved_src_mac = resolve_direct_cplane_src_mac(cell);
    cc.src_mac  = mac_to_string(resolved_src_mac);
    cc.dst_mac  = mac_to_string(cell.getDstEthAddr());
    cc.vlan_tci = cell.getVlanTci();

    cc.eaxc.dl    = to_antenna_port_ids(eaxc->pdsch);
    cc.eaxc.ul    = to_antenna_port_ids(eaxc->pusch);
    cc.eaxc.prach = to_antenna_port_ids(eaxc->prach);
    cc.eaxc.srs   = to_antenna_port_ids(eaxc->srs);

    cc.mtu            = pdctx->getNicMtu(cell.getNicIndex());
    cc.bandwidth_prbs = cell.getPrbDlBwp();
    const uint8_t mu  = cell.getMu();
    cc.numerology     = aerial::oran::from_scs_khz(15u * (1u << mu));

    const auto* prach_stat = cell.getPrachCellStatConfig();
    const uint32_t dl_freq_abs_a_khz = cell.getDlFreqAbsAKhz();
    const uint32_t ul_freq_abs_a_khz = cell.getUlFreqAbsAKhz();
    const uint32_t dl_freq_mhz = dl_freq_abs_a_khz / 1000U;
    const uint32_t ul_freq_mhz = ul_freq_abs_a_khz / 1000U;
    const nv::ssb_case nv_ssb = nv::getSSBCase(dl_freq_mhz, ul_freq_mhz, mu);
    tl::expected<aerial::oran::SsbCase, aerial::oran::SsbError> ssb_case_result =
        static_cast<aerial::oran::SsbCase>(static_cast<uint8_t>(nv_ssb));
    if (nv_ssb == nv::ssb_case::CASE_UNKNOWN) {
        ssb_case_result = aerial::oran::get_ssb_case(
            aerial::oran::FrequencyKhz{dl_freq_abs_a_khz},
            aerial::oran::FrequencyKhz{ul_freq_abs_a_khz},
            mu);
    }
    if (!ssb_case_result.has_value()) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "CPlaneGenerator: invalid SSB case for mu={} dl_point_a={}kHz ul_point_a={}kHz",
            mu, dl_freq_abs_a_khz, ul_freq_abs_a_khz);
        throw std::runtime_error(fmt::format(
            "CPlaneGenerator: invalid SSB case for mu={} dl_point_a={}kHz ul_point_a={}kHz",
            mu, dl_freq_abs_a_khz, ul_freq_abs_a_khz));
    }
    cc.ssb_case = ssb_case_result.value();

    const auto l_max_result = aerial::oran::get_ssb_l_max(
        cc.ssb_case, aerial::oran::FrequencyKhz{dl_freq_abs_a_khz});
    if (!l_max_result.has_value()) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "CPlaneGenerator: invalid L_max for ssb_case={}, freq={}kHz",
            static_cast<int>(cc.ssb_case), dl_freq_abs_a_khz);
        throw std::runtime_error(fmt::format(
            "CPlaneGenerator: invalid L_max for freq={}kHz", dl_freq_abs_a_khz));
    }
    cc.ssb_l_max = l_max_result.value();

    cc.prach_config.mu = mu;
    cc.prach_config.num_prach_fd_occasions =
        prach_stat ? prach_stat->nFdmOccasions : 0;
    for (uint8_t fd = 0; fd < cc.prach_config.num_prach_fd_occasions; ++fd) {
        const auto prach_freq_offset = cell.getPrachFreqOffset(fd);
        if (!prach_freq_offset.has_value()) {
            NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
                "CPlaneGenerator: invalid PRACH freq offset index fd={} num_fd={} phy_idx={}",
                fd, cc.prach_config.num_prach_fd_occasions, cell.getIdx());
            throw std::runtime_error(fmt::format(
                "CPlaneGenerator: invalid PRACH freq offset index fd={}", fd));
        }
        cc.prach_config.prach_freq_offsets[fd] = *prach_freq_offset;
    }
    cc.prach_config.sect3_time_offset = cell.getSection3TimeOffset();
    const uint32_t prach_nfft =
        (cell.getPrachSeqLength() == 1) ? 256U : 1024U;
    cc.prach_config.sect3_frame_structure =
        aerial::oran::compute_frame_structure(prach_nfft, mu);
    cc.prach_config.sect3_cp_length = 0;

    aerial::oran::PmiConfig pmi_config{};
    for (const auto& entry : cell.getPmiEntries()) {
        pmi_config.add_entry(entry.pmi_idx, entry.num_ant_ports);
    }
    cc.pmi_config = std::move(pmi_config);

    // Port counts come from eAxC vector sizes, not getTxAnt(): in mMIMO these
    // are layer counts; for 4T4R the eAxC vector size equals nTxAnt so this is
    // byte-identical to the previous getTxAnt() form (asserted in validation).
    const auto& dl_eaxc    = eaxc->pdsch;
    const auto& pusch_eaxc = eaxc->pusch;
    const auto& prach_eaxc = eaxc->prach;
    const auto& srs_eaxc   = eaxc->srs;
    const uint32_t cell_id = cell.getIdx();
    cc.port_mask_config = aerial::oran::PortMaskConfig{
        .bf_enabled        = flags.bf_enabled,
        .precoding_enabled = flags.precoding_enabled,
        .mimo_mode         = mimo_mode,
        .num_ul_ports      = checked_eaxc_count(pusch_eaxc, "UL/PUSCH", cell_id),
        .num_dl_ports      = checked_eaxc_count(dl_eaxc, "DL/PDSCH", cell_id),
        .num_prach_ports   = checked_eaxc_count(prach_eaxc, "PRACH", cell_id),
        .num_srs_ports     = checked_eaxc_count(srs_eaxc, "SRS", cell_id),
    };
    cc.enable_srs = (pdctx->get_enable_srs() != 0u);
    configure_ulpi(cc, cell);

    if (mimo_mode == aerial::oran::MimoMode::MassiveMimo) {
        configure_mmimo(cc, cell, *pdctx, *eaxc);
    }

    const auto& tdd_pattern = cell.getTddSymbolPattern();
    static_assert(aerial::oran::TddSymbolPattern::MAX_SLOTS == cell_tdd_symbol_pattern::kMaxSlots);
    const auto tdd_rows = static_cast<std::size_t>(tdd_pattern.slot_count);
    if (tdd_rows > 0 && tdd_rows <= tdd_pattern.slots.size()) {
        cc.tdd_pattern.slot_count = tdd_pattern.slot_count;
        for (std::size_t i = 0; i < tdd_rows; ++i) {
            const auto& src = tdd_pattern.slots[i];
            cc.tdd_pattern.slots[i] = {
                .dl_start = src.dl_start,
                .dl_symbols = src.dl_symbols,
                .ul_start = src.ul_start,
                .ul_symbols = src.ul_symbols,
            };
        }
    }

    cc.installed = true;
    return cc;
}

std::optional<std::vector<aerial_fh::CplaneSender>> create_cplane_senders(
    aerial_fh::NicHandle nic_handle, oran_pkt_dir direction,
    int num_queues, std::string_view nic_name)
{
    std::vector<aerial_fh::CplaneSender> out;
    out.reserve(num_queues);
    for (int w = 0; w < num_queues; w++) {
        auto sender = aerial_fh::make_cplane_sender(nic_handle, direction);
        if (!sender) {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                "create_cplane_senders: failed for NIC {} dir={} worker {}",
                nic_name, direction, w);
            return std::nullopt;
        }
        out.push_back(*sender);
    }
    return out;
}

template <typename T>
const T* stored_msg_body(const nv::phy_mac_msg_desc* const msg_desc)
{
    if ((msg_desc == nullptr) || (msg_desc->msg_buf == nullptr)) {
        return nullptr;
    }
    static_assert(alignof(T) == 1, "stored_msg_body requires packed FAPI message body type");
    const auto* const payload =
        static_cast<const uint8_t*>(msg_desc->msg_buf) + sizeof(scf_fapi_header_t);
    return aerial::casts::assume_cast<T>(payload);
}

std::size_t stored_msg_body_len(const nv::phy_mac_msg_desc* const msg_desc)
{
    if (msg_desc == nullptr) {
        return 0;
    }
    if (msg_desc->msg_len < (sizeof(scf_fapi_header_t) + sizeof(scf_fapi_body_header_t))) {
        return 0;
    }
    return static_cast<std::size_t>(msg_desc->msg_len - sizeof(scf_fapi_header_t) - sizeof(scf_fapi_body_header_t));
}

[[nodiscard]] Cell* resolve_direct_cplane_cell(PhyDriverCtx* const pdctx, const int msg_cell_id)
{
    if ((pdctx == nullptr) || (msg_cell_id < 0))
    {
        return nullptr;
    }

    Cell* cell = pdctx->getCellByIdx(static_cast<uint32_t>(msg_cell_id));
    if (cell != nullptr)
    {
        return cell;
    }

    return pdctx->getCellByPhyId(static_cast<uint16_t>(msg_cell_id));
}

// Previous slot in the (sfn,slot) ring; wraps slot 0 to the prior frame.
struct SlotPoint {
    uint16_t sfn{};
    uint16_t slot{};
};

[[nodiscard]] SlotPoint previous_slot_point(uint16_t sfn, uint16_t slot,
                                            uint16_t slots_per_frame) noexcept
{
    if (slot != 0) {
        return {.sfn = sfn, .slot = static_cast<uint16_t>(slot - 1)};
    }
    return {.sfn  = static_cast<uint16_t>((sfn + 1024 - 1) % 1024),
            .slot = static_cast<uint16_t>(slots_per_frame - 1)};
}

// Spread mMIMO BFW C-plane TX across the C-plane transmit window
// when the divide-per-cell flag is on. Returns 0 whenever disabled,
// the cell is not part of the current aggregated batch (sm_pos < 0), or the
// batch is empty; also returns 0 on a degenerate T1a window.
[[nodiscard]] uint64_t compute_bfw_cell_stagger_ns(bool     enabled,
                                                   int      sm_pos,
                                                   int      num_cells,
                                                   uint32_t t1a_max_cp_ns,
                                                   uint32_t t1a_min_cp_ns) noexcept
{
    if (!enabled || sm_pos < 0 || num_cells <= 0) {
        return 0U;
    }
    if (t1a_max_cp_ns <= t1a_min_cp_ns) {
        return 0U;
    }
    const uint64_t window_ns = static_cast<uint64_t>(t1a_max_cp_ns - t1a_min_cp_ns);
    return static_cast<uint64_t>(sm_pos) * (window_ns / static_cast<uint64_t>(num_cells));
}

// Absolute give-up time for the prior-slot BFW wait, on the Time::nowNs clock.
// tx_win_start includes tai_offset. Every cell shares this deadline: the GPU
// finishes the whole-cell BFW batch together. Per-cell C-plane TX stagger is
// applied only to tx_window_bfw_start, not here.
[[nodiscard]] t_ns bfwWaitDeadline(const t_ns tx_win_start,
                                   const t_ns tai_offset,
                                   const t_ns backoff) noexcept
{
    return (tx_win_start - tai_offset) - backoff;
}

// BUSY is set at FAPI parse when the coeff chunk is reserved, not when the GPU
// has written the weights. All-FREE means the producer already reclaimed the
// buffers, so this slot is static-only.
[[nodiscard]] bool bfw_coeff_headers_busy(DirectBfwRecordSlot const& records) noexcept
{
    for (auto* header : records.coeff_headers) {
        if (header != nullptr && *header == slot_command_api::BFW_COFF_MEM_BUSY) {
            return true;
        }
    }
    return false;
}

// Single DL/UL policy: attach prior-slot dynamic BFW records only when a header
// is still BUSY *and* wait() reports Ready for that (sfn, slot). On any other
// verdict leave completion_records empty so prepare_* suppresses dynamic SE11
// and still sends the C-plane. wait() is invoked only on the BUSY path.
// Returns true only when records were attached; the caller must then release
// headers at scope exit. A false return leaves the ring entry (and its BUSY
// headers) untouched: the dispatcher is single-shot, there is no retry, but
// prepare_dl/ul_slot_command force-clears any still-BUSY header the next time
// the producer reuses this slot % MAX_BFW_COFF_STORE_INDEX ring index (see
// scf_5g_fapi_phy.cpp), so the buffer self-heals within one ring cycle instead
// of leaking.
template <std::invocable<> WaitFn>
[[nodiscard]] bool attach_prior_slot_bfw_if_ready(aerial::oran::BfwSlotParams& bfw_params,
                                    uint16_t&                 slot_dynamic_beam_id_start,
                                    DirectBfwRecordSlot*      records,
                                    WaitFn&&                  wait,
                                    char const*               pipeline_name,
                                    uint16_t                  current_sfn,
                                    uint16_t                  current_slot,
                                    SlotPoint                 prev,
                                    int                       cell_id)
{
    if (records == nullptr || !bfw_coeff_headers_busy(*records)) {
        return false;
    }
    const auto verdict = std::forward<WaitFn>(wait)();
    if (verdict != nv::BfwGateVerdict::Ready) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "Previous slot {} pipeline is not complete! reason={} "
                   "sfn={} slot={} prev_sfn={} prev_slot={} cell_id={}",
                   pipeline_name,
                   wise_enum::to_string(verdict),
                   current_sfn, current_slot, prev.sfn, prev.slot, cell_id);
        return false;
    }
    bfw_params.completion_records =
        std::span<const aerial::oran::DynamicBfwCompletionRecord>{
            records->completion_records.data(),
            records->completion_records.size()};
    if (records->slot_dynamic_beam_id_start != 0) {
        slot_dynamic_beam_id_start = records->slot_dynamic_beam_id_start;
    }
    return true;
}

// Releases attached prior-slot BFW coefficient headers at scope exit, so a send
// error path cannot leave consumed headers BUSY. Construct with nullptr when
// attach_prior_slot_bfw_if_ready did not attach (non-Ready / not BUSY): those
// headers must stay in the ring. Templated on the impl type so this helper
// never names the private FrameworkCPlaneService::Impl; CTAD at the call site.
template <typename ImplT>
class DirectBfwReleaseGuard final {
public:
    DirectBfwReleaseGuard(ImplT& impl,
                          direct_bfw_direction direction,
                          DirectBfwRecordSlot* records) noexcept
        : impl_(impl), direction_(direction), records_(records) {}

    ~DirectBfwReleaseGuard()
    {
        if (records_ != nullptr) {
            impl_.release_headers(direction_, *records_);
        }
    }

    DirectBfwReleaseGuard(const DirectBfwReleaseGuard&) = delete;
    DirectBfwReleaseGuard& operator=(const DirectBfwReleaseGuard&) = delete;
    DirectBfwReleaseGuard(DirectBfwReleaseGuard&&) = delete;
    DirectBfwReleaseGuard& operator=(DirectBfwReleaseGuard&&) = delete;

private:
    ImplT&               impl_;
    direct_bfw_direction direction_{};
    DirectBfwRecordSlot* records_{};
};

// Allocate chain mbufs to back ext11 BFW chaining and wire them to the packet
// heads via one shared cursor (the count is a slot-level upper bound).
[[nodiscard]] int alloc_cplane_chain_mbufs(aerial_fh::CplaneSender& sender,
                                           std::span<aerial::oran::MBuf> heads,
                                           ChainMbufVec& chain_mbufs,
                                           std::size_t chain_count,
                                           std::size_t& chain_mbufs_used)
{
    chain_mbufs_used = 0;
    chain_mbufs.resize(chain_count);
    if (sender.alloc(chain_mbufs.data(), static_cast<unsigned>(chain_count)) != 0) {
        chain_mbufs.clear();
        return -1;
    }
    aerial::oran::assign_shared_chain_pool(
        heads, std::span<rte_mbuf*>{chain_mbufs.data(), chain_mbufs.size()}, chain_mbufs_used);
    return 0;
}

// Free chain mbufs the serializer never claimed (send() only owns the prefix
// linked into generated packet heads).
void free_unattached_chain_tails(aerial_fh::CplaneSender& sender,
                                 ChainMbufVec& chain_mbufs,
                                 std::size_t chain_mbufs_used)
{
    if (chain_mbufs_used >= chain_mbufs.size()) {
        return;
    }
    sender.free(chain_mbufs.data() + chain_mbufs_used,
                static_cast<unsigned>(chain_mbufs.size() - chain_mbufs_used));
    chain_mbufs.resize(chain_mbufs_used);
}

// Free all head + chain mbufs on the generate error path, where ownership has
// not transferred to TX and ->next links are not trustworthy.
void free_cplane_send_buffers_on_error(aerial_fh::CplaneSender& sender,
                                       CPlaneSendBuffers& bufs)
{
    if (!bufs.mbufs.empty()) {
        sender.free(bufs.mbufs.data(), bufs.mbufs.size());
    }
    if (!bufs.chain_mbufs.empty()) {
        sender.free(bufs.chain_mbufs.data(), bufs.chain_mbufs.size());
        bufs.chain_mbufs.clear();
    }
}

// Publish the PUSCH/PUCCH counts of the UL C-plane prepared under tx_id, stamped with
// the UL_TTI's SFN/slot. Single-section cells, and any failure, stay on the FAPI count.
void publish_ul_order_prbs(const aerial::oran::CPlaneGenerator& cplane_gen,
                           const aerial::oran::CPlaneTransactionId tx_id,
                           const scf_fapi_ul_tti_req_t& ul_tti_msg,
                           const Cell& cell,
                           const int cell_id,
                           SlotMapUl& slot_map_ul,
                           const int sm_pos)
{
    if (cell.getRUType() == ru_type::SINGLE_SECT_MODE) {
        return;
    }
    const auto counts = cplane_gen.summarize_ul_order_prbs(tx_id);
    if (!counts) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} summarize_ul_order_prbs failed: {}; order kernel uses FAPI PRB count",
                   cell_id, counts.error().message());
        return;
    }
    slot_map_ul.publishUlOrderPrbSummary(sm_pos,
                                         UlOrderPrbSummary{
                                                 .pusch_prbs_per_sym = counts->pusch_prbs_per_sym,
                                                 .pucch_prbs_per_sym = counts->pucch_prbs_per_sym,
                                                 .sfn = ul_tti_msg.sfn,
                                                 .slot = ul_tti_msg.slot});
}

} // anonymous namespace

// --------------------------------------------------------------------------
// FrameworkCPlaneService public interface
// --------------------------------------------------------------------------

FrameworkCPlaneService::FrameworkCPlaneService(Config cfg)
    : impl_(std::make_unique<Impl>())
{
    impl_->config = cfg;
    // After EAL/FH (PhyDriverCtx constructs FhProxy first). Independent of
    // cell init()/teardown. Legacy constructs this with enabled=false.
    if (impl_->config.enabled) {
        aerial::oran::MBuf::initialize_timestamp_offsets();
    }
}

FrameworkCPlaneService::~FrameworkCPlaneService() = default;

bool FrameworkCPlaneService::is_active() const
{
    return impl_ && impl_->shell_ready_.load(std::memory_order_relaxed);
}

std::optional<std::size_t> FrameworkCPlaneService::resolve_cell_index(uint32_t phy_id) const
{
    if (!impl_) {
        return std::nullopt;
    }
    auto it = impl_->cell_index_by_phy_id.find(phy_id);
    if (it == impl_->cell_index_by_phy_id.end()) {
        return std::nullopt;
    }
    return it->second;
}

void FrameworkCPlaneService::on_cell_start(const Cell& cell)
{
    if (!is_active()) {
        return;
    }
    // Defer the BFW sent-flag reset to the cell's next send: a send may still
    // be inside the cell here, and only the send path writes the flags.
    if (const auto cell_index = resolve_cell_index(cell.getIdx())) {
        impl_->cell_replace_[*cell_index].bfw_reset_pending.store(true, std::memory_order_release);
    }
}

int FrameworkCPlaneService::record_bfw_cvi(const uint16_t cell_id,
                                           const direct_bfw_cvi_record& record)
{
    if (!impl_) {
        return -1;
    }
    return impl_->record_bfw_cvi(cell_id, record);
}

int FrameworkCPlaneService::ensure_shell(PhyDriverCtx* pdctx)
{
    if (!impl_->config.enabled) {
        return 0;
    }
    if (impl_->shell_ready_.load(std::memory_order_acquire)) {
        return 0;
    }

    const auto cells = pdctx->getSortedCells();
    if (cells.empty()) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::ensure_shell: no cells configured");
        return -1;
    }
    if (cells.size() > Impl::kMaxReplaceCells) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::ensure_shell: {} cells exceeds {}",
            cells.size(), Impl::kMaxReplaceCells);
        return -1;
    }

    const MemtraceDisableScope md{}; // shell allocations

    aerial::oran::CPlaneGeneratorConfig config{};
    config.max_concurrent_transactions = pdctx->getCplaneMaxConcurrentTransactions();
    config.max_dynamic_bfw_groups_per_slot = slot_command_api::MAX_DL_UL_BF_UE_GROUPS;
    config.cells.resize(cells.size());
    for (auto& cell_config : config.cells) {
        cell_config.installed = false;
    }
    const std::size_t max_concurrent_transactions = config.max_concurrent_transactions;

    try {
        impl_->cplane_gen = std::make_unique<aerial::oran::CPlaneGenerator>(std::move(config));
    } catch (const std::exception& e) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::ensure_shell: failed to construct C-plane generator: {}",
            e.what());
        impl_->cplane_gen.reset();
        return -1;
    } catch (...) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::ensure_shell: failed to construct C-plane generator: unknown exception");
        impl_->cplane_gen.reset();
        return -1;
    }
    impl_->max_concurrent_transactions = max_concurrent_transactions;
    NVLOGC_FMT(TAG,
               "CPlaneGenerator shell constructed with {} uninstalled cell(s), max_concurrent_transactions={}",
               cells.size(),
               impl_->max_concurrent_transactions);

    impl_->cell_index_by_phy_id.clear();
    for (std::size_t i = 0; i < cells.size(); ++i) {
        impl_->cell_index_by_phy_id[cells[i]->getIdx()] = i;
    }

    FhProxy* fhproxy = pdctx->getFhProxy();
    auto nic_list = fhproxy->getNicList();

    // Sender slots hold a default CplaneSender (no TX queue) until the cell's
    // first install_cell() creates its queue.
    impl_->dl_senders.resize(nic_list.size());
    impl_->ul_senders.resize(nic_list.size());
    for (std::size_t nic_idx = 0; nic_idx < nic_list.size(); nic_idx++) {
        impl_->dl_senders[nic_idx].resize(cells.size());
        impl_->ul_senders[nic_idx].resize(cells.size());
    }
    impl_->dl_sender_state_.resize(cells.size());
    impl_->ul_sender_state_.resize(cells.size());

    // A cell's BFW rings are allocated on its first install; null until then.
    impl_->dl_bfw_records_.resize(cells.size());
    impl_->ul_bfw_records_.resize(cells.size());
    impl_->replace_cell_count_ = cells.size();

    // One send-scratch slot per concurrent transaction id; reused every slot.
    impl_->send_buffers_.resize(impl_->max_concurrent_transactions);

    impl_->pdctx = pdctx;
    impl_->shell_ready_.store(true, std::memory_order_release);
    return 0;
}

int FrameworkCPlaneService::install_cell(PhyDriverCtx* pdctx,
                                         Cell* cell,
                                         const CplaneBeamformingFlags flags)
{
    if (!impl_->config.enabled) {
        return 0;
    }
    if (ensure_shell(pdctx) != 0) {
        return -1;
    }
    if (cell == nullptr) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::install_cell: null cell");
        return -1;
    }
    const auto it = impl_->cell_index_by_phy_id.find(cell->getIdx());
    if (it == impl_->cell_index_by_phy_id.end()) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::install_cell: cell {} is not in the sorted cell list",
            cell->getIdx());
        return -1;
    }
    const std::size_t index = it->second;

    const MemtraceDisableScope md{}; // queue and ring allocations

    aerial::oran::CPlaneGeneratorCellConfig cc{};
    try {
        cc = build_one_cell_config(pdctx, *cell, flags, to_oran_mimo_mode(*pdctx), nullptr);
    } catch (const std::exception& e) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::install_cell: cell {} config build failed: {}",
            cell->getIdx(), e.what());
        return -1;
    }

    using SenderState = Impl::CplaneSenderState;
    FhProxy* fhproxy = pdctx->getFhProxy();
    auto nic_list = fhproxy->getNicList();
    const std::string nic_name = cell->getNicName();
    const auto nic_it = std::ranges::find(nic_list, nic_name);
    if (nic_it == nic_list.end()) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
            "FrameworkCPlaneService::install_cell: cell {} queue not created: NIC {} is not registered",
            cell->getIdx(), nic_name);
        return -1;
    }
    const auto desired_nic_idx =
        static_cast<std::size_t>(std::distance(nic_list.begin(), nic_it));
    if (desired_nic_idx >= impl_->dl_senders.size()) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
            "FrameworkCPlaneService::install_cell: cell {} queue not created: bad desired nic_index={}",
            cell->getIdx(), desired_nic_idx);
        return -1;
    }

    const bool first_install =
        impl_->dl_sender_state_[index] == SenderState::Empty &&
        impl_->ul_sender_state_[index] == SenderState::Empty;
    const int current_nic_index = cell->getCplaneNicIndex();
    const bool nic_changed =
        !first_install &&
        ((current_nic_index < 0) ||
         (static_cast<std::size_t>(current_nic_index) != desired_nic_idx));

    // Allocate C-plane TXQs only on the cell's selected NIC. Creating spare
    // senders on other NICs at first_install can consume queues that cells
    // assigned to those NICs need; create those on demand when nic_changed.
    auto ensure_senders_on_nic = [&](std::size_t nic_idx) -> int {
        auto nic_handle = fhproxy->getNic(nic_list[nic_idx]);
        bool created_dl = false;
        if (impl_->dl_senders[nic_idx][index].empty()) {
            auto dl = create_cplane_senders(nic_handle, DIRECTION_DOWNLINK, 1, nic_list[nic_idx]);
            if (!dl) {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                    "FrameworkCPlaneService::install_cell: cell {} DL queue not created on NIC {}",
                    cell->getIdx(), nic_list[nic_idx]);
                return -1;
            }
            impl_->dl_senders[nic_idx][index] = dl->front();
            created_dl = true;
        }
        if (impl_->ul_senders[nic_idx][index].empty()) {
            auto ul = create_cplane_senders(nic_handle, DIRECTION_UPLINK, 1, nic_list[nic_idx]);
            if (!ul) {
                if (created_dl) {
                    impl_->dl_senders[nic_idx][index].release(nic_handle);
                }
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                    "FrameworkCPlaneService::install_cell: cell {} UL queue not created on NIC {}",
                    cell->getIdx(), nic_list[nic_idx]);
                return -1;
            }
            impl_->ul_senders[nic_idx][index] = ul->front();
        }
        return 0;
    };

    // Snapshot emptiness so a failed replace_cell can release only senders
    // created by this attempt (not ones left from a prior successful warm path).
    const bool dest_dl_was_empty = impl_->dl_senders[desired_nic_idx][index].empty();
    const bool dest_ul_was_empty = impl_->ul_senders[desired_nic_idx][index].empty();

    if (first_install || nic_changed) {
        if (ensure_senders_on_nic(desired_nic_idx) != 0) {
            return -1;
        }
        if (first_install) {
            NVLOGC_FMT(TAG,
                "FrameworkCPlaneService::install_cell: cell {} C-plane queues ready on active NIC {}",
                cell->getIdx(), nic_list[desired_nic_idx]);
        } else {
            NVLOGC_FMT(TAG,
                "FrameworkCPlaneService::install_cell: cell {} C-plane active NIC {} -> {} (index {} -> {})",
                cell->getIdx(),
                (current_nic_index >= 0 && static_cast<std::size_t>(current_nic_index) < nic_list.size())
                    ? nic_list[static_cast<std::size_t>(current_nic_index)]
                    : std::string{"<invalid>"},
                nic_list[desired_nic_idx],
                current_nic_index, desired_nic_idx);
        }
    }

    auto release_dest_senders_created_this_attempt = [&]() {
        if (!(first_install || nic_changed)) {
            return;
        }
        auto nic_handle = fhproxy->getNic(nic_list[desired_nic_idx]);
        if (dest_dl_was_empty && !impl_->dl_senders[desired_nic_idx][index].empty()) {
            impl_->dl_senders[desired_nic_idx][index].release(nic_handle);
        }
        if (dest_ul_was_empty && !impl_->ul_senders[desired_nic_idx][index].empty()) {
            impl_->ul_senders[desired_nic_idx][index].release(nic_handle);
        }
    };

    // Publish the active C-plane NIC index only after replace_cell commits, so a
    // generator failure leaves send_*_cplane on the previous binding.
    try {
        impl_->cplane_gen->replace_cell(index, std::move(cc));
        if (pdctx->getmMIMO_enable()) {
            // Allocate into locals and commit only after both exist. A throw on the
            // second allocation must not leave one ring installed, or the retry
            // would treat the pair as done.
            std::unique_ptr<Impl::BfwRing> new_dl;
            std::unique_ptr<Impl::BfwRing> new_ul;
            if (impl_->dl_bfw_records_[index] == nullptr) {
                new_dl = std::make_unique<Impl::BfwRing>();
            }
            if (impl_->ul_bfw_records_[index] == nullptr) {
                new_ul = std::make_unique<Impl::BfwRing>();
            }
            if (new_dl) {
                impl_->dl_bfw_records_[index] = std::move(new_dl);
            }
            if (new_ul) {
                impl_->ul_bfw_records_[index] = std::move(new_ul);
            }
        }
    } catch (const std::exception& e) {
        release_dest_senders_created_this_attempt();
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::install_cell: cell {} install failed: {}",
            cell->getIdx(), e.what());
        return -1;
    }

    if (first_install || nic_changed) {
        cell->setCplaneNicIndex(static_cast<int>(desired_nic_idx));
        impl_->dl_sender_state_[index] = SenderState::Live;
        impl_->ul_sender_state_[index] = SenderState::Live;
        // try_reinstall_cell waits for users==0, so returning the previous NIC's
        // TXQs to its free pool here cannot race an in-flight C-plane send.
        if (nic_changed && current_nic_index >= 0 &&
            static_cast<std::size_t>(current_nic_index) < nic_list.size() &&
            static_cast<std::size_t>(current_nic_index) != desired_nic_idx) {
            auto old_nic = fhproxy->getNic(nic_list[static_cast<std::size_t>(current_nic_index)]);
            impl_->dl_senders[static_cast<std::size_t>(current_nic_index)][index].release(old_nic);
            impl_->ul_senders[static_cast<std::size_t>(current_nic_index)][index].release(old_nic);
        }
    }

    impl_->bf_enabled_ = flags.bf_enabled;
    impl_->precoding_enabled_ = flags.precoding_enabled;
    // Release: pairs with the acquire loads in preview_eaxc_update() and
    // try_reinstall_cell().
    impl_->cell_replace_[index].installed.store(true, std::memory_order_release);
    return 0;
}

std::uint64_t FrameworkCPlaneService::Impl::replace_bit(const std::size_t index) noexcept
{
    if (index >= kMaxReplaceCells) {
        return 0ULL;
    }
    return std::uint64_t{1} << index;
}

bool FrameworkCPlaneService::Impl::try_begin_use(const std::size_t index) noexcept
{
    if (index >= replace_cell_count_) {
        return true;
    }
    cell_replace_[index].users.fetch_add(1, std::memory_order_seq_cst);
    // seq_cst pairs with arm_replace's skip_sends store and try_reinstall_cell's
    // users load. An acquire load can miss that store after users was observed
    // as zero, and then run alongside install_cell().
    if (cell_replace_[index].skip_sends.load(std::memory_order_seq_cst)) {
        cell_replace_[index].users.fetch_sub(1, std::memory_order_release);
        return false;
    }
    return true;
}

void FrameworkCPlaneService::Impl::end_use(const std::size_t index) noexcept
{
    if (index >= replace_cell_count_) {
        return;
    }
    cell_replace_[index].users.fetch_sub(1, std::memory_order_release);
}

int FrameworkCPlaneService::preview_eaxc_update(
    PhyDriverCtx* pdctx,
    Cell* cell,
    const std::unordered_map<int, std::vector<uint16_t>>& proposed)
{
    if (!impl_->config.enabled || pdctx == nullptr || cell == nullptr ||
        !impl_->shell_ready_.load(std::memory_order_acquire)) {
        return 0;
    }
    const auto it = impl_->cell_index_by_phy_id.find(cell->getIdx());
    if (it == impl_->cell_index_by_phy_id.end()) {
        return 0;
    }
    // Acquire: pairs with the release in install_cell(). A cell without its
    // first CONFIG has no PHY settings, so the build would reject any list.
    // Accept the lists; the cell's first install_cell() validates them.
    if (!impl_->cell_replace_[it->second].installed.load(std::memory_order_acquire)) {
        return 0;
    }

    Cell::EaxcSnapshot snap{};
    if (const auto* current = cell->eaxc_snapshot()) {
        snap = *current;
    }
    for (const auto& [channel, ids] : proposed) {
        const auto ch = static_cast<slot_command_api::channel_type>(channel);
        if (ch == slot_command_api::channel_type::PDSCH) {
            snap.pdsch = ids;
        } else if (ch == slot_command_api::channel_type::PUSCH) {
            snap.pusch = ids;
        } else if (ch == slot_command_api::channel_type::PUCCH) {
            snap.pucch = ids;
        } else if (ch == slot_command_api::channel_type::PRACH) {
            snap.prach = ids;
        } else if (ch == slot_command_api::channel_type::SRS) {
            snap.srs = ids;
        }
    }

    try {
        (void)build_one_cell_config(pdctx, *cell, CplaneBeamformingFlags{
                .bf_enabled = impl_->bf_enabled_,
                .precoding_enabled = impl_->precoding_enabled_},
            to_oran_mimo_mode(*pdctx), &snap);
    } catch (const std::exception& e) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::preview_eaxc_update: cell {} rejected: {}",
            cell->getIdx(), e.what());
        return -1;
    }
    return 0;
}

int FrameworkCPlaneService::arm_replace(Cell* cell)
{
    if (!impl_->config.enabled) {
        return 0;
    }
    // OAM eAxC update can run before the first FAPI CONFIG builds the shell
    // (preview_eaxc_update accepts that case the same way). The lists are
    // already on the Cell; the first install_cell() reads them. There is no
    // generator slot to arm, and returning an error here does not roll the
    // fronthaul update back.
    if (!impl_->shell_ready_.load(std::memory_order_acquire)) {
        return 0;
    }
    if (cell == nullptr) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::arm_replace: null cell");
        return -1;
    }
    const auto it = impl_->cell_index_by_phy_id.find(cell->getIdx());
    if (it == impl_->cell_index_by_phy_id.end()) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::arm_replace: cell {} is not in the sorted cell list",
            cell->getIdx());
        return -1;
    }
    const auto index = it->second;
    const auto bit = Impl::replace_bit(index);
    if (bit == 0ULL) {
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::arm_replace: cell index {} is past {}",
            index, Impl::kMaxReplaceCells);
        return -1;
    }
    // skip_sends first so CellUseGuard stays closed across the rest of the arm.
    // Pending is published before blocked is cleared. Held with the commit
    // path in try_reinstall_cell so those stores cannot interleave.
    {
        std::lock_guard<std::mutex> lock(impl_->replace_state_mu_);
        auto& state = impl_->cell_replace_[index];
        state.skip_sends.store(true, std::memory_order_seq_cst);
        state.install_failures.store(0, std::memory_order_release);
        state.generation.fetch_add(1, std::memory_order_seq_cst);
        impl_->replace_pending_.fetch_or(bit, std::memory_order_seq_cst);
        state.blocked.store(false, std::memory_order_release);
    }
    return 0;
}

CplaneReplaceResult FrameworkCPlaneService::try_reinstall_cell(PhyDriverCtx* pdctx, Cell* cell)
{
    if (!impl_->config.enabled) {
        return CplaneReplaceResult::Committed;
    }
    if (cell == nullptr || !impl_->shell_ready_.load(std::memory_order_acquire)) {
        return CplaneReplaceResult::Failed;
    }
    const auto it = impl_->cell_index_by_phy_id.find(cell->getIdx());
    if (it == impl_->cell_index_by_phy_id.end()) {
        return CplaneReplaceResult::Failed;
    }
    const auto index = it->second;
    const auto bit = Impl::replace_bit(index);
    if (bit == 0ULL) {
        return CplaneReplaceResult::Failed;
    }
    if ((impl_->replace_pending_.load(std::memory_order_seq_cst) & bit) == 0ULL) {
        return CplaneReplaceResult::Committed;
    }
    // No generator slot yet. Drop the arm: the cell's first install_cell()
    // reads the current Cell state, which includes what the arming caller
    // stored. Both run on nonslot_lp, so a first install is never in progress
    // here. Acquire pairs with the release in install_cell().
    if (!impl_->cell_replace_[index].installed.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(impl_->replace_state_mu_);
        impl_->replace_pending_.fetch_and(~bit, std::memory_order_seq_cst);
        impl_->cell_replace_[index].skip_sends.store(false, std::memory_order_seq_cst);
        return CplaneReplaceResult::Committed;
    }
    if (impl_->cell_replace_[index].users.load(std::memory_order_seq_cst) != 0U) {
        return CplaneReplaceResult::Busy;
    }
    const auto built_from = impl_->cell_replace_[index].generation.load(std::memory_order_seq_cst);
    const int rc = install_cell(pdctx, cell, CplaneBeamformingFlags{
            .bf_enabled = impl_->bf_enabled_,
            .precoding_enabled = impl_->precoding_enabled_});
    // An arm during install already rebound flows and bumped generation. Leave
    // the pending bit set so a send cannot use the snapshot this install read.
    if (impl_->cell_replace_[index].generation.load(std::memory_order_seq_cst) != built_from) {
        return CplaneReplaceResult::Busy;
    }
    // OAM may already have moved Cell NIC/SA. On install failure keep C-plane
    // skipped (skip_sends stays set) but bound Busy retries so SLOT.indication
    // does not republish forever. After the budget, enter terminal blocked
    // until the next arm_replace(). The lock covers the generation check and
    // the pending/blocked stores so a newer arm is not dropped.
    if (rc != 0) {
        std::uint32_t failures = 0;
        {
            std::lock_guard<std::mutex> lock(impl_->replace_state_mu_);
            auto& state = impl_->cell_replace_[index];
            if (state.generation.load(std::memory_order_seq_cst) != built_from) {
                return CplaneReplaceResult::Busy;
            }
            failures = state.install_failures.fetch_add(1, std::memory_order_seq_cst) + 1U;
            if (failures >= Impl::kMaxInstallRetries) {
                state.blocked.store(true, std::memory_order_release);
                impl_->replace_pending_.fetch_and(~bit, std::memory_order_seq_cst);
            }
        }
        if (failures < Impl::kMaxInstallRetries) {
            NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
                "FrameworkCPlaneService::try_reinstall_cell: cell {} install failed "
                "({}/{}); leaving replace pending for retry",
                cell->getIdx(), failures, Impl::kMaxInstallRetries);
            return CplaneReplaceResult::Busy;
        }
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT,
            "FrameworkCPlaneService::try_reinstall_cell: cell {} install failed "
            "{} times; blocking C-plane until next arm_replace",
            cell->getIdx(), failures);
        return CplaneReplaceResult::Failed;
    }
    {
        std::lock_guard<std::mutex> lock(impl_->replace_state_mu_);
        auto& state = impl_->cell_replace_[index];
        if (state.generation.load(std::memory_order_seq_cst) != built_from) {
            return CplaneReplaceResult::Busy;
        }
        state.install_failures.store(0, std::memory_order_release);
        state.blocked.store(false, std::memory_order_release);
        impl_->replace_pending_.fetch_and(~bit, std::memory_order_seq_cst);
        state.skip_sends.store(false, std::memory_order_seq_cst);
    }
    return CplaneReplaceResult::Committed;
}

std::uint64_t FrameworkCPlaneService::replace_pending() const noexcept
{
    return impl_ ? impl_->replace_pending_.load(std::memory_order_acquire) : 0ULL;
}

bool FrameworkCPlaneService::bf_enabled() const
{
    return impl_ && impl_->bf_enabled_;
}

bool FrameworkCPlaneService::precoding_enabled() const
{
    return impl_ && impl_->precoding_enabled_;
}

int FrameworkCPlaneService::init(PhyDriverCtx* pdctx,
                                 const std::vector<Cell*>& cells,
                                 bool bf_enabled,
                                 bool precoding_enabled)
{
    if (!impl_->config.enabled) {
        return 0;
    }
    if (ensure_shell(pdctx) != 0) {
        return -1;
    }
    for (Cell* cell : cells) {
        if (install_cell(pdctx, cell, CplaneBeamformingFlags{
                .bf_enabled = bf_enabled,
                .precoding_enabled = precoding_enabled}) != 0) {
            return -1;
        }
    }
    return 0;
}

FrameworkCPlaneService::Impl::CellUseGuard::CellUseGuard(Impl& impl, const std::size_t index) noexcept
    : impl_(&impl), index_(index), held_(impl.try_begin_use(index))
{
}

FrameworkCPlaneService::Impl::CellUseGuard::~CellUseGuard()
{
    if (held_) {
        impl_->end_use(index_);
    }
}

// --------------------------------------------------------------------------
// send_dl_cplane — extracted from PhyDriverCtx::sendDlCPlaneFromStoredMsg
// Thread-safety: send scratch is per-transaction (impl_->send_buffers_[tx_id]);
// the tx_id is the concurrency token, so each in-flight call owns its slot.
// --------------------------------------------------------------------------

int FrameworkCPlaneService::send_dl_cplane(const nv::phy_mac_msg_desc* const dl_tti,
                                           const nv::phy_mac_msg_desc* const ul_dci,
                                           std::size_t transaction_id,
                                           SlotMapDl* slot_map_dl)
{
    const int early_cell_id = (dl_tti != nullptr) ? dl_tti->cell_id : ((ul_dci != nullptr) ? ul_dci->cell_id : -1);

    if (!impl_->cplane_gen) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} EARLY_EXIT cplane_gen=null", early_cell_id);
        return -1;
    }
    if (transaction_id >= impl_->max_concurrent_transactions) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} EARLY_EXIT tx_id={} out of range [0,{})",
                   early_cell_id, transaction_id, impl_->max_concurrent_transactions);
        return -1;
    }
    if (slot_map_dl == nullptr) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} EARLY_EXIT slot_map=null", early_cell_id);
        return -1;
    }

    const int cell_id = (dl_tti != nullptr) ? dl_tti->cell_id : ((ul_dci != nullptr) ? ul_dci->cell_id : -1);
    if (cell_id < 0) {
        NVLOGW_FMT(TAG, "[DL_CP_SEND] EARLY_EXIT cell_id<0 ({})", cell_id);
        return 1;
    }
    int sm_pos = -1;
    for (int cell_idx = 0, num_cells = static_cast<int>(slot_map_dl->aggr_cell_list.size());
         cell_idx < num_cells; ++cell_idx) {
        if (slot_map_dl->aggr_cell_list[cell_idx] &&
            slot_map_dl->aggr_cell_list[cell_idx]->getIdx() == static_cast<uint32_t>(cell_id)) {
            sm_pos = cell_idx;
            break;
        }
    }

    if (sm_pos >= 0) {
        slot_map_dl->timings.start_t_dl_cplane[sm_pos] = Time::nowNs();
    }

    // Signal peer-ready on every exit once sm_pos is known (including failures).
    // Prefer U-plane progress over waitPeerUpdateDone hanging on a partial send.
    struct DirectDlPeerReadyGuard {
        SlotMapDl* slot_map{};
        int sm_pos{-1};
        bool signaled{false};

        DirectDlPeerReadyGuard(SlotMapDl* map, int pos) noexcept
            : slot_map(map), sm_pos(pos) {}

        ~DirectDlPeerReadyGuard() { signal(); }

        DirectDlPeerReadyGuard(const DirectDlPeerReadyGuard&) = delete;
        DirectDlPeerReadyGuard& operator=(const DirectDlPeerReadyGuard&) = delete;
        DirectDlPeerReadyGuard(DirectDlPeerReadyGuard&&) = delete;
        DirectDlPeerReadyGuard& operator=(DirectDlPeerReadyGuard&&) = delete;

        void signal()
        {
            if (signaled || slot_map == nullptr || sm_pos < 0) {
                return;
            }
            slot_map->timings.end_t_dl_cplane[sm_pos] = Time::nowNs();
            if (slot_map->aggr_slot_info[sm_pos]) {
                slot_map->aggr_slot_info[sm_pos]->section_id_ready.store(true);
            }
            slot_map->atom_dl_cplane_info_for_uplane_rdy_count.fetch_add(1);
            signaled = true;
        }
    };
    DirectDlPeerReadyGuard peer_ready_guard{slot_map_dl, sm_pos};

    Cell* cell = resolve_direct_cplane_cell(impl_->pdctx, cell_id);
    if (cell == nullptr) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} EARLY_EXIT cell=null (resolve failed)", cell_id);
        return -1;
    }

    const auto it = impl_->cell_index_by_phy_id.find(cell->getIdx());
    if (it == impl_->cell_index_by_phy_id.end()) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} getIdx={} NOT FOUND in cell_index_by_phy_id",
                   cell_id, cell->getIdx());
        return -1;
    }
    const std::size_t cell_index = it->second;
    const Impl::CellUseGuard cell_use{*impl_, cell_index};
    if (!cell_use) {
        return SEND_CPLANE_SKIPPED;
    }

    const bool single_section_mode = (cell->getRUType() == ru_type::SINGLE_SECT_MODE);
    const int64_t tti_ns = static_cast<int64_t>(Cell::getTtiNsFromMu(cell->getMu()));
    const int64_t tai_offset = static_cast<int64_t>(AppConfig::getInstance().getTaiOffset());

    PartialUplaneSlotInfo_t* partial_info = nullptr;
    UplaneConversionParams conv_params{};
    DLOutputBuffer* dlbuf = nullptr;
    if (sm_pos >= 0 && sm_pos < static_cast<int>(slot_map_dl->aggr_dlbuf_list.size())) {
        dlbuf = slot_map_dl->aggr_dlbuf_list[sm_pos];
    }
    // setupUPlaneGpuComm touches the GPU U-plane TXQ (doca timestamps). Do it
    // after prepare_dl so a contended TXQ cannot hide a BFW/prepare hang, and
    // so FAPI convert can finish without waiting on the previous slot's GPU TX.

    const int64_t tx_win_start = slot_map_dl->getSlotRefTs().count()
                                 + (tti_ns * static_cast<int64_t>(cell->getSlotAhead()))
                                 - static_cast<int64_t>(cell->getTcpAdvDlNs())
                                 - static_cast<int64_t>(cell->getT1aMaxUpNs())
                                 + tai_offset;
    const int64_t tx_win_end = tx_win_start
                               + (static_cast<int64_t>(cell->getT1aMaxCpDlNs())
                                  - static_cast<int64_t>(cell->getT1aMinCpDlNs()));
    if ((tx_win_start < 0) || (tx_win_end < 0)) {
        return -1;
    }

    // Reject this slot if we have already missed (or are about to miss) the DL
    // C-plane timing window. Threshold is yaml-driven via sendCPlane_timing_error_th_ns 
    // (default 0 disables).
    //   - tx_win_start already includes tai_offset; 
    //   - On miss, zero partial_info to mirror this function's existing
    //     post-failure cleanup (lines for prepare_dl-failed / no-packets /
    //     convert-failed). Downstream GPU comm Tx tolerates an all-zero
    //     partial_info: host-side dispatcher skips per-symbol copies when
    //     max_pkts == 0 (gpu_comm.cpp), and the pre_prepare / prepare_send
    //     kernels early-exit on num_messages == 0 / tot_pkts == 0
    //     (gpu_comm_doca.cu). This is the same zero-state the FH driver
    //     itself seeds in setupUPlaneGpuComm (peer.cpp).
    const int dl_timing_ret = impl_->pdctx->getFhProxy()->sendCPlane_timingCheck(
        t_ns(tx_win_start - tai_offset), t_ns(0), DIRECTION_DOWNLINK);
    if (dl_timing_ret != SEND_CPLANE_NO_ERROR) {
        if (partial_info) {
            reset_partial_uplane_preserving_modcomp_backing(partial_info);
        }
        const auto dl_slot_ind = slot_map_dl->getSlot3GPP();
        NVLOGW_FMT(TAG,
                   "[DL_CP_SEND] sfn={} slot={} cell_id={} sm_pos={} TIMING SKIP ret={}",
                   dl_slot_ind.sfn_, dl_slot_ind.slot_,
                   cell_id, sm_pos, dl_timing_ret);
        return dl_timing_ret;
    }

    const auto* const dl_tti_msg = (dl_tti != nullptr) ? stored_msg_body<scf_fapi_dl_tti_req_t>(dl_tti) : nullptr;
    const auto* const ul_dci_msg = (ul_dci != nullptr) ? stored_msg_body<scf_fapi_ul_dci_t>(ul_dci) : nullptr;
    const std::size_t dl_tti_len = stored_msg_body_len(dl_tti);
    const std::size_t ul_dci_len = stored_msg_body_len(ul_dci);
    if ((dl_tti_msg == nullptr) && (ul_dci_msg == nullptr)) {
        return 1;
    }

    scf_fapi_dl_tti_req_t empty_dl_tti{};
    scf_fapi_ul_dci_t empty_ul_dci{};
    const auto* dl_msg = (dl_tti_msg != nullptr) ? dl_tti_msg : &empty_dl_tti;
    const auto* ul_msg = (ul_dci_msg != nullptr) ? ul_dci_msg : &empty_ul_dci;

    // Per-cell BFW C-plane TX offset inside the C-plane window (divide-per-cell).
    // Not folded into the completion wait: the GPU finishes the whole-cell BFW
    // batch together, so every cell shares one deadline.
    const uint64_t bfw_stagger_ns = compute_bfw_cell_stagger_ns(
        impl_->pdctx->getmMIMO_enable()
            && impl_->pdctx->getFhProxy()->getDlcBfwEnableDividePerCell(),
        sm_pos,
        slot_map_dl->getNumCells(),
        cell->getT1aMaxCpDlNs(),
        cell->getT1aMinCpDlNs());

    // mMIMO: bind the prior-slot DL BFW completions for this slot. 4T4R leaves
    // bfw_params default-empty (no dynamic BFW, no chaining), byte-identical.
    // The CUDA completion events are indexed by µ=1 slot (SLOTS_PER_FRAME = 20).
    aerial::oran::BfwSlotParams bfw_params{};
    DirectBfwRecordSlot* bfw_records = nullptr;
    bool bfw_records_attached = false;
    if (impl_->pdctx->getmMIMO_enable()) {
        if (impl_->cell_replace_[cell_index].bfw_reset_pending.exchange(
                    false, std::memory_order_acq_rel)) {
            impl_->cplane_gen->reset_bfw_sent_flags(cell_index);
        }
        const auto dl_slot_ind = slot_map_dl->getSlot3GPP();
        const auto slots_per_frame = static_cast<uint16_t>(10U * (1U << cell->getMu()));
        const auto prev = previous_slot_point(dl_slot_ind.sfn_, dl_slot_ind.slot_, slots_per_frame);
        bfw_records = impl_->records_for_slot(static_cast<uint16_t>(cell_index),
                                              direct_bfw_direction::dl, prev.sfn, prev.slot);
        // Seed from slot-map offset (legacy sendDlCPlaneDirect path); override when
        // prior-slot BFW records carry a non-zero absolute base.
        uint16_t slot_dynamic_beam_id_start =
            static_cast<uint16_t>(slot_map_dl->getDynBeamIdOffset());
        bfw_records_attached = attach_prior_slot_bfw_if_ready(
            bfw_params,
            slot_dynamic_beam_id_start,
            bfw_records,
            [&] {
                return impl_->pdctx->waitDlBFWCompletion(
                    prev.sfn, static_cast<int>(prev.slot),
                    bfwWaitDeadline(
                        t_ns(tx_win_start), t_ns(tai_offset),
                        t_ns(impl_->pdctx->getSendCPlane_dlbfw_backoff_th_ns())));
            },
            "DLBFW",
            dl_slot_ind.sfn_,
            dl_slot_ind.slot_,
            prev,
            cell_id);
        bfw_params.slot_dynamic_beam_id_start = slot_dynamic_beam_id_start;
        bfw_params.chaining_enabled =
            impl_->pdctx->getFhProxy()->getBfwCPlaneChainingMode() !=
            aerial_fh::BfwCplaneChainingMode::NO_CHAINING;
    }
    // Release headers only when they were attached (Ready). A non-Ready wait
    // leaves the ring entry BUSY so a later retry can still consume it.
    DirectBfwReleaseGuard bfw_guard{
        *impl_,
        direct_bfw_direction::dl,
        bfw_records_attached ? bfw_records : nullptr};

    const aerial::oran::OranTxWindows tx_windows{
        .tx_window_start = static_cast<uint64_t>(tx_win_start),
        .tx_window_bfw_start = static_cast<uint64_t>(tx_win_start) + bfw_stagger_ns,
        .tx_window_end = static_cast<uint64_t>(tx_win_end),
    };
    const auto section_mode = single_section_mode ? aerial::oran::RuSectionMode::SingleSection
                                                  : aerial::oran::RuSectionMode::MultiSection;
    const auto section = aerial::oran::section_span_for_ru(
        section_mode,
        impl_->cplane_gen->tdd_pattern(cell_index),
        slot_map_dl->getSlot3GPP().slot_,
        aerial::oran::SectionDirection::Downlink);
    aerial::oran::RuConfig ru_config{
        .section_mode = section_mode,
        .section = section,
    };
    if (impl_->pdctx->getmMIMO_enable()) {
        if (const auto dl_compression = to_oran_dl_compression(cell->getDLCompMeth())) {
            ru_config.dl_compression_method = *dl_compression;
        }
    }
    const auto tx_id = aerial::oran::CPlaneTransactionId{transaction_id};

    auto pkt_count = impl_->cplane_gen->prepare_dl(
        tx_id,
        aerial::oran::CPlaneDlRequestView{
            .dl_tti = *dl_msg,
            .dl_body_len = dl_tti_len,
            .ul_dci = *ul_msg,
            .ul_dci_body_len = ul_dci_len,
        },
        cell_index,
        tx_windows,
        ru_config,
        bfw_params);
    if (!pkt_count) {
        if (partial_info) {
            reset_partial_uplane_preserving_modcomp_backing(partial_info);
        }
        const auto ec = pkt_count.error();
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} EARLY_EXIT prepare_dl failed: value={}",
                   cell_id, ec.value());
        return -1;
    }
    if (pkt_count->num_packets == 0) {
        if (partial_info) {
            reset_partial_uplane_preserving_modcomp_backing(partial_info);
        }
        NVLOGW_FMT(TAG, "[DL_CP_SEND] cell_id={} EARLY_EXIT prepare_dl returned no packets", cell_id);
        return 0;
    }

    if (dlbuf != nullptr) {
        FhProxy* fhproxy = impl_->pdctx->getFhProxy();
        auto slot_ind = slot_map_dl->getSlot3GPP();
        auto slot_oran_ind = slot_command_api::to_oran_slot_format(slot_ind);
        bool commViaCpu = impl_->pdctx->gpuCommEnabledViaCpu();

        t_ns start_tx = slot_map_dl->getSlotRefTs()
            + t_ns(tti_ns * static_cast<int64_t>(cell->getSlotAhead()))
            - t_ns(static_cast<int64_t>(cell->getT1aMaxUpNs()))
            + t_ns(tai_offset);

        const auto& eaxc_ids = cell->geteAxCIdsPdsch();
        auto ret = fhproxy->setupUPlaneGpuComm(cell->getPeerId(), slot_oran_ind,
            dlbuf->getTxMsgContainer(), cell->getDLGridSize(),
            start_tx, commViaCpu, &partial_info,
            &conv_params, eaxc_ids.data(),
            static_cast<uint16_t>(eaxc_ids.size()));
        if (ret == -1) {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                      "setupUPlaneGpuComm failed. ret:{}", ret);
            return -1;
        }
    } else {
        NVLOGW_FMT(TAG, "[DL_CP_SEND] cell_id={} dlbuf=NULL — setupUPlaneGpuComm SKIPPED", cell_id);
    }

    // convert_dl_cplane_to_uplane reads prepare_dl slot_data, not generated mbufs,
    // so it can run before the send path is built.
    //
    // Do NOT call incUplanePrepDone() here. waitUplanePrepDone's target is
    // getNumDlcTasks() (the C-plane *batch* count) and the matching increment is
    // emitted once per batch by l1_signal_dl_cplane_batch_done. send_dl_cplane runs
    // per cell, so incrementing here releases U-plane TX after the first cell of a
    // multi-cell batch (4T4R packs ~10 cells per batch) while the remaining cells
    // are still building C-plane.
    if (partial_info) {
        auto conv_result =
            impl_->cplane_gen->convert_dl_cplane_to_uplane(tx_id, conv_params, *partial_info);
        if (!conv_result) {
            NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                "convert_dl_cplane_to_uplane failed: {}", conv_result.error().message());
            reset_partial_uplane_preserving_modcomp_backing(partial_info);
        } else if (dlbuf != nullptr) {
            const bool dl_modcomp_enabled =
                cell->getDLCompMeth() == static_cast<int>(
                    aerial_fh::UserDataCompressionMethod::MODULATION_COMPRESSION);
            const auto active_pdsch_antennas =
                static_cast<std::uint16_t>(cell->geteAxCNumPdsch());
            if (active_pdsch_antennas > API_MAX_ANTENNAS) {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                    "[DL_CP_SEND] cell_id={} active_pdsch_antennas={} exceeds API_MAX_ANTENNAS={}",
                    cell_id, active_pdsch_antennas, API_MAX_ANTENNAS);
                reset_partial_uplane_preserving_modcomp_backing(partial_info);
                static_cast<void>(clear_direct_modcomp_config(
                    dl_modcomp_enabled, dlbuf->getModCompressionTempConfig()));
            } else if (const auto modcomp_ec = fill_direct_modcomp_config(
                           dl_modcomp_enabled,
                           *conv_result,
                           active_pdsch_antennas,
                           dlbuf->getModCompressionTempConfig())) {
                NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                    "[DL_CP_SEND] cell_id={} modcomp adapter failed: {}",
                    cell_id, modcomp_ec.message());
                reset_partial_uplane_preserving_modcomp_backing(partial_info);
                static_cast<void>(clear_direct_modcomp_config(
                    dl_modcomp_enabled, dlbuf->getModCompressionTempConfig()));
            }
        }
    }

    const int nic_index = cell->getCplaneNicIndex();
    if ((nic_index < 0) || (static_cast<std::size_t>(nic_index) >= impl_->dl_senders.size())) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} EARLY_EXIT bad nic_index={}", cell_id, nic_index);
        return -1;
    }
    auto& senders = impl_->dl_senders[static_cast<std::size_t>(nic_index)];
    if (senders.empty() || cell_index >= senders.size()) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} EARLY_EXIT cell_index={} senders.size()={}",
                   cell_id, cell_index, senders.size());
        return -1;
    }
    auto& sender = senders[cell_index];

    // Per-transaction scratch (reused each slot; tx_id is the concurrency token,
    // so this slot is owned exclusively by the calling worker).
    CPlaneSendBuffers& send_bufs = impl_->send_buffers_[transaction_id];
    if (pkt_count->num_packets > send_bufs.mbufs.capacity()) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} EARLY_EXIT num_packets={} exceeds scratch capacity={}",
                   cell_id, pkt_count->num_packets, send_bufs.mbufs.capacity());
        return -1;
    }
    if (pkt_count->num_chain_mbufs > send_bufs.chain_mbufs.capacity()) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} EARLY_EXIT num_chain_mbufs={} exceeds scratch capacity={}",
                   cell_id, pkt_count->num_chain_mbufs, send_bufs.chain_mbufs.capacity());
        return -1;
    }

    send_bufs.mbufs.resize(pkt_count->num_packets);
    if (sender.alloc(send_bufs.mbufs.data(), static_cast<unsigned>(pkt_count->num_packets)) != 0) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} EARLY_EXIT mbuf alloc failed pkt_count={}",
                   cell_id, pkt_count->num_packets);
        return -1;
    }
    send_bufs.mbuf_wrappers.clear();
    for (auto* m : send_bufs.mbufs) {
        static_cast<void>(send_bufs.mbuf_wrappers.emplace_back(m));
    }

    send_bufs.chain_mbufs.clear();
    std::size_t chain_mbufs_used = 0;
    if (pkt_count->num_chain_mbufs > 0 &&
        alloc_cplane_chain_mbufs(sender,
                                 std::span<aerial::oran::MBuf>{send_bufs.mbuf_wrappers.data(),
                                                            send_bufs.mbuf_wrappers.size()},
                                 send_bufs.chain_mbufs,
                                 pkt_count->num_chain_mbufs,
                                 chain_mbufs_used) != 0) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} EARLY_EXIT chain mbuf alloc failed num_packets={}",
                   cell_id, pkt_count->num_packets);
        sender.free(send_bufs.mbufs.data(), send_bufs.mbufs.size());
        return -1;
    }

    peer_ready_guard.signal();

    auto prepared = impl_->cplane_gen->generate_dl_packets(
        tx_id, std::span<aerial::oran::MBuf>{send_bufs.mbuf_wrappers.data(),
                                          send_bufs.mbuf_wrappers.size()});
    if (!prepared) {
        free_cplane_send_buffers_on_error(sender, send_bufs);
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[DL_CP_SEND] cell_id={} EARLY_EXIT generate_dl_packets failed", cell_id);
        return -1;
    }

    free_unattached_chain_tails(sender, send_bufs.chain_mbufs, chain_mbufs_used);

    const auto send_ec = sender.send(send_bufs.mbufs.data(), *prepared);
    if (*prepared < pkt_count->num_packets) {
        sender.free(send_bufs.mbufs.data() + *prepared,
                    static_cast<unsigned>(pkt_count->num_packets - *prepared));
    }
    // send() transferred chain-mbuf ownership to TX; drop our tracking handles.
    send_bufs.chain_mbufs.clear();
    const int send_ret = send_ec ? -send_ec.value() : 0;
    return send_ret;
}

// --------------------------------------------------------------------------
// send_ul_cplane — extracted from PhyDriverCtx::sendUlCPlaneFromStoredMsg
// Thread-safety: send scratch is per-transaction (impl_->send_buffers_[tx_id]);
// the tx_id is the concurrency token, so each in-flight call owns its slot.
// --------------------------------------------------------------------------

int FrameworkCPlaneService::send_ul_cplane(const nv::phy_mac_msg_desc* const ul_tti,
                                           std::size_t transaction_id,
                                           SlotMapUl* slot_map_ul)
{
    const int early_cell_id = (ul_tti != nullptr) ? ul_tti->cell_id : -1;

    if ((ul_tti == nullptr) || !impl_->cplane_gen) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT ul_tti={} cplane_gen={}",
                   early_cell_id, ul_tti ? "valid" : "NULL", impl_->cplane_gen ? "valid" : "NULL");
        return -1;
    }
    if (transaction_id >= impl_->max_concurrent_transactions) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT tx_id={} out of range [0,{})",
                   early_cell_id, transaction_id, impl_->max_concurrent_transactions);
        return -1;
    }
    if (slot_map_ul == nullptr) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT slot_map=null", early_cell_id);
        return -1;
    }
    const auto* const ul_tti_msg = stored_msg_body<scf_fapi_ul_tti_req_t>(ul_tti);
    if (ul_tti_msg == nullptr) {
        NVLOGW_FMT(TAG, "[UL_CP_SEND] cell_id={} EARLY_EXIT ul_tti_msg body=null", early_cell_id);
        return 1;
    }

    const int cell_id = ul_tti->cell_id;
    Cell* cell = resolve_direct_cplane_cell(impl_->pdctx, cell_id);
    if (cell == nullptr) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT cell=null (resolve failed)", cell_id);
        return -1;
    }
    const auto it = impl_->cell_index_by_phy_id.find(cell->getIdx());
    if (it == impl_->cell_index_by_phy_id.end()) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT cell_idx={} not in cell_index_by_phy_id map",
                   cell_id, cell->getIdx());
        return -1;
    }
    const std::size_t cell_index = it->second;
    const Impl::CellUseGuard cell_use{*impl_, cell_index};
    if (!cell_use) {
        return SEND_CPLANE_SKIPPED;
    }

    int sm_pos = -1;
    {
        const auto uid = static_cast<uint32_t>(cell_id);
        for (int cell_idx = 0, num_cells = static_cast<int>(slot_map_ul->aggr_cell_list.size());
             cell_idx < num_cells; ++cell_idx) {
            if (slot_map_ul->aggr_cell_list[cell_idx] &&
                slot_map_ul->aggr_cell_list[cell_idx]->getIdx() == uid) {
                sm_pos = cell_idx;
                break;
            }
        }
    }

    // A released or never-initialized UL slot map has no cell entry and a
    // zero slot reference. Window math then treats t=0 as a real TX time
    // and the store-replay dispatcher counts the timing error as a failed
    // send. Skip it; there is no packet to transmit.
    if (sm_pos < 0 || slot_map_ul->getSlotRefTs().count() == 0) {
        const auto ul_slot_ind = slot_map_ul->getSlot3GPP();
        NVLOGW_FMT(TAG,
                   "[UL_CP_SEND] sfn={} slot={} cell_id={} sm_pos={} slot_ref={} "
                   "cell not in an initialized UL slot map; skipping",
                   ul_slot_ind.sfn_, ul_slot_ind.slot_,
                   cell_id, sm_pos, slot_map_ul->getSlotRefTs().count());
        return SEND_CPLANE_SKIPPED;
    }

    const bool single_section_mode = (cell->getRUType() == ru_type::SINGLE_SECT_MODE);
    const int exec_slot_ahead = cell->getSlotAhead() - 1;
    const int64_t tti_ns = static_cast<int64_t>(Cell::getTtiNsFromMu(cell->getMu()));
    const int64_t tai_offset = static_cast<int64_t>(AppConfig::getInstance().getTaiOffset());
    const int64_t tx_win_start = slot_map_ul->getSlotRefTs().count()
                                 + (tti_ns * static_cast<int64_t>(exec_slot_ahead))
                                 - static_cast<int64_t>(cell->getT1aMaxCpUlNs())
                                 + tai_offset;

    // Reject this slot if we have already missed (or are about to miss) the C-plane
    // timing window. Threshold is yaml-driven via
    // sendCPlane_timing_error_th_ns (default 0 disables the check).
    //   - tx_win_start already includes tai_offset; the legacy check compares
    //     against Time::nowNs() (local clock), so subtract tai_offset to align
    //     time domains.
    //   - start_ch_task_time is unused by the legacy body; pass t_ns(0).
    //   - direction selects the legacy log line and return code.
    const int timing_ret = impl_->pdctx->getFhProxy()->sendCPlane_timingCheck(
        t_ns(tx_win_start - tai_offset), t_ns(0), DIRECTION_UPLINK);
    if (timing_ret != SEND_CPLANE_NO_ERROR) {
        const auto ul_slot_ind = slot_map_ul->getSlot3GPP();
        NVLOGW_FMT(TAG,
                   "[UL_CP_SEND] sfn={} slot={} cell_id={} sm_pos={} TIMING SKIP ret={}",
                   ul_slot_ind.sfn_, ul_slot_ind.slot_,
                   cell_id, sm_pos, timing_ret);
        return timing_ret;
    }

    const int64_t tx_win_end = tx_win_start
                               + (static_cast<int64_t>(cell->getT1aMaxCpUlNs())
                                  - static_cast<int64_t>(cell->getT1aMinCpUlNs()));
    if ((tx_win_start < 0) || (tx_win_end < 0)) {
        return -1;
    }

    const uint64_t bfw_stagger_ns = compute_bfw_cell_stagger_ns(
        impl_->pdctx->getmMIMO_enable()
            && impl_->pdctx->getFhProxy()->getUlcBfwEnableDividePerCell(),
        sm_pos,
        slot_map_ul->getNumCells(),
        cell->getT1aMaxCpUlNs(),
        cell->getT1aMinCpUlNs());

    const aerial::oran::OranTxWindows tx_windows{
        .tx_window_start = static_cast<uint64_t>(tx_win_start),
        .tx_window_bfw_start = static_cast<uint64_t>(tx_win_start) + bfw_stagger_ns,
        .tx_window_end = static_cast<uint64_t>(tx_win_end),
    };
    const auto section_mode = single_section_mode ? aerial::oran::RuSectionMode::SingleSection
                                                  : aerial::oran::RuSectionMode::MultiSection;
    const auto section = aerial::oran::section_span_for_ru(
        section_mode,
        impl_->cplane_gen->tdd_pattern(cell_index),
        slot_map_ul->getSlot3GPP().slot_,
        aerial::oran::SectionDirection::Uplink);
    const aerial::oran::RuConfig ru_config{
        .section_mode = section_mode,
        .section = section,
    };

    // mMIMO: bind the prior-slot UL BFW completions for this slot. 4T4R leaves
    // bfw_params default-empty (no dynamic BFW, no chaining), byte-identical.
    // The CUDA completion events are indexed by µ=1 slot (SLOTS_PER_FRAME = 20).
    aerial::oran::BfwSlotParams bfw_params{};
    DirectBfwRecordSlot* bfw_records = nullptr;
    bool bfw_records_attached = false;
    if (impl_->pdctx->getmMIMO_enable()) {
        if (impl_->cell_replace_[cell_index].bfw_reset_pending.exchange(
                    false, std::memory_order_acq_rel)) {
            impl_->cplane_gen->reset_bfw_sent_flags(cell_index);
        }
        const auto ul_slot_ind = slot_map_ul->getSlot3GPP();
        const auto slots_per_frame = static_cast<uint16_t>(10U * (1U << cell->getMu()));
        const auto prev = previous_slot_point(ul_slot_ind.sfn_, ul_slot_ind.slot_, slots_per_frame);
        bfw_records = impl_->records_for_slot(static_cast<uint16_t>(cell_index),
                                              direct_bfw_direction::ul, prev.sfn, prev.slot);
        uint16_t slot_dynamic_beam_id_start =
            static_cast<uint16_t>(slot_map_ul->getDynBeamIdOffset());
        bfw_records_attached = attach_prior_slot_bfw_if_ready(
            bfw_params,
            slot_dynamic_beam_id_start,
            bfw_records,
            [&] {
                return impl_->pdctx->waitUlBFWCompletion(
                    prev.sfn, static_cast<int>(prev.slot),
                    bfwWaitDeadline(
                        t_ns(tx_win_start), t_ns(tai_offset),
                        t_ns(impl_->pdctx->getSendCPlane_ulbfw_backoff_th_ns())));
            },
            "ULBFW",
            ul_slot_ind.sfn_,
            ul_slot_ind.slot_,
            prev,
            cell_id);
        bfw_params.slot_dynamic_beam_id_start = slot_dynamic_beam_id_start;
        bfw_params.chaining_enabled =
            impl_->pdctx->getFhProxy()->getBfwCPlaneChainingMode() !=
            aerial_fh::BfwCplaneChainingMode::NO_CHAINING;
    }
    DirectBfwReleaseGuard bfw_guard{
        *impl_,
        direct_bfw_direction::ul,
        bfw_records_attached ? bfw_records : nullptr};

    const auto tx_id = aerial::oran::CPlaneTransactionId{transaction_id};
    if (sm_pos >= 0) {
        slot_map_ul->timings.start_t_ul_cplane[sm_pos] = Time::nowNs();
    }
    auto pkt_count = impl_->cplane_gen->prepare_ul(
        tx_id,
        aerial::oran::CPlaneUlRequestView{
            .ul_tti = *ul_tti_msg,
            .body_len = stored_msg_body_len(ul_tti),
        },
        cell_index,
        tx_windows,
        ru_config,
        bfw_params);
    if (!pkt_count) {
        const auto ec = pkt_count.error();
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT prepare_ul failed: value={}",
                   cell_id, ec.value());
        return -1;
    }
    if (pkt_count->num_packets == 0) {
        NVLOGW_FMT(TAG, "[UL_CP_SEND] cell_id={} EARLY_EXIT prepare_ul returned no packets", cell_id);
        publish_ul_order_prbs(*impl_->cplane_gen, tx_id, *ul_tti_msg, *cell, cell_id, *slot_map_ul, sm_pos);
        return 0;
    }

    const int nic_index = cell->getCplaneNicIndex();
    if ((nic_index < 0) || (static_cast<std::size_t>(nic_index) >= impl_->ul_senders.size())) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT bad nic_index={}", cell_id, nic_index);
        return -1;
    }
    auto& senders = impl_->ul_senders[static_cast<std::size_t>(nic_index)];
    if (senders.empty() || cell_index >= senders.size()) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT cell_index={} senders.size()={}",
                   cell_id, cell_index, senders.size());
        return -1;
    }
    auto& sender = senders[cell_index];

    // Per-transaction scratch (reused each slot; tx_id is the concurrency token).
    CPlaneSendBuffers& send_bufs = impl_->send_buffers_[transaction_id];
    if (pkt_count->num_packets > send_bufs.mbufs.capacity()) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT num_packets={} exceeds scratch capacity={}",
                   cell_id, pkt_count->num_packets, send_bufs.mbufs.capacity());
        return -1;
    }
    if (pkt_count->num_chain_mbufs > send_bufs.chain_mbufs.capacity()) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT num_chain_mbufs={} exceeds scratch capacity={}",
                   cell_id, pkt_count->num_chain_mbufs, send_bufs.chain_mbufs.capacity());
        return -1;
    }

    send_bufs.mbufs.resize(pkt_count->num_packets);
    if (sender.alloc(send_bufs.mbufs.data(), static_cast<unsigned>(pkt_count->num_packets)) != 0) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT mbuf alloc failed pkt_count={}",
                   cell_id, pkt_count->num_packets);
        return -1;
    }
    send_bufs.mbuf_wrappers.clear();
    for (auto* m : send_bufs.mbufs) {
        static_cast<void>(send_bufs.mbuf_wrappers.emplace_back(m));
    }

    send_bufs.chain_mbufs.clear();
    std::size_t chain_mbufs_used = 0;
    if (pkt_count->num_chain_mbufs > 0 &&
        alloc_cplane_chain_mbufs(sender,
                                 std::span<aerial::oran::MBuf>{send_bufs.mbuf_wrappers.data(),
                                                            send_bufs.mbuf_wrappers.size()},
                                 send_bufs.chain_mbufs,
                                 pkt_count->num_chain_mbufs,
                                 chain_mbufs_used) != 0) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT chain mbuf alloc failed num_packets={}",
                   cell_id, pkt_count->num_packets);
        sender.free(send_bufs.mbufs.data(), send_bufs.mbufs.size());
        return -1;
    }

    auto prepared = impl_->cplane_gen->generate_ul_packets(
        tx_id, std::span<aerial::oran::MBuf>{send_bufs.mbuf_wrappers.data(),
                                          send_bufs.mbuf_wrappers.size()});
    if (!prepared) {
        free_cplane_send_buffers_on_error(sender, send_bufs);
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
                   "[UL_CP_SEND] cell_id={} EARLY_EXIT generate_ul_packets failed", cell_id);
        return -1;
    }

    free_unattached_chain_tails(sender, send_bufs.chain_mbufs, chain_mbufs_used);

    const auto send_ec = sender.send(send_bufs.mbufs.data(), *prepared);
    if (*prepared < pkt_count->num_packets) {
        sender.free(send_bufs.mbufs.data() + *prepared,
                    static_cast<unsigned>(pkt_count->num_packets - *prepared));
    }
    // send() transferred chain-mbuf ownership to TX; drop our tracking handles.
    send_bufs.chain_mbufs.clear();
    const int send_ret = send_ec ? -send_ec.value() : 0;
    if (send_ret == 0) {
        publish_ul_order_prbs(*impl_->cplane_gen, tx_id, *ul_tti_msg, *cell, cell_id, *slot_map_ul, sm_pos);
    }

    if (sm_pos >= 0) {
        slot_map_ul->timings.end_t_ul_cplane[sm_pos] = Time::nowNs();
    }

    return send_ret;
}

// --------------------------------------------------------------------------
// convert_dl_cplane_to_uplane — extracted from PhyDriverCtx::convertDlCplaneToUplane
// --------------------------------------------------------------------------

int FrameworkCPlaneService::convert_dl_cplane_to_uplane(
    std::size_t transaction_id,
    const UplaneConversionParams& conv_params,
    PartialUplaneSlotInfo_t& partial_info)
{
    if (!impl_->cplane_gen) {
        return -1;
    }
    const auto tx_id = aerial::oran::CPlaneTransactionId{transaction_id};
    // convert_dl_cplane_to_uplane returns tl::expected; a missing value is the
    // error case (operator bool / has_value() is true on success).
    auto result = impl_->cplane_gen->convert_dl_cplane_to_uplane(tx_id, conv_params, partial_info);
    if (!result) {
        NVLOGE_FMT(TAG, AERIAL_CUPHYDRV_API_EVENT,
            "convert_dl_cplane_to_uplane failed: {}", result.error().message());
        return -1;
    }
    return 0;
}
