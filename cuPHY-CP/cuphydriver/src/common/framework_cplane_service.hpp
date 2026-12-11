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

#ifndef FRAMEWORK_CPLANE_SERVICE_HPP
#define FRAMEWORK_CPLANE_SERVICE_HPP

#include <concepts>
#include <memory>
#include <optional>
#include <cstdint>
#include <cstddef>
#include <unordered_map>
#include <vector>

class PhyDriverCtx;
class Cell;
class SlotMapDl;
class SlotMapUl;
struct UplaneConversionParams;
struct PartialUplaneSlotInfo;
struct direct_bfw_cvi_record;
using PartialUplaneSlotInfo_t = struct PartialUplaneSlotInfo;

namespace nv { struct phy_mac_msg_desc; }

/// Beamforming/precoding flags applied to a cell's PortMaskConfig at install time.
struct CplaneBeamformingFlags final {
    bool bf_enabled{false};
    bool precoding_enabled{false};
};

/// Result of try_reinstall_cell. Values match the C API integers.
enum class CplaneReplaceResult : int {
    Committed = 0,
    Busy = 1,
    Failed = -1,
};

class FrameworkCPlaneService {
public:
    struct Config { bool enabled{false}; };

    /**
     * Construct the service with the given configuration.
     *
     * When cfg.enabled, registers the ORAN MBuf TX-timestamp dynfield
     * (process-lifetime; requires EAL). CPlaneGenerator and senders are still
     * created in init().
     *
     * @param[in] cfg Service configuration; cfg.enabled=false makes init() a no-op.
     */
    explicit FrameworkCPlaneService(Config cfg);

    /**
     * Destroy the service and release CPlaneGenerator and CplaneSender resources.
     */
    ~FrameworkCPlaneService();

    FrameworkCPlaneService(const FrameworkCPlaneService&) = delete;
    FrameworkCPlaneService& operator=(const FrameworkCPlaneService&) = delete;

    /**
     * Construct the framework CPlaneGenerator shell and install each passed cell.
     *
     * Populates the phy_id -> cell-index map and, on success, marks the service
     * active. Each passed cell goes through install_cell(). If Config::enabled
     * is false this is a no-op that returns success.
     *
     * @param[in] pdctx             PHY driver context used for NIC/FhProxy access.
     * @param[in] cells             Cells to configure; must be non-empty when enabled.
     * @param[in] bf_enabled        Whether beamforming is enabled for PortMaskConfig.
     * @param[in] precoding_enabled Whether precoding is enabled for PortMaskConfig.
     * @return 0 on success, -1 on failure (empty cell list, invalid SSB, or sender creation failure).
     */
    [[nodiscard]] int init(PhyDriverCtx* pdctx, const std::vector<Cell*>& cells,
                           bool bf_enabled, bool precoding_enabled);

    /**
     * Install (or replace) one cell in the live CPlaneGenerator.
     *
     * Creates the generator shell on first use, replaces the cell's generator
     * config, and on the cell's first install creates its DL/UL TX queue on the
     * selected NIC only (no spare-NIC warm-up) and, when mMIMO is enabled, its
     * BFW record rings. Flags are stored only after the generator commit
     * succeeds. A DL queue that is created is released if the UL queue create
     * fails, so a retry does not orphan a DL queue. Destination senders created
     * for a failed replace_cell() are released before return. Queues bind to
     * the NIC the cell names now. A later NIC change (OAM o-du-mac-address /
     * CELL_PARAM_NIC) creates senders on the destination on demand and releases
     * the previous NIC's senders after replace_cell() commits.
     *
     * @param[in] pdctx PHY driver context.
     * @param[in] cell  Cell to install; must be one of pdctx->getSortedCells().
     * @param[in] flags Beamforming/precoding flags for the cell's PortMaskConfig.
     * @return 0 on success (or when the service is disabled), -1 on failure.
     * @pre No in-flight C-plane send is inside this cell. try_reinstall_cell()
     *      enforces that. The first call freezes the cell table to
     *      getSortedCells(); a cell created later returns -1.
     */
    [[nodiscard]] int install_cell(PhyDriverCtx* pdctx, Cell* cell, CplaneBeamformingFlags flags);

    /**
     * Check a proposed eAxC update against the generator before the cell changes.
     *
     * Builds the generator config from the proposed lists and the cell's current
     * settings. Does not publish a snapshot, rebind fronthaul, or arm a replace.
     *
     * @param[in] pdctx PHY driver context.
     * @param[in] cell  Cell that would receive the update. A cell that is not in the shell,
     *                  or has not had its first install_cell(), is not checked; that first
     *                  install validates the published lists.
     * @param[in] proposed Channel-to-eAxC map. Channels absent from the map keep
     *                     the published lists.
     * @return 0 when the generator would accept the update, when this service
     *         has no shell entry for the cell, or when the cell is not installed yet.
     *         -1 when the build would throw.
     */
    [[nodiscard]] int preview_eaxc_update(
        PhyDriverCtx* pdctx,
        Cell* cell,
        const std::unordered_map<int, std::vector<uint16_t>>& proposed);

    /**
     * Mark one cell so send_dl_cplane / send_ul_cplane skip it until try_reinstall_cell().
     *
     * @param[in] cell Cell whose generator state must be replaced. Must already be in the shell.
     * @return 0 when the pending bit is set, or when the service is disabled.
     *         -1 when the shell is not ready or the cell is not in it.
     */
    [[nodiscard]] int arm_replace(Cell* cell);

    /**
     * Reinstall one cell when no send is inside it.
     *
     * @param[in] pdctx PHY driver context.
     * @param[in] cell  Cell to reinstall. Must already be in the shell.
     * @return Committed when the replace committed, when nothing is pending, or when
     *         the cell has not had its first install_cell() (the arm is dropped; that
     *         install reads the current Cell state).
     *         Busy when a send still holds the cell, a newer arm arrived during the
     *         replace, or install_cell() failed within the bounded retry budget.
     *         skip_sends stays set so C-plane sends remain skipped and the next
     *         publish retries (covers transient TXQ shortage after OAM moved Cell NIC/SA).
     *         Failed when the cell/shell is not usable, or install_cell() exhausted
     *         the retry budget. Exhaustion clears pending (stops slot-rate republish)
     *         and keeps skip_sends set until the next arm_replace(). Arm and the
     *         commit share one lock so a newer arm is not cleared by that transition.
     */
    [[nodiscard]] CplaneReplaceResult try_reinstall_cell(PhyDriverCtx* pdctx, Cell* cell);

    /**
     * Cells whose C-plane replace has been armed and not yet committed.
     *
     * One bit per cell index. Send skips a cell while its bit is set. The message
     * thread polls this word to enqueue one publish item.
     *
     * @return The pending bitmask. Zero before the service exists.
     */
    [[nodiscard]] std::uint64_t replace_pending() const noexcept;

    /**
     * Beamforming flag stored by the most recent install_cell().
     *
     * @return false before the shell exists or before any install.
     */
    [[nodiscard]] bool bf_enabled() const;

    /**
     * Precoding flag stored by the most recent install_cell().
     *
     * @return false before the shell exists or before any install.
     */
    [[nodiscard]] bool precoding_enabled() const;

    /**
     * Report whether the generator shell exists.
     *
     * True after ensure_shell() succeeds, including when no cell is installed yet.
     * This load is relaxed. Map reads in the service acquire the same flag.
     *
     * @return true if the shell is live; false otherwise.
     */
    [[nodiscard]] bool is_active() const;

    /**
     * Generate and transmit DL C-plane packets for the cell referenced by dl_tti / ul_dci.
     *
     * Drives aerial::oran::CPlaneGenerator::prepare_dl + generate_dl_packets over the
     * cell's CplaneSender. Also updates SlotMapDl timing fields and, when a DL
     * buffer is present, primes PartialUplaneSlotInfo via convert_dl_cplane_to_uplane().
     *
     * @param[in]     dl_tti      Stored DL_TTI.request (may be null if ul_dci provides cell_id).
     * @param[in]     ul_dci      Stored UL_DCI.request (may be null).
     * @param[in]     transaction_id C-plane generator transaction id.
     * @param[in,out] slot_map_dl DL slot map; timing and partial-uplane state are updated in place.
     *
     * Single-section timing uses the generator TDD pattern from the initial
     * CONFIG.request, indexed by slot.
     * A slot with no DL region keeps FAPI-derived timing.
     *
     * @return 0 on success, 1 if there is no DL body to send (no-op), -1 on error.
     */
    [[nodiscard]] int send_dl_cplane(const nv::phy_mac_msg_desc* dl_tti,
                                     const nv::phy_mac_msg_desc* ul_dci,
                                     std::size_t transaction_id,
                                     SlotMapDl* slot_map_dl);

    /**
     * Generate and transmit UL C-plane packets for the cell referenced by ul_tti.
     *
     * @param[in]     ul_tti      Stored UL_TTI.request; must be non-null.
     * @param[in]     transaction_id C-plane generator transaction id.
     * @param[in,out] slot_map_ul UL slot map; timing fields are updated in place.
     *
     * The single-section span comes from the generator TDD pattern installed by
     * the initial CONFIG.request.
     *
     * @return 0 on success, 1 if the UL_TTI body is absent (no-op), -1 on error.
     */
    [[nodiscard]] int send_ul_cplane(const nv::phy_mac_msg_desc* ul_tti,
                                     std::size_t transaction_id,
                                     SlotMapUl* slot_map_ul);

    /**
     * Convert a generated DL C-plane section layout into PartialUplaneSlotInfo.
     *
     * @param[in]  transaction_id C-plane generator transaction id.
     * @param[in]  p   Conversion parameters prepared by setupUPlaneGpuComm.
     * @param[out] out Partial U-plane slot info to populate.
     * @return 0 on success, -1 if the generator is absent or conversion fails.
     */
    [[nodiscard]] int convert_dl_cplane_to_uplane(std::size_t transaction_id,
                                                   const UplaneConversionParams& p,
                                                   PartialUplaneSlotInfo_t& out);

    /**
     * Record one prior-slot direct BFW CVI completion into the per-cell store.
     *
     * Producer entry point (slot N-1). The matching records are consumed by
     * send_dl_cplane / send_ul_cplane in slot N. The service owns the store; this
     * is the only mutation path (DOP / Tell-Don't-Ask).
     *
     * @param[in] cell_id SDK cell index the record belongs to.
     * @param[in] record  Producer-built BFW completion record.
     * @return 0 on success, -1 on validation failure or unknown cell.
     */
    [[nodiscard]] int record_bfw_cvi(uint16_t cell_id, const direct_bfw_cvi_record& record);

    /**
     * Look up the CPlaneGenerator cell index corresponding to a PHY cell id.
     *
     * @param[in] phy_id PHY cell id (Cell::getIdx()).
     * @return The cell index registered in init(), or std::nullopt if unknown.
     */
    [[nodiscard]] std::optional<std::size_t> resolve_cell_index(uint32_t phy_id) const;

    /**
     * Clear framework C-plane state at cell (re)start. Marks the cell's static
     * BFW sent flags for reset so send-once beams carry their weights again;
     * the next send on the cell performs the reset. Mirrors the legacy
     * l1_resetDBTStorage() on START.request.
     *
     * @param[in] cell Cell being started. C-plane sends may still be in flight.
     */
    void on_cell_start(const Cell& cell);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    [[nodiscard]] int ensure_shell(PhyDriverCtx* pdctx);
};

/**
 * Compile-time interface contract for FrameworkCPlaneService implementations.
 *
 * Both the real and stub translation units static_assert against this concept so
 * signature drift between the two is caught at compile time. See the requires
 * clause below for the exact required expressions and return types.
 *
 * @tparam T Candidate service type to check for conformance.
 */
template <typename T>
concept FrameworkCPlaneServiceContract = requires(
    T svc,
    const T csvc,
    PhyDriverCtx* pdctx,
    Cell* cell,
    const std::vector<Cell*>& cells,
    bool flag,
    const nv::phy_mac_msg_desc* msg,
    SlotMapDl* smdl,
    SlotMapUl* smul,
    const UplaneConversionParams& ucp,
    PartialUplaneSlotInfo_t& pusi,
    uint32_t phy_id,
    const direct_bfw_cvi_record& bfw_rec)
{
    { svc.init(pdctx, cells, flag, flag) } -> std::same_as<int>;
    { svc.install_cell(pdctx, cell, CplaneBeamformingFlags{.bf_enabled = true, .precoding_enabled = true}) } -> std::same_as<int>;
    { svc.arm_replace(cell) } -> std::same_as<int>;
    { svc.try_reinstall_cell(pdctx, cell) } -> std::same_as<CplaneReplaceResult>;
    { csvc.replace_pending() } -> std::same_as<std::uint64_t>;
    { csvc.bf_enabled() } -> std::same_as<bool>;
    { csvc.precoding_enabled() } -> std::same_as<bool>;
    { csvc.is_active() } -> std::same_as<bool>;
    { svc.send_dl_cplane(msg, msg, std::size_t{0}, smdl) } -> std::same_as<int>;
    { svc.send_ul_cplane(msg, std::size_t{0}, smul) } -> std::same_as<int>;
    { svc.convert_dl_cplane_to_uplane(std::size_t{0}, ucp, pusi) } -> std::same_as<int>;
    { csvc.resolve_cell_index(phy_id) } -> std::same_as<std::optional<std::size_t>>;
    { svc.record_bfw_cvi(uint16_t{0}, bfw_rec) } -> std::same_as<int>;
};

static_assert(FrameworkCPlaneServiceContract<FrameworkCPlaneService>);

#endif // FRAMEWORK_CPLANE_SERVICE_HPP
