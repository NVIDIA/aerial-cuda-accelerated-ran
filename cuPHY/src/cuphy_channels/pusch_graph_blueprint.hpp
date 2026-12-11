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

#if !defined(PUSCH_GRAPH_BLUEPRINT_HPP_INCLUDED_)
#define PUSCH_GRAPH_BLUEPRINT_HPP_INCLUDED_

#include <cstdint>

#include "cuphy_api.h"

/**
 * Immutable, construction-time recipe for PUSCH CUDA graph topology policies.
 *
 * @c PuschRx graph create/update paths branch on this recipe (named predicates /
 * accessors) rather than on @c openRanFunctionalSplitOption.
 *
 * @ref from() runs at the cuPHY C API boundary (@c cuphyCreatePuschRx), which
 * injects the recipe into @c PuschRx. @c PuschRx does not call @ref from()
 * itself.
 *
 * Fields are private; @ref from() is the only writer.
 */
struct PuschGraphBlueprint final
{
    enum class UciBackend : std::uint8_t
    {
        Standard   = 0,
        Offloading = 1,
    };

    /**
     * Where equalizer / soft-demap inputs come from (topology vocabulary, not
     * an O-RAN split enum). Today's @ref from() maps ULPIA → @c External.
     */
    enum class EqInputSource : std::uint8_t
    {
        ChannelEstimate = 0, ///< Front-end produces equalizer inputs
        External        = 1, ///< Soft demap consumes externally supplied tensors
    };

    /**
     * Strong type for @ref cuphyPuschKernelSelMode_t values.
     */
    enum class KernelSel : std::uint8_t
    {
        All                   = PUSCH_ALL,
        NoFec                 = PUSCH_NO_FEC,
        NoDerateMatchingFec   = PUSCH_NO_DERATE_MATCHING_FEC,
        NoSdDerateMatchingFec = PUSCH_NO_SD_DERATE_MATCHING_FEC,
    };

    /**
     * Strong type for @ref cuphyPuschUciKernelSelMode_t values.
     */
    enum class UciKernelSel : std::uint8_t
    {
        All          = PUSCH_UCI_ALL,
        NoPolar      = PUSCH_UCI_NO_POLAR,
        NoUciWithSeg = PUSCH_UCI_NO_UCI_WITH_SEG,
        NoUci        = PUSCH_UCI_NO_UCI,
    };

    // camelCase members / locals below match the surrounding cuPHY code.
    // NOLINTBEGIN(readability-identifier-naming)

    /**
     * Build blueprint from static PUSCH parameters.
     *
     * Intended caller: cuPHY C API (@c cuphyCreatePuschRx). Not called from
     * @c PuschRx.
     *
     * Applies the same NO_SD → UCI_NO_UCI normalization as @c PuschRx so nullary
     * predicates match the runtime selector members.
     *
     * A split value outside @c PUSCH_MAX_SPLIT_MODES yields the 7.2a-shaped
     * (self-allocating) recipe; @c PuschRx logs the unsupported split.
     *
     * @param[in] stat Static parameters (split mode, kernel selection).
     * @return Immutable blueprint for the pipeline lifetime.
     */
    [[nodiscard]] static PuschGraphBlueprint from(cuphyPuschStatPrms_t const& stat) noexcept
    {
        PuschGraphBlueprint bp{};

        auto kernelSel    = stat.kernelSelOption;
        auto uciKernelSel = stat.uciKernelSelOption;
        // Match PuschRx ctor: NO_SD implies UCI disabled for the pipeline lifetime.
        if(kernelSel == PUSCH_NO_SD_DERATE_MATCHING_FEC)
        {
            uciKernelSel = PUSCH_UCI_NO_UCI;
        }

        bp.m_kernelSel    = static_cast<KernelSel>(kernelSel);
        bp.m_uciKernelSel = static_cast<UciKernelSel>(uciKernelSel);
        bp.m_delayUs      = stat.delayUs;

        // Invariant: the six front-end / copy / allocate flags move together
        // from a single !isULPIA bit under today's 7.2a/ULPIA mapping. Separate
        // names document *why* each site cares; from() is the only writer.
        //
        // An unsupported split (PuschRx only logs it) is not ULPIA, so it lands
        // on the 7.2a-shaped topology where the pipeline owns every tensor.
        // Any recipe that skips the front end must instead be paired with the
        // caller's external ULPIA tensors, which an unknown split cannot supply.
        bool const isULPIA = (stat.openRanFunctionalSplitOption == PUSCH_ULPIA);
        bp.m_includeFrontEnd        = !isULPIA;
        bp.m_includeFrontLoadedDmrs = !isULPIA;
        bp.m_rssiRsrpInUciOffload   = !isULPIA;
        bp.m_copyTaEstimates        = !isULPIA;
        bp.m_copySinrPrePostEq      = !isULPIA;
        bp.m_allocateReeDiagInv     = !isULPIA;
        bp.m_eqInputSource =
            isULPIA ? EqInputSource::External : EqInputSource::ChannelEstimate;

        bool const standardUci =
            (kernelSel == PUSCH_ALL) && (uciKernelSel == PUSCH_UCI_ALL);
        bp.m_uciBackend = standardUci ? UciBackend::Standard : UciBackend::Offloading;

        return bp;
    }

    // -------------------------------------------------------------------------
    // Policy accessors (construction-time bits; prefer named predicates below)
    // -------------------------------------------------------------------------

    /**
     * @return true if the graph includes the front-end stage; false otherwise.
     *         Callers must check the [[nodiscard]] result.
     */
    [[nodiscard]] bool includeFrontEnd() const noexcept { return m_includeFrontEnd; }
    /**
     * @return true if front-loaded DMRS graph(s) are included; false otherwise.
     *         Callers must check the [[nodiscard]] result.
     */
    [[nodiscard]] bool includeFrontLoadedDmrs() const noexcept { return m_includeFrontLoadedDmrs; }
    /**
     * @return true if RSSI/RSRP run in the UCI offload path; false otherwise.
     *         Callers must check the [[nodiscard]] result.
     */
    [[nodiscard]] bool rssiRsrpInUciOffload() const noexcept { return m_rssiRsrpInUciOffload; }
    /**
     * @return true if TA estimates are copied to host outputs; false otherwise.
     *         Callers must check the [[nodiscard]] result.
     */
    [[nodiscard]] bool copyTaEstimates() const noexcept { return m_copyTaEstimates; }
    /**
     * @return true if pre/post-EQ SINR are copied to host outputs; false otherwise.
     *         Callers must check the [[nodiscard]] result.
     */
    [[nodiscard]] bool copySinrPrePostEq() const noexcept { return m_copySinrPrePostEq; }
    /**
     * @return true if ReeDiagInv buffers are allocated by PUSCH; false otherwise.
     *         Callers must check the [[nodiscard]] result.
     */
    [[nodiscard]] bool allocateReeDiagInv() const noexcept { return m_allocateReeDiagInv; }
    /**
     * @return Selected UCI backend (Standard or Offloading).
     *         Callers must check the [[nodiscard]] result.
     */
    [[nodiscard]] UciBackend uciBackend() const noexcept { return m_uciBackend; }
    /**
     * @return Equalizer input source (ChannelEstimate or External).
     *         Callers must check the [[nodiscard]] result.
     */
    [[nodiscard]] EqInputSource eqInputSource() const noexcept { return m_eqInputSource; }

    // -------------------------------------------------------------------------
    // Named predicates — ask a question instead of reading a flag (§12.1)
    // -------------------------------------------------------------------------

    /**
     * Whether the UCI offloading full-slot graph path is selected.
     *
     * @return true if @c uciBackend is Offloading; false for Standard.
     */
    [[nodiscard]] bool usesOffloadingFullSlotGraph() const noexcept
    {
        return m_uciBackend == UciBackend::Offloading;
    }

    /**
     * Whether the standard (non-offloading) UCI backend is selected.
     *
     * @return true if @c uciBackend is Standard; false for Offloading.
     */
    [[nodiscard]] bool usesStandardUciBackend() const noexcept
    {
        return m_uciBackend == UciBackend::Standard;
    }

    /**
     * Whether front-end measurement nodes (RSSI/RSRP/noise-intf) are enabled.
     *
     * @return true when the front-end stage is included.
     */
    [[nodiscard]] bool frontEndMeasurementsEnabled() const noexcept
    {
        return m_includeFrontEnd;
    }

    /**
     * Whether this full-slot proc mode builds the front-end stage.
     *
     * @param[in] mode Full-slot processing mode.
     * @return true for legacy full-slot with front-end included.
     */
    [[nodiscard]] bool buildsFrontEndStage(cuphyPuschFullSlotProcMode_t const mode) const noexcept
    {
        return m_includeFrontEnd && (mode == PUSCH_LEGACY_FULL_SLOT_PROC);
    }

    /**
     * Whether equalizer inputs come from externally supplied tensors.
     *
     * @return true when @c eqInputSource is External.
     */
    [[nodiscard]] bool equalizerInputIsExternal() const noexcept
    {
        return m_eqInputSource == EqInputSource::External;
    }

    /**
     * Whether run() should skip all graph launches (external-EQ debug shortcut).
     *
     * @return true if all graph launches should be skipped; false otherwise.
     *         Callers must check the [[nodiscard]] result.
     */
    [[nodiscard]] bool skipGraphLaunch() const noexcept
    {
        return equalizerInputIsExternal() &&
               (m_kernelSel == KernelSel::NoSdDerateMatchingFec) &&
               (m_uciKernelSel == UciKernelSel::NoUci) && (m_delayUs == 0);
    }

    /**
     * Whether soft-demap graph nodes must stay disabled (no front-end + NO_SD).
     *
     * Matches former updateULPIA*OffloadingGraph behavior: with front-end present,
     * soft-demap stays enabled under NO_SD (debug/EQ output path); without
     * front-end it is always disabled.
     *
     * @return true if soft-demap graph nodes must stay disabled; false otherwise.
     *         Callers must check the [[nodiscard]] result.
     */
    [[nodiscard]] bool forceDisableSoftDemap() const noexcept
    {
        return !m_includeFrontEnd && (m_kernelSel == KernelSel::NoSdDerateMatchingFec);
    }

    /**
     * Whether early-HARQ should use the standard (non-offloading) EH graph.
     *
     * Without front-end, offloading EH graphs fail UCI-on-PUSCH decode for modes
     * with UCI enabled (e.g. -m 3 -R 1 -F 1): Detection Status stays DTX and
     * HARQ payload mismatches. Streams (-m 2) and the standard EH graph are
     * correct. Keep offloading EH only for UCI-disabled / delay-measurement modes.
     *
     * @return true if the standard (non-offloading) early-HARQ graph should be used;
     *         false if the offloading early-HARQ graph should be used.
     *         Callers must check the [[nodiscard]] result.
     */
    [[nodiscard]] bool useStandardEarlyHarqGraph() const noexcept
    {
        if(usesStandardUciBackend())
        {
            return true;
        }
        if(!m_includeFrontEnd &&
           m_uciKernelSel != UciKernelSel::NoUci &&
           m_uciKernelSel != UciKernelSel::NoUciWithSeg)
        {
            return true;
        }
        return false;
    }

private:
    // Correlated !isULPIA policy bits under today's from() mapping — set only by
    // from(); move together.
    bool m_includeFrontEnd{};        //!< Include front-end stage in the graph.
    bool m_includeFrontLoadedDmrs{}; //!< Include front-loaded DMRS graph path.
    bool m_rssiRsrpInUciOffload{};   //!< Enable RSSI/RSRP in UCI offload path.
    bool m_copyTaEstimates{};        //!< Copy TA estimates to host outputs.
    bool m_copySinrPrePostEq{};      //!< Copy pre/post-EQ SINR to host outputs.
    bool m_allocateReeDiagInv{};     //!< Allocate ReeDiagInv buffers in PUSCH.

    UciBackend    m_uciBackend{UciBackend::Standard}; //!< UCI backend topology selection.
    EqInputSource m_eqInputSource{EqInputSource::ChannelEstimate}; //!< Equalizer input source.

    // Captured once in from(); predicates are nullary (no call-site round-trip).
    KernelSel     m_kernelSel{KernelSel::All};       //!< Normalized PUSCH kernel selection.
    UciKernelSel  m_uciKernelSel{UciKernelSel::All}; //!< Normalized UCI kernel selection.
    std::uint32_t m_delayUs{};                       //!< Configured full-slot delay (us).
    // NOLINTEND(readability-identifier-naming)
};

#endif // !defined(PUSCH_GRAPH_BLUEPRINT_HPP_INCLUDED_)
