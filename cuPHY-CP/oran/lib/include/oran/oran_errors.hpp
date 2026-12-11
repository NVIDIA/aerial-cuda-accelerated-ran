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

/**
 * @file oran_errors.hpp
 * @brief Error codes for ORAN C-plane operations
 *
 * Provides type-safe error codes compatible with std::error_code
 * for ORAN C-plane message preparation and FAPI conversion operations.
 */

#ifndef AERIAL_ORAN_ORAN_ERRORS_HPP
#define AERIAL_ORAN_ORAN_ERRORS_HPP

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>

#include <fmt/format.h>
#include <wise_enum.h>

#include "oran/oran_export.hpp"

namespace aerial::oran {

/**
 * ORAN framework error codes compatible with std::error_code
 *
 * This enum class provides type-safe error codes for ORAN operations
 * that integrate seamlessly with the standard C++ error handling framework.
 */
// clang-format off
enum class OranErrc : std::uint8_t {
    Success,                              //!< Operation succeeded
    UnsupportedSectionType,               //!< Section type is not supported
    SectionExtensionsNotSupported,        //!< Section extensions not supported for this section type
    MultipleExtensionsNotSupported,       //!< Multiple extensions in a single section are not yet supported
    MtuTooSmallForExt11,                  //!< MTU too small to hold a section with extType 11 bundle
    Ext11BundlesNotInitialized,           //!< Extension type 11 bundles data not initialized
    Ext11BfwIqNotInitialized,             //!< Extension type 11 BFW IQ data not initialized
    Ext11BfwIqSizeNotSet,                 //!< Extension type 11 BFW IQ size not set
    Ext11BundleBfwIqNotInitialized,       //!< Extension type 11 bundle BFW IQ data not initialized
    InvalidBufferArray,                   //!< Invalid buffer array provided
    MtuCannotBeZero,                      //!< MTU cannot be zero
    MtuTooSmallForSingleSection,          //!< MTU too small for even a single section
    InsufficientBuffers,                  //!< Insufficient buffers for packet fragmentation
    BundleIndexOutOfBounds,               //!< Bundle index out of bounds
    InvalidPrbAllocationRbSizeZero,       //!< Invalid PRB allocation: rb_size is zero
    InvalidPrbAllocationNumSymbolsZero,   //!< Invalid PRB allocation: num_of_symbols is zero
    InvalidPrbAllocationExceedsSlot,      //!< Invalid PRB allocation: symbol allocation exceeds slot boundary
    TooManySectionsForSymbol,             //!< Too many sections for start symbol (exceeds MAX_CPLANE_SECTIONS)
    TooManyPdus,                          //!< Too many PDUs (exceeds maximum)
    InvalidNumAntennaPorts,               //!< Number of antenna ports cannot be zero
    PduPayloadOutOfBounds,                //!< PDU parsing exceeded payload bounds
    InvalidSsbBlockIndex,                 //!< SSB block index out of range for L_max
    InvalidCsiRsConfig,                   //!< Invalid CSI-RS configuration (row, freq_domain, or symbol)
    MultipleCodewordsNotSupported,        //!< Multiple codewords in PDSCH PDU not supported
    InvalidParameter,                     //!< Invalid parameter value (e.g., PRACH FD occasion index out of range)
    SectionIdOverlap,                     //!< Section IDs would overlap between ranges (UL PUSCH/SRS/PRACH)
    SlotTimingMismatch,                   //!< UL_DCI SFN/slot doesn't match DL_TTI
    TooManyCsiRs,                         //!< CSI-RS count exceeds MAX_CSIRS
    TooManyCsiRsOverlaps,                 //!< CSI-RS overlaps per chunk exceeds MAX_OVERLAPS_PER_CHUNK
    TooManyPdschCsiMuxEntries,            //!< PDSCH/CSI-RS mux entries exceeds MAX_MUX_ENTRIES
    TooManyPdschAllocations,              //!< PDSCH allocations exceed MAX_PDSCH_ALLOCS
    PortMaskZeroResult,                   //!< Computed port mask is zero (invalid)
    PortMaskDigBfStreamsZero,             //!< dig_bf_interfaces is zero when beamforming required
    PmiIndexNotFound,                     //!< PMI index not found in precoding config
    SymbolIdExceedsSlotBoundary,         //!< symbol_id >= 14 during C-plane to U-plane conversion
    TooManyMessagesPerSymbol,            //!< Per-symbol message count exceeds TMP_MAX_MESSAGES_PER_SYMBOL
    InvalidPrbsPerPacket,                //!< Packetization resolves to zero PRBs per packet
    TooManyFlowsPerSlot,                 //!< Distinct eAxC IDs exceed PARTIAL_UPLANE_MAX_FLOWS
    InvalidQamModOrder,                  //!< Unrecognized QAM modulation order for modulation compression
    ModCompScalerEncodingFailed,         //!< Modulation compression scaler encoding failed (out of range)
    ModCompExt5BuildFailed,              //!< Failed to build modulation compression SE5 extension
    ModCompCsiRsOverlapBuildFailed,      //!< Failed to build CSI-RS overlap dual-section SE5
    MtuTooSmallForSectionHeader,         //!< MTU too small for section header size
    BfwCellIndexOutOfRange,              //!< BFW cell_index exceeds registered cell count
    BfwBeamIdOutOfRange,                 //!< BFW beam_id outside configured static range
    InvalidTransactionId,                //!< C-plane transaction ID is outside the configured workspace table
    TransactionNotPrepared,              //!< C-plane transaction has not been successfully prepared
    TransactionDirectionMismatch,        //!< C-plane transaction was prepared for the opposite direction
    TransactionCellMismatch,             //!< C-plane transaction belongs to a different cell than requested
    InvalidCellId,                       //!< Cell ID is outside the configured cell table
    DynamicBfwCompletionRecordNotFound,  //!< Dynamic BFW was required but no completion matched
    TooManySectionsPerMessage,           //!< Section Type 1 message exceeds 8-bit section count
    Ext10BuildFailed,                    //!< Failed to build ULPI-A section extension 10
    Ext24BuildFailed,                    //!< Failed to build ULPI-A section extension 24
    UnsupportedUlpiAContent              //!< ULPI-A PUSCH content is not supported (e.g. DFT-s-OFDM)
};
// clang-format on

static_assert(
        static_cast<std::uint32_t>(OranErrc::UnsupportedUlpiAContent) <=
                std::numeric_limits<std::uint8_t>::max(),
        "OranErrc enumerator values must fit in std::uint8_t");

} // namespace aerial::oran

// WISE_ENUM_ADAPT must be called at global namespace scope for ADL to work
WISE_ENUM_ADAPT(
        aerial::oran::OranErrc,
        Success,
        UnsupportedSectionType,
        SectionExtensionsNotSupported,
        MultipleExtensionsNotSupported,
        MtuTooSmallForExt11,
        Ext11BundlesNotInitialized,
        Ext11BfwIqNotInitialized,
        Ext11BfwIqSizeNotSet,
        Ext11BundleBfwIqNotInitialized,
        InvalidBufferArray,
        MtuCannotBeZero,
        MtuTooSmallForSingleSection,
        InsufficientBuffers,
        BundleIndexOutOfBounds,
        InvalidPrbAllocationRbSizeZero,
        InvalidPrbAllocationNumSymbolsZero,
        InvalidPrbAllocationExceedsSlot,
        TooManySectionsForSymbol,
        TooManyPdus,
        InvalidNumAntennaPorts,
        PduPayloadOutOfBounds,
        InvalidSsbBlockIndex,
        InvalidCsiRsConfig,
        MultipleCodewordsNotSupported,
        InvalidParameter,
        SectionIdOverlap,
        SlotTimingMismatch,
        TooManyCsiRs,
        TooManyCsiRsOverlaps,
        TooManyPdschCsiMuxEntries,
        TooManyPdschAllocations,
        PortMaskZeroResult,
        PortMaskDigBfStreamsZero,
        PmiIndexNotFound,
        SymbolIdExceedsSlotBoundary,
        TooManyMessagesPerSymbol,
        InvalidPrbsPerPacket,
        TooManyFlowsPerSlot,
        InvalidQamModOrder,
        ModCompScalerEncodingFailed,
        ModCompExt5BuildFailed,
        ModCompCsiRsOverlapBuildFailed,
        MtuTooSmallForSectionHeader,
        BfwCellIndexOutOfRange,
        BfwBeamIdOutOfRange,
        InvalidTransactionId,
        TransactionNotPrepared,
        TransactionDirectionMismatch,
        TransactionCellMismatch,
        InvalidCellId,
        DynamicBfwCompletionRecordNotFound,
        TooManySectionsPerMessage,
        Ext10BuildFailed,
        Ext24BuildFailed,
        UnsupportedUlpiAContent)

// Register OranErrc as an error code enum to enable implicit conversion to
// std::error_code
// NOTE: This MUST come before any functions that use OranErrc with
// std::error_code
namespace std {
template <> struct is_error_code_enum<aerial::oran::OranErrc> : true_type {};
} // namespace std

namespace aerial::oran {

/**
 * Custom error category for ORAN errors
 *
 * This class provides human-readable error messages and integrates ORAN errors
 * with the standard C++ error handling system.
 */
class OranErrorCategory final : public std::error_category {
private:
    // Compile-time table indexed by the enum's underlying value
    static constexpr std::array<std::string_view, ::wise_enum::size<OranErrc>> KMESSAGES{
            "Success: Operation completed successfully",
            "Unsupported section type: Section type is not supported",
            "Section extensions not supported: Section extensions are only supported for section "
            "type 1",
            "Multiple extensions not supported: Multiple extensions in a single section are not "
            "yet supported",
            "MTU too small for ext11: MTU too small to hold a section with extType 11 bundle",
            "Ext11 bundles not initialized: Extension type 11 bundles data not initialized",
            "Ext11 BFW IQ not initialized: Extension type 11 BFW IQ data not initialized",
            "Ext11 BFW IQ size not set: Extension type 11 BFW IQ size not set",
            "Ext11 bundle BFW IQ not initialized: Extension type 11 bundle BFW IQ data not "
            "initialized",
            "Invalid buffer array: Invalid buffer array provided",
            "MTU cannot be zero: MTU must be non-zero, please provide a valid MTU value",
            "MTU too small for single section: MTU too small for even a single section",
            "Insufficient buffers: Insufficient buffers for packet fragmentation",
            "Bundle index out of bounds: Bundle index out of bounds",
            "Invalid PRB allocation rb_size zero: Invalid PRB allocation: rb_size is zero",
            "Invalid PRB allocation num_symbols zero: Invalid PRB allocation: num_of_symbols is "
            "zero",
            "Invalid PRB allocation exceeds slot: Invalid PRB allocation: symbol allocation "
            "exceeds slot boundary",
            "Too many sections for symbol: Too many sections for start symbol (exceeds "
            "MAX_CPLANE_SECTIONS)",
            "Too many PDUs: Number of PDUs exceeds maximum",
            "Invalid num antenna ports: Number of antenna ports cannot be zero",
            "PDU payload out of bounds: PDU parsing exceeded payload bounds",
            "Invalid SSB block index: SSB block index out of range for L_max",
            "Invalid CSI-RS config: Invalid CSI-RS configuration (row, freq_domain, or symbol)",
            "Multiple codewords not supported: PDSCH PDU with multiple codewords not supported",
            "Invalid parameter: Parameter value is invalid or out of range",
            "Section ID overlap: Section IDs would overlap between UL channel ranges",
            "Slot timing mismatch: UL_DCI SFN/slot doesn't match DL_TTI",
            "Too many CSI-RS: CSI-RS count exceeds MAX_CSIRS",
            "Too many CSI-RS overlaps: CSI-RS overlaps per chunk exceeds MAX_OVERLAPS_PER_CHUNK",
            "Too many PDSCH/CSI-RS mux entries: Mux entries exceeds MAX_MUX_ENTRIES",
            "Too many PDSCH allocations: PDSCH allocations exceed MAX_PDSCH_ALLOCS",
            "Port mask zero result: Computed port mask is zero after applying all rules",
            "Port mask dig_bf_streams zero: num_digital_bf_streams is zero when beamforming is "
            "required",
            "PMI index not found: PMI index not found in precoding config",
            "Symbol ID exceeds slot boundary: symbol_id >= 14 during C-plane to U-plane conversion",
            "Too many messages per symbol: Per-symbol message count exceeds maximum (240)",
            "Invalid PRBs per packet: packetization resolves to zero PRBs per packet",
            "Too many flows per slot: Distinct eAxC IDs exceed PARTIAL_UPLANE_MAX_FLOWS",
            "Invalid QAM modulation order: Unrecognized QAM mod order for modulation compression",
            "ModComp scaler encoding failed: Scaling value out of encodable range",
            "ModComp SE5 build failed: Failed to build modulation compression extension 5",
            "ModComp CSI-RS overlap build failed: Failed to build CSI-RS overlap dual-section SE5",
            "MTU too small for section header: MTU too small for section header size",
            "BFW cell index out of range: cell_index exceeds registered cell count",
            "BFW beam ID out of range: beam_id outside configured static range",
            "Invalid transaction ID: C-plane transaction ID is outside the configured workspace "
            "table",
            "Transaction not prepared: C-plane transaction has not been successfully prepared",
            "Transaction direction mismatch: C-plane transaction was prepared for the opposite "
            "direction",
            "Transaction cell mismatch: C-plane transaction belongs to a different cell than "
            "requested",
            "Invalid cell ID: cell ID is outside the configured cell table",
            "Dynamic BFW completion record not found: required dynamic BFW has no matching "
            "previous-slot completion record",
            "Too many sections per message: Section Type 1 message exceeds 8-bit section count",
            "Ext10 build failed: Failed to build ULPI-A section extension 10",
            "Ext24 build failed: Failed to build ULPI-A section extension 24",
            "Unsupported ULPI-A content: ULPI-A PUSCH content is not supported"};

    // Ensure KMESSAGES array size matches the number of enum values
    static_assert(
            KMESSAGES.size() == ::wise_enum::size<OranErrc>,
            "KMESSAGES array size must match the number of OranErrc enum values");

public:
    /**
     * Get the name of this error category
     *
     * @return The category name as a C-style string
     */
    [[nodiscard]] const char *name() const noexcept override { return "aerial::oran"; }

    /**
     * Get a descriptive message for the given error code
     *
     * @param[in] condition The error code value
     * @return A descriptive error message
     */
    [[nodiscard]] std::string message(const int condition) const override {
        const auto idx = static_cast<std::size_t>(condition);
        if (idx < KMESSAGES.size()) {
            return std::string{KMESSAGES.at(idx)};
        }
        return fmt::format("Unknown ORAN error: {}", condition);
    }

    /**
     * Map ORAN errors to standard error conditions where applicable
     *
     * @param[in] condition The error code value
     * @return The equivalent standard error condition, or a default-constructed
     * condition
     */
    [[nodiscard]] std::error_condition
    default_error_condition(const int condition) const noexcept override {
        switch (static_cast<OranErrc>(condition)) {
        case OranErrc::Success:
            return {};
        case OranErrc::InvalidBufferArray:
        case OranErrc::InvalidPrbAllocationRbSizeZero:
        case OranErrc::InvalidPrbAllocationNumSymbolsZero:
        case OranErrc::InvalidPrbAllocationExceedsSlot:
        case OranErrc::InvalidNumAntennaPorts:
        case OranErrc::PduPayloadOutOfBounds:
        case OranErrc::InvalidSsbBlockIndex:
        case OranErrc::InvalidCsiRsConfig:
        case OranErrc::InvalidParameter:
        case OranErrc::InvalidTransactionId:
        case OranErrc::TransactionNotPrepared:
        case OranErrc::TransactionDirectionMismatch:
        case OranErrc::TransactionCellMismatch:
        case OranErrc::InvalidCellId:
        case OranErrc::DynamicBfwCompletionRecordNotFound:
        case OranErrc::SectionIdOverlap:
        case OranErrc::SlotTimingMismatch:
        case OranErrc::TooManyCsiRs:
        case OranErrc::TooManyCsiRsOverlaps:
        case OranErrc::TooManyPdschCsiMuxEntries:
        case OranErrc::TooManyPdschAllocations:
        case OranErrc::PortMaskZeroResult:
        case OranErrc::PortMaskDigBfStreamsZero:
        case OranErrc::PmiIndexNotFound:
        case OranErrc::InvalidPrbsPerPacket:
        case OranErrc::InvalidQamModOrder:
        case OranErrc::MtuTooSmallForSectionHeader:
            return std::errc::invalid_argument;
        case OranErrc::InsufficientBuffers:
            return std::errc::no_buffer_space;
        case OranErrc::BundleIndexOutOfBounds:
        case OranErrc::SymbolIdExceedsSlotBoundary:
        case OranErrc::TooManyMessagesPerSymbol:
        case OranErrc::TooManyFlowsPerSlot:
        case OranErrc::BfwCellIndexOutOfRange:
        case OranErrc::BfwBeamIdOutOfRange:
        case OranErrc::TooManySectionsPerMessage:
            return std::errc::result_out_of_range;
        case OranErrc::UnsupportedSectionType:
        case OranErrc::SectionExtensionsNotSupported:
        case OranErrc::MultipleExtensionsNotSupported:
        case OranErrc::MultipleCodewordsNotSupported:
        case OranErrc::UnsupportedUlpiAContent:
            return std::errc::not_supported;
        default:
            // For ORAN-specific errors that don't map to standard conditions
            return std::error_condition{condition, *this};
        }
    }

    /**
     * Get the name of the error code enum value
     *
     * @param[in] condition The error code value
     * @return The enum name as a string
     */
    [[nodiscard]] static std::string_view name(const int condition) {
        return ::wise_enum::to_string(static_cast<OranErrc>(condition));
    }
};

/**
 * Get the singleton instance of the ORAN error category
 *
 * @return Reference to the ORAN error category
 */
[[nodiscard]] inline const OranErrorCategory &oran_category() noexcept {
    static const OranErrorCategory instance{};
    return instance;
}

/**
 * Create an error_code from an OranErrc value
 *
 * @param[in] errc The ORAN error code
 * @return A std::error_code representing the ORAN error
 */
[[nodiscard]] inline std::error_code make_error_code(const OranErrc errc) noexcept {
    return {static_cast<int>(errc), oran_category()};
}

/**
 * Check if an OranErrc represents success
 *
 * @param[in] errc The error code to check
 * @return true if the error code represents success, false otherwise
 */
[[nodiscard]] constexpr bool is_success(const OranErrc errc) noexcept {
    return errc == OranErrc::Success;
}

/**
 * Check if an error_code represents ORAN success
 *
 * An error code represents success if it evaluates to false (i.e., value is 0).
 * This works regardless of the category (system, task, etc.).
 *
 * @param[in] errc The error code to check
 * @return true if the error code represents success, false otherwise
 */
[[nodiscard]] inline bool is_oran_success(const std::error_code &errc) noexcept {
    return !errc; // std::error_code evaluates to false when value is 0 (success)
}

/**
 * Get the name of an OranErrc enum value
 *
 * @param[in] errc The error code
 * @return The enum name as a string
 */
[[nodiscard]] inline const char *get_error_name(const OranErrc errc) noexcept {
    return ::wise_enum::to_string(errc).data();
}

/**
 * Get the name of an OranErrc from a std::error_code
 *
 * @param[in] ec The error code
 * @return The enum name as a string, or "unknown" if not an ORAN error
 */
[[nodiscard]] inline const char *get_error_name(const std::error_code &ec) noexcept {
    if (ec.category() != oran_category()) {
        return "unknown";
    }
    return get_error_name(static_cast<OranErrc>(ec.value()));
}

} // namespace aerial::oran

#endif // AERIAL_ORAN_ORAN_ERRORS_HPP
