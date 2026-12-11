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

// PDSCH downlink (encode):
//   +--------------+     +---------+     +-------------------+     +---------+     +------------+     +-------------+
//   |L2/MAC payload| --> |TB kernel| --> |AlignedBitRevBuffer| --> |alignedCb| --> |LDPC encoder| --> |rate matching|
//   +--------------+     +---------+     +-------------------+     +---------+     +------------+     +-------------+
//
// PDSCH downlink CRC data flow: source formats, buffers, and layouts.
//
// 2 source formats in TB payload:
//   - DirectInput: reads the raw TB payload directly.
//   - BitRevInput: Each byte in DirectInput is bit-reversed, still staying in their original byte-positions.
//
// 4 buffers hold data in these formats:
//   - Original TB buffer: DirectInput format, packed tight (byte-aligned only, no per-CB CRC/padding gaps).
//     The PDSCH API's own input, not written by any CRC kernel.
//   - AlignedBitRevBuffer: BitRevInput format. It is CB-segmented (each CB's own region, including
//     padding, is a "segment"); each CB-segment is word-aligned.
//   - PackedBitRevBuffer: BitRevInput format, packed like the Original TB buffer (no per-CB gaps), global memory.
//     Written by prepare_crc_buffers for pyAerial's CrcEncoder.
//   - stagedSharedMem: BitRevInput format, floor-aligned local shared-memory staging array (shmemBuf).
//
//   +---------------------+-------------+---------------+----------+---------------------+-----------------------------------+
//   | Buffer              | Format      | Layout        | Scope    | Written by          | Read by                           |
//   +---------------------+-------------+---------------+----------+---------------------+-----------------------------------+
//   | Original TB buffer  | DirectInput | packed        | external | (API input)         | TB kernel; generalCb (raw-direct) |
//   | AlignedBitRevBuffer | BitRevInput | CB-segmented  | global   | TB kernel           | alignedCb; generalCb (CLMAD-off)  |
//   | PackedBitRevBuffer  | BitRevInput | packed        | global   | prepare_crc_buffers | generalCb (alignedInput)          |
//   | stagedSharedMem     | BitRevInput | floor-aligned | shared   | generalCb           | generalCb                         |
//   +---------------------+-------------+---------------+----------+---------------------+-----------------------------------+
//
// The names above are shorthands. The following tables map them to the actual names in the code.
// (Only prepare_crc_buffers is itself a symbol)
//
//   shorthand           kernel
//   ------------------- -----------------------------------------------------------------
//   TB kernel           crcDownlinkPdschTransportBlockKernel<FromDirectInput>
//   alignedCb           crcDownlinkPdschAlignedCodeBlocksKernel
//   generalCb           crcDownlinkPdschCodeBlocksKernel
//   prepare_crc_buffers prepare_crc_buffers / prepare_crc_buffers_testing_mode
//
//   buffer role         backing storage
//   ------------------- -----------------------------------------------------------------
//   Original TB buffer  desc.d_inputTransportBlocks, or
//                       tbParams.tbStartAddr when that is nullptr, with inputIsBitRev == false.
//   PackedBitRevBuffer  the same field with inputIsBitRev == true. Original TB buffer and
//                       PackedBitRevBuffer are one allocation; "inputIsBitRev" indicates how to interpret
//                       its contents.
//   AlignedBitRevBuffer the CB-segmented region of desc.d_codeBlocks, written when inputIsBitRev == 0.
//   stagedSharedMem     shmemBuf, generalCb's extern __shared__ array.
//
// CLMAD-capable: the clmad.lo.u64 PTX carry-less multiply-add is usable.
//   It needs the CUPHY_ENABLE_CLMAD build option (default ON), CUDA 13.3+, and SM 8.0+.
//   CMake folds the first 2 into CUPHY_CLMAD_BUILD_ENABLED.
//   setupCrcEncodeImpl picks the CB kernel from CUPHY_CLMAD_BUILD_ENABLED.
//   CUPHY_CLMAD_AVAILABLE adds the SM 8.0+ test in device code and guards the kernel bodies,
//   so the host cannot dispatch on it.
//
// In production (PDSCH TX, non-TM TBs, CLMAD-capable):
//   - TB kernel reads DirectInput bytes, writes AlignedBitRevBuffer.
//   - alignedCb reads AlignedBitRevBuffer to compute each CB's CRC.
//
// PackedBitRevBuffer, stagedSharedMem, and generalCb only come into play for pyAerial's
// CrcEncoder, externally-supplied-TB-CRC mode, or builds without CLMAD (CUPHY_ENABLE_CLMAD=OFF
// or CUDA < 13.3, where alignedCb's body compiles to nothing).
// See the table below for those cases.
//
// Original TB buffer layout:
//   +------------------------+------------------------+------------------------+------------------------+
//   |        CB0 data        |      CB0 CRC(3B)       |        CB1 data        |          ...           |
//   +------------------------+------------------------+------------------------+------------------------+
//   Packed tight -- a CB boundary can fall on any byte, not necessarily a 4-byte (32-bit) word boundary.
//
// AlignedBitRevBuffer layout:   
//   +------------------------+------------------------+
//   |CB0 (totalCbWords words)|CB1 (totalCbWords words)|
//   |  data | CRC | padding  |  data | CRC | padding  |
//   +------------------------+------------------------+
//   Each CB is 4-byte-aligned; Each byte's bits individually reversed.

struct crcEncodeDescr
{
    uint32_t*     d_cbCRCs;                  /*!< Per-CB CRC output; repurposed as the AlignedBitRevBuffer workspace, holding no CRCs, when useAlignedBitRevTbBuffer is set. */
    uint32_t*     d_tbCRCs;
    const uint32_t* d_inputTransportBlocks;
    uint8_t*           d_codeBlocks;
    const PdschPerTbParams* d_tbPrmsArray;
    bool            reverseBytes;
    bool            inputIsBitRev;           /*!< Payload arrives already bit-reversed (PackedBitRevBuffer); mirrors cuphySetupCrcEncode's inputIsBitRev. */
    bool            codeBlocksOnly;          /*!< Per-CB CRCs only; the TB kernel is not launched and TB CRCs come from the caller. */
    bool            useAlignedBitRevTbBuffer; /*!< Derived in setupCrcEncodeImpl, not passed in; implies !inputIsBitRev && !codeBlocksOnly. */
};
typedef struct crcEncodeDescr crcEncodeDescr_t;

struct prepareCrcEncodeDescr
{
    uint32_t                offset[PDSCH_MAX_UES_PER_CELL_GROUP]; //FIXME keep first field; used only for TBs in testing mode (TM)
    const uint32_t*         d_inputOrigTBs;
    uint32_t*               d_inputTBs;
    uint32_t*               d_inputTBsTM;
    const PdschPerTbParams* d_tbPrmsArray;
};
typedef struct prepareCrcEncodeDescr prepareCrcEncodeDescr_t;
