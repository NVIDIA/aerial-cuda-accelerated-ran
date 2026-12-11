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

#ifndef ML_BFW_WEIGHTS_H
#define ML_BFW_WEIGHTS_H

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

/*
 * MLBFWPK1: the host-side parser for the embedded FP16 weight blob.
 *
 * The layout is the versioned ML-BFW weight-pack format:
 *
 *   [0  ..8 )  magic "MLBFWPK1"
 *   [8  ..12)  uint32 version
 *   [12 ..16)  uint32 entry count
 *   [16 ..24)  uint64 data offset
 *   [24 ..data offset)  manifest: { uint32 name length, name bytes,
 *                                   uint64 payload offset, uint64 half count }
 *   [data offset..end)  FP16 payload
 *
 * Every offset is validated against the blob before any pointer is handed out,
 * because the blob is linked into the library and a malformed one would
 * otherwise become an out-of-bounds read inside the model.
 */

namespace ml_bfw {

class WeightPack final {
public:
    /** Load and validate an embedded packed-weight blob. @return true on success. */
    [[nodiscard]] bool loadBlob(const void* data, const std::size_t size) noexcept
    {
        reset();
        if (data == nullptr || size < kHeaderSize) {
            return fail("weight pack is null or too small");
        }

        try {
            const auto* first = static_cast<const uint8_t*>(data);
            m_blob.assign(first, first + size);
            return parse();
        } catch (...) {
            reset();
            return fail("host allocation failed while loading weight pack");
        }
    }

    /** Find a host weight tensor with the requested element count. @return Tensor or nullptr. */
    [[nodiscard]] const __half* tryHost(const std::string& name, const std::size_t count) const noexcept
    {
        const auto it = m_entries.find(name);
        if (it == m_entries.end() || it->second.count != count) {
            return nullptr;
        }
        return m_payload.data() + it->second.offset / sizeof(__half);
    }

    /** Return the latest parsing error. @return Null-terminated diagnostic text. */
    [[nodiscard]] const char* error() const noexcept { return m_error; }

private:
    struct Entry final {
        uint64_t offset{};
        uint64_t count{};
    };

    static constexpr std::size_t kHeaderSize = 24;
    static constexpr uint32_t kSupportedVersion = 1;

    template <typename T>
    [[nodiscard]] bool read(std::size_t& cursor, T& value) const noexcept
    {
        if (cursor > m_blob.size() || sizeof(T) > m_blob.size() - cursor) {
            return false;
        }
        std::memcpy(&value, m_blob.data() + cursor, sizeof(T));
        cursor += sizeof(T);
        return true;
    }

    [[nodiscard]] bool parse()
    {
        if (std::memcmp(m_blob.data(), "MLBFWPK1", 8) != 0) {
            return fail("weight-pack magic mismatch");
        }

        std::size_t cursor = 8;
        uint32_t version{};
        uint32_t entryCount{};
        uint64_t dataOffset{};
        if (!read(cursor, version) || !read(cursor, entryCount) || !read(cursor, dataOffset)) {
            return fail("truncated weight-pack header");
        }
        if (version != kSupportedVersion) {
            return fail("unsupported weight-pack version");
        }
        if (dataOffset < kHeaderSize || dataOffset > m_blob.size()) {
            return fail("weight-pack data offset is outside the blob");
        }
        if ((dataOffset % alignof(__half)) != 0) {
            return fail("weight-pack data offset is not aligned for __half");
        }
        constexpr std::size_t kMinimumEntryBytes = sizeof(uint32_t) + 2 * sizeof(uint64_t);
        if (entryCount > (dataOffset - cursor) / kMinimumEntryBytes) {
            return fail("weight-pack manifest count exceeds its byte range");
        }

        m_entries.reserve(entryCount);
        for (uint32_t index = 0; index < entryCount; ++index) {
            uint32_t nameLength{};
            if (!read(cursor, nameLength)
                || cursor > dataOffset
                || nameLength > dataOffset - cursor
                || 2 * sizeof(uint64_t) > dataOffset - cursor - nameLength) {
                return fail("truncated weight-pack manifest entry");
            }

            std::string name(reinterpret_cast<const char*>(m_blob.data() + cursor), nameLength);
            cursor += nameLength;
            Entry entry{};
            if (!read(cursor, entry.offset) || !read(cursor, entry.count)) {
                return fail("truncated weight-pack tensor metadata");
            }

            const uint64_t payloadBytes = static_cast<uint64_t>(m_blob.size() - dataOffset);
            if ((entry.offset % alignof(__half)) != 0
                || entry.offset > payloadBytes
                || entry.count > (payloadBytes - entry.offset) / sizeof(__half)) {
                return fail("weight-pack tensor range is outside the payload");
            }
            if (!m_entries.emplace(std::move(name), entry).second) {
                return fail("weight-pack contains a duplicate tensor name");
            }
        }
        if (cursor != dataOffset) {
            return fail("weight-pack manifest/data offset mismatch");
        }

        const std::size_t payloadBytes = m_blob.size() - dataOffset;
        if ((payloadBytes % sizeof(__half)) != 0) {
            return fail("weight-pack payload is not a whole number of FP16 values");
        }
        m_payload.resize(payloadBytes / sizeof(__half));
        if (payloadBytes != 0) {
            std::memcpy(m_payload.data(), m_blob.data() + dataOffset, payloadBytes);
        }

        m_error = "";
        return true;
    }

    [[nodiscard]] bool fail(const char* message) noexcept
    {
        m_entries.clear();
        m_error = message;
        return false;
    }

    void reset() noexcept
    {
        m_blob.clear();
        m_payload.clear();
        m_entries.clear();
        m_error = "";
    }

    std::vector<uint8_t> m_blob;
    // Typed staging owns real __half objects and provides the alignment/lifetime
    // required by callers. The packed byte blob remains the validated wire image.
    std::vector<__half> m_payload;
    std::unordered_map<std::string, Entry> m_entries;
    const char* m_error{""};
};

} // namespace ml_bfw

#endif // ML_BFW_WEIGHTS_H
