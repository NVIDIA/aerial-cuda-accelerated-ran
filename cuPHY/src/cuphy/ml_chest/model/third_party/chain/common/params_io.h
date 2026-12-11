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

#ifndef CUPHY_ML_CHEST_MODEL_CHAIN_COMMON_PARAMS_IO_H
#define CUPHY_ML_CHEST_MODEL_CHAIN_COMMON_PARAMS_IO_H

// Host-side loader for exported chain parameters (flat .bin + text .idx).

#include <charconv>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mlchest {

struct Tensor {
    std::vector<int> shape;
    std::vector<float> f;   // fp32 values (dtype f32)
    std::vector<int> i;     // int32 values (dtype i32)
    std::vector<uint8_t> u; // raw bytes (dtype u8: FP8 E4M3 weight codes)
    size_t numel() const { size_t n = 1; for (int d : shape) n *= static_cast<size_t>(d); return n; }
};

/** @brief Invalid or unavailable exported parameter data; caught at model initialization. */
class ParameterError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/** Check a summed relative index before indexing one head's positional embedding.
 * @param[in] first First signed relative-index component.
 * @param[in] second Second signed relative-index component.
 * @param[in] extent Number of embedding positions for one attention head.
 * @param[in] context Packer name included in failure diagnostics.
 * @return The representable index in [0, extent).
 * @throws ParameterError If addition would overflow or the index is out of bounds.
 */
[[nodiscard]] inline int checked_relative_index(int first, int second, int extent, std::string_view context)
{
    if ((second > 0 && first > std::numeric_limits<int>::max() - second)
        || (second < 0 && first < std::numeric_limits<int>::min() - second)) {
        throw ParameterError(std::string(context) + ": relative index sum overflow");
    }
    const int index = first + second;
    if (index < 0 || index >= extent) {
        throw ParameterError(std::string(context) + ": relative index outside positional embedding bounds");
    }
    return index;
}

class Blob final {
public:
    /**
     * @brief Load a flat exported tensor index and binary at initialization.
     * @param[in] prefix Path without the .idx/.bin suffix.
     * @param[in] canonical_index Optional trusted exported index text (not the override's index).
     * When supplied, every tensor must match its canonical dtype and exact shape before
     * any payload is loaded. Unused skip_norm smooth-clamp aliases may be omitted.
     * @throws ParameterError On invalid files, schema, or tensor data. Allocation errors propagate.
     */
    explicit Blob(const std::string& prefix, std::optional<std::string_view> canonical_index = std::nullopt) {
        std::ifstream idx(prefix + ".idx");
        if (!idx) throw ParameterError("cannot open " + prefix + ".idx");
        const auto entries = parse_index(idx, prefix + ".idx");
        if (canonical_index) {
            std::istringstream schema{std::string(*canonical_index)};
            validate_schema(entries, parse_index(schema, "canonical parameter index"));
        }
        std::ifstream bin(prefix + ".bin", std::ios::binary | std::ios::ate);
        if (!bin) throw ParameterError("cannot open " + prefix + ".bin");
        const std::streamoff end = bin.tellg();
        if (end < 0) throw ParameterError("cannot size " + prefix + ".bin");
        // Validate all extents before any payload allocation; subtraction avoids offset+size overflow.
        for (const auto& [name, e] : entries) {
            if (std::cmp_greater(e.offset, end) || std::cmp_greater(e.bytes, end - static_cast<std::streamoff>(e.offset)))
                throw ParameterError("binary extent out of range: " + name);
        }
        for (const auto& [name, e] : entries) {
            Tensor t;
            t.shape = e.shape;
            bin.seekg(static_cast<std::streamoff>(e.offset));
            if (!bin) throw ParameterError("cannot seek tensor: " + name);
            char* dst = nullptr;
            if (e.dtype == "f32") { t.f.resize(e.count); dst = reinterpret_cast<char*>(t.f.data()); }
            else if (e.dtype == "i32") { t.i.resize(e.count); dst = reinterpret_cast<char*>(t.i.data()); }
            else { t.u.resize(e.count); dst = reinterpret_cast<char*>(t.u.data()); }
            bin.read(dst, static_cast<std::streamsize>(e.bytes));
            if (!bin || !std::cmp_equal(bin.gcount(), e.bytes)) throw ParameterError("short tensor read: " + name);
            // FP8 weight tensors use weight_q; unrelated byte tensors retain their full value range.
            if (e.dtype == "u8" && (name == "weight_q" || name.ends_with(".weight_q"))) {
                for (const auto code : t.u) {
                    if ((code & 0x7f) == 0x7f) throw ParameterError("FP8 E4M3 NaN weight code: " + name);
                }
            }
            map_.emplace(name, std::move(t));
        }
    }
    [[nodiscard]] const Tensor& at(const std::string& name) const {
        auto it = map_.find(name);
        if (it == map_.end()) throw ParameterError("missing tensor: " + name);
        return it->second;
    }
    [[nodiscard]] const float* f32(const std::string& name) const {
        const auto& t = at(name);
        if (t.f.empty()) throw ParameterError("tensor is not f32: " + name);
        return t.f.data();
    }
    [[nodiscard]] const uint8_t* u8(const std::string& name) const {
        const auto& t = at(name);
        if (t.u.empty()) throw ParameterError("tensor is not u8: " + name);
        return t.u.data();
    }
    [[nodiscard]] bool has(const std::string& name) const { return map_.count(name) != 0; }
private:
    struct Entry final {
        std::string dtype;
        std::vector<int> shape;
        std::size_t offset{};
        std::size_t count{1}; // Rank zero is an exported scalar.
        std::size_t bytes{};
    };
    using Index = std::map<std::string, Entry>;

    static std::size_t unsigned_field(std::string_view token, const std::string& context) {
        std::size_t value{};
        const auto result = std::from_chars(token.data(), token.data() + token.size(), value);
        if (result.ec != std::errc{} || result.ptr != token.data() + token.size())
            throw ParameterError(context + ": invalid unsigned integer");
        return value;
    }

    static Index parse_index(std::istream& in, const std::string& source) {
        static_assert(sizeof(float) == 4 && sizeof(int) == 4, "export uses f32 and i32");
        Index entries;
        std::string line;
        std::size_t line_number{};
        while (std::getline(in, line)) {
            ++line_number;
            const auto comment = line.find('#');
            if (comment != std::string::npos) line.erase(comment);
            std::istringstream ss(line);
            std::string name, offset, rank, dim, extra;
            if (!(ss >> name)) continue;
            const std::string context = source + ":" + std::to_string(line_number) + " (" + name + ")";
            Entry e;
            if (!(ss >> e.dtype >> offset >> rank)) throw ParameterError(context + ": truncated index entry");
            if (e.dtype != "f32" && e.dtype != "i32" && e.dtype != "u8")
                throw ParameterError(context + ": unknown dtype " + e.dtype);
            e.offset = unsigned_field(offset, context);
            const auto nd = unsigned_field(rank, context);
            if (nd > line.size()) throw ParameterError(context + ": invalid rank");
            for (std::size_t d = 0; d < nd; ++d) {
                if (!(ss >> dim)) throw ParameterError(context + ": missing dimension");
                const auto n = unsigned_field(dim, context);
                if (n == 0 || std::cmp_greater(n, std::numeric_limits<int>::max()))
                    throw ParameterError(context + ": invalid dimension");
                if (e.count > std::numeric_limits<std::size_t>::max() / n)
                    throw ParameterError(context + ": element count overflow");
                e.count *= n;
                e.shape.push_back(static_cast<int>(n));
            }
            if (ss >> extra) throw ParameterError(context + ": trailing index fields");
            const std::size_t width = e.dtype == "u8" ? 1 : 4;
            if (e.count > std::numeric_limits<std::size_t>::max() / width)
                throw ParameterError(context + ": byte count overflow");
            e.bytes = e.count * width;
            if (std::cmp_greater(e.offset, std::numeric_limits<std::streamoff>::max()) ||
                std::cmp_greater(e.bytes, std::numeric_limits<std::streamsize>::max()))
                throw ParameterError(context + ": stream extent overflow");
            if (!entries.emplace(name, std::move(e)).second) throw ParameterError(context + ": duplicate tensor");
        }
        if (in.bad() || (in.fail() && !in.eof())) throw ParameterError(source + ": index read failed");
        if (entries.empty()) throw ParameterError(source + ": empty tensor index");
        return entries;
    }

    static bool unused_smooth_alias(const std::string& name, const Index& entries, const Index& schema) {
        // These are the lazy fallbacks in K78 skip_norm1 / PS1. Keep clamp_ta required:
        // its presence is also the PS1 smooth-recipe gate, even with exported sm_tlo.
        const std::string pn = "dec_stages.1.up.skip_norm";
        for (const auto& [legacy, smooth] : {std::pair{".clamp_a", ".sm_lo"},
                                           std::pair{".clamp_b", ".sm_hi"},
                                           std::pair{".clamp_tb", ".sm_thi"}}) {
            if (name == pn + legacy) return entries.count(pn + smooth) != 0 && schema.count(pn + smooth) != 0;
        }
        return false;
    }

    static void validate_schema(const Index& entries, const Index& schema) {
        for (const auto& [name, expected] : schema) {
            const auto found = entries.find(name);
            if (found == entries.end()) {
                if (unused_smooth_alias(name, entries, schema)) continue;
                throw ParameterError("missing required tensor: " + name);
            }
            if (found->second.dtype != expected.dtype || found->second.shape != expected.shape)
                throw ParameterError("tensor dtype/shape does not match canonical index: " + name);
        }
        for (const auto& entry : entries) {
            if (schema.count(entry.first) == 0) throw ParameterError("tensor absent from canonical index: " + entry.first);
        }
    }

    std::map<std::string, Tensor> map_;
};

}  // namespace mlchest

#endif // CUPHY_ML_CHEST_MODEL_CHAIN_COMMON_PARAMS_IO_H
