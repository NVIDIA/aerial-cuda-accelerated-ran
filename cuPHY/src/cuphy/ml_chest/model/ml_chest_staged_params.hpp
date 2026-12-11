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

#ifndef MLBASED_STAGED_PARAMS_HPP
#define MLBASED_STAGED_PARAMS_HPP

#include "ml_chest_embedded_weights.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

namespace mlbased::detail {

/** @brief Own a private embedded-parameter directory, including partially written packs. */
class StagedParams final {
public:
    StagedParams() = default;
    StagedParams(const StagedParams&) = delete;
    StagedParams& operator=(const StagedParams&) = delete;
    StagedParams(StagedParams&&) = delete;
    StagedParams& operator=(StagedParams&&) = delete;

    ~StagedParams() noexcept
    {
        if (!m_has_dir) {
            return;
        }
        // All paths are bounded literals. Cleanup must also work while new throws bad_alloc.
        for (const char* name : {"/params.bin", "/params.idx", "/hc_numerics.json"}) {
            char path[kPathSize];
            make_path(path, name);
            (void)::unlink(path);
        }
        (void)::rmdir(m_dir);
    }

    /**
     * @brief Write embedded weights; retain ownership on every error or exception path.
     * @param[out] error Description of a directory creation or file write failure.
     * @return True when all three files were written and closed successfully.
     * @throws std::exception If retrieving blobs or constructing an error message fails.
     */
    [[nodiscard]] bool stage(std::string& error)
    {
        if (m_has_dir) {
            error = "embedded weights have already been staged";
            return false;
        }
        for (const char* tmpl : {"/dev/shm/mlchest.XXXXXX", "/tmp/mlchest.XXXXXX"}) {
            std::snprintf(m_dir, sizeof(m_dir), "%s", tmpl);
            if (::mkdtemp(m_dir) != nullptr) {
                // Record ownership before any operation that can allocate or throw.
                m_has_dir = true;
                break;
            }
        }
        if (!m_has_dir) {
            error = "cannot create a staging directory for the embedded weights";
            return false;
        }
        return write("/params.bin", embeddedParamsBin(), error)
            && write("/params.idx", embeddedParamsIdx(), error)
            && write("/hc_numerics.json", embeddedHcNumerics(), error);
    }

    /** @brief Return the owned directory, or an empty string before directory creation.
     * @return Null-terminated path valid until this object is destroyed.
     */
    [[nodiscard]] const char* dir() const noexcept { return m_has_dir ? m_dir : ""; }

private:
    static constexpr std::size_t kDirSize = sizeof("/dev/shm/mlchest.XXXXXX");
    static constexpr std::size_t kPathSize = kDirSize + sizeof("/hc_numerics.json") - 1;

    void make_path(char (&path)[kPathSize], const char* name) const noexcept
    {
        std::snprintf(path, sizeof(path), "%s%s", m_dir, name);
    }

    bool write(const char* name, const EmbeddedBlob blob, std::string& error) const
    {
        char path[kPathSize];
        make_path(path, name);
        std::FILE* f = std::fopen(path, "wb");
        const bool ok = f && std::fwrite(blob.data, 1, blob.size, f) == blob.size;
        if (f && std::fclose(f) != 0) {
            error = std::string("closing ") + name + " failed";
            return false;
        }
        if (!ok) {
            error = std::string("writing embedded ") + name + " failed";
        }
        return ok;
    }

    char m_dir[kDirSize]{};
    bool m_has_dir{false};
};

} // namespace mlbased::detail

#endif // MLBASED_STAGED_PARAMS_HPP
