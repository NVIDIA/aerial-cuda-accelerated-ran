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

#ifndef CUPHY_ML_LIBRARY_PATH_HPP_INCLUDED_
#define CUPHY_ML_LIBRARY_PATH_HPP_INCLUDED_

#include <concepts>
#include <string>
#include <string_view>

#if defined(__linux__)
#include <dlfcn.h>
#include <link.h>
#endif

namespace cuphy::detail {

/**
 * @brief Copy a loaded object's path, retaining the configured name on query failure.
 * @param[in] library Open dlopen handle, valid throughout this synchronous call.
 * @param[in] configured Configured library name, used as the diagnostic fallback.
 * @param[in] query Callable accepting the handle and returning loader-owned path
 * text or nullptr on failure. The text must remain valid until copied here.
 * @param[in] error Synchronous dlerror-compatible callable; its state is thread-local.
 * @param[in] warn Synchronous warning sink; must not retain its borrowed text.
 * @return Owned filename text; no loader-owned pointer escapes.
 * @throws std::bad_alloc if copying fails; callback exceptions propagate.
 * @note Initialization only. The caller supplies platform-specific loader queries.
 */
template<std::invocable<void*> Query,
         std::invocable<> Error,
         std::invocable<const char*> Warning>
[[nodiscard]] std::string loadedLibraryPath(
    void* const library, const std::string_view configured,
    const Query query, const Error error, const Warning warn)
{
    std::string loaded{configured};
    error(); // Discard stale loader errors before querying this handle.
    const char* const path{query(library)};
    if (path != nullptr && path[0] != '\0') {
        loaded = path;
    } else {
        const char* const detail{error()};
        warn(detail != nullptr ? detail : "loader returned an empty object path");
    }
    return loaded;
}

#if defined(__linux__)
/**
 * @brief Copy a loaded object's path using a Linux link-map query.
 * @param[in] library Open dlopen handle, valid throughout this synchronous call.
 * @param[in] configured Configured library name, retained when no path is available.
 * @param[in] query Synchronous dlinfo-compatible callable.
 * @param[in] error Synchronous dlerror-compatible callable; its state is thread-local.
 * @param[in] warn Synchronous warning sink; must not retain its borrowed text.
 * @return Owned filename text; no loader-owned pointer escapes.
 * @throws std::bad_alloc if copying fails; callback exceptions propagate.
 * @note Initialization only. The handle must remain open until its path is copied.
 */
template<std::invocable<void*, int, void*> Query,
         std::invocable<> Error,
         std::invocable<const char*> Warning>
[[nodiscard]] std::string loadedLibraryPath(
    void* const library, const std::string_view configured,
    const Query query, const Error error, const Warning warn)
{
    return loadedLibraryPath(
        library, configured,
        [query](void* const handle) -> const char* {
            link_map* object{nullptr};
            return query(handle, RTLD_DI_LINKMAP, &object) == 0 && object != nullptr
                       ? object->l_name : nullptr;
        },
        error, warn);
}
#endif

} // namespace cuphy::detail

#endif // CUPHY_ML_LIBRARY_PATH_HPP_INCLUDED_
