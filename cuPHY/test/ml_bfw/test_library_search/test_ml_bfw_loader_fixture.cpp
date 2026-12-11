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

#if defined(ML_BFW_LOADER_RUNTIME)
extern "C" int mlBfwLoaderProbe() noexcept
{
    return ML_BFW_LOADER_ID;
}
#elif defined(ML_BFW_LOADER_CALLER)
#include "ml_library_path.hpp"

#include <cstring>
#include <iostream>
#include <memory>
#include <type_traits>

extern "C" int mlBfwLoaderInspect(const char* const configured)
{
    const auto closeLibrary{[](void* const handle) { dlclose(handle); }};
    const std::unique_ptr<void, decltype(closeLibrary)> library{
        dlopen(configured, RTLD_NOW | RTLD_LOCAL), closeLibrary};
    if(library == nullptr)
    {
        std::cerr << "failed to load '" << configured << "': " << dlerror() << '\n';
        return -1;
    }
    const auto path{cuphy::detail::loadedLibraryPath(
        library.get(), configured, dlinfo, dlerror,
        [](const char* const error) { std::cerr << "path query warning: " << error << '\n'; })};
    std::cout << "loaded_library='" << path << "'\n";
    using Probe = std::add_pointer_t<int()>;
    void* symbol{dlsym(library.get(), "mlBfwLoaderProbe")};
    if(symbol == nullptr)
    {
        std::cerr << "missing probe symbol: " << dlerror() << '\n';
        return -1;
    }
    Probe probe{};
    static_assert(sizeof(probe) == sizeof(symbol));
    std::memcpy(&probe, &symbol, sizeof(probe));
    return probe();
}
#else
#include <charconv>
#include <iostream>
#include <string_view>

extern "C" int mlBfwLoaderInspect(const char* configured);

int main(const int argc, char** const argv)
{
    if(argc != 3)
    {
        std::cerr << "expected a library name and probe ID\n";
        return 1;
    }
    int expected{};
    const std::string_view text{argv[2]};
    const auto parsed{std::from_chars(text.data(), text.data() + text.size(), expected)};
    if(parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
    {
        std::cerr << "invalid probe ID\n";
        return 1;
    }
    const int actual{mlBfwLoaderInspect(argv[1])};
    if(actual != expected)
    {
        std::cerr << "probe ID mismatch: actual=" << actual << " expected=" << expected << '\n';
        return 1;
    }
    return 0;
}
#endif
