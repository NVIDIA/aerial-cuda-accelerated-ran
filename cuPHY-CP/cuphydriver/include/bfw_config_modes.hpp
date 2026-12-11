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

#ifndef CUPHYDRIVER_BFW_CONFIG_MODES_HPP_INCLUDED_
#define CUPHYDRIVER_BFW_CONFIG_MODES_HPP_INCLUDED_

#include <cstdint>

namespace nv {

/** Master DL ML-BFW selection, independent of dynamic mMIMO enablement. */
enum class MlBfwMode : std::uint8_t
{
    disabled,
    enabled
};

/** Dynamic mMIMO enablement required by ML-BFW. */
enum class MmimoMode : std::uint8_t
{
    disabled,
    enabled
};

} // namespace nv

#endif // CUPHYDRIVER_BFW_CONFIG_MODES_HPP_INCLUDED_
