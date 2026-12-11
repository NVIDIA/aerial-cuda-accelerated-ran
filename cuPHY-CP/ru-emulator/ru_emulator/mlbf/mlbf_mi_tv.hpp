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

#ifndef RU_EMULATOR_MLBF_MI_TV_HPP_INCLUDED_
#define RU_EMULATOR_MLBF_MI_TV_HPP_INCLUDED_

#include <string_view>

#include "mlbf_mi.hpp"

namespace hdf5hpp {
class hdf5_file;
}

namespace ru::mlbf {

enum class PrgMapping { fixed, flexible };

/// @brief Load uncompressed bfwMlUeGrp<N> and its mapped SRS channel; never substitute rZF.
/// @param[in,out] file Open FAPI TV, read without modifying its datasets.
/// @param[in] pdu_name BFW PDU dataset defining topology and allocation.
/// @param[in] group Index N of the ML reference dataset.
/// @param[in] mapping Runtime SRS-to-BFW PRG gathering convention.
/// @return Owned, validated reference with precomputed MI.
/// @throws std::runtime_error Missing datasets, malformed types/shapes, nonfinite values
/// or incompatible topology/mapping. HDF5 reads and allocations may also throw.
[[nodiscard]] Reference load_reference(
        hdf5hpp::hdf5_file &file, std::string_view pdu_name, GroupIndex group, PrgMapping mapping);

} // namespace ru::mlbf
#endif
