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

#ifndef PYCUPHY_PUSCH_HPP
#define PYCUPHY_PUSCH_HPP

#include <memory>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/complex.h>
#include <nanobind/ndarray.h>

#include "cuphy_api.h"
#include "hdf5hpp.hpp"
#include "pycuphy_params.hpp"

namespace nb = nanobind;

namespace pycuphy {

class PuschPipeline {

public:

    PuschPipeline(const nb::object& statPrms, uint64_t cuStream);
    ~PuschPipeline();

    void setupPuschRx(const nb::object& dynPrms);
    void runPuschRx();
    void writeDbgBufSynch();

private:

    void createPuschRx(cudaStream_t cuStream);
    void destroyPuschRx();

    PuschParams                          m_puschParams;
    cuphyPuschRxHndl_t                   m_puschHandle;
    std::unique_ptr<hdf5hpp::hdf5_file>  m_debugFile;
};

} // namespace pycuphy

#endif // PYCUPHY_PUSCH_HPP