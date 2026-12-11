# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Standalone Windows examples link the thread-safe HDF5 DLL through
# gpu3gppchan. Stage it beside each executable instead of relying on PATH.
function(gpu3gppchan_stage_example_hdf5 target)
    if(WIN32 AND TARGET hdf5-shared)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "$<TARGET_FILE:hdf5-shared>" "$<TARGET_FILE_DIR:${target}>/"
            VERBATIM
        )
    endif()
endfunction()

add_subdirectory(fading_chan)
add_subdirectory(ofdm)
add_subdirectory(tdl_chan)
add_subdirectory(cdl_chan)
add_subdirectory(gauNoiseAdder)
add_subdirectory(sls_chan)
add_subdirectory(chan_cache_test)

add_custom_target(gpu3gppchan_examples
    DEPENDS
        cdl_chan_ex
        chan_cache_test
        fading_chan_ex
        gau_noise_adder_ex
        ofdm_mod_demod
        sls_chan_ex
        tdl_chan_ex
    COMMENT "Builds all gpu3gppchan example executables"
)
