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

find_package(CUDAToolkit REQUIRED)

# Try MATLAB first, fall back to Octave
find_package(Matlab COMPONENTS MX_LIBRARY MEX_COMPILER QUIET)

if(Matlab_FOUND)
    message(STATUS "MATLAB found -- building MEX with matlab_add_mex()")

    matlab_add_mex(NAME mex_tdl_chan SRC mex_tdl_chan.cpp)
    target_link_libraries(mex_tdl_chan gpu3gppchan CUDA::cuda_driver)

    matlab_add_mex(NAME mex_cdl_chan SRC mex_cdl_chan.cpp)
    target_link_libraries(mex_cdl_chan gpu3gppchan CUDA::cuda_driver)

    matlab_add_mex(NAME mex_sls_chan SRC mex_sls_chan.cpp)
    target_link_libraries(mex_sls_chan gpu3gppchan CUDA::cuda_driver)

    message(STATUS "MATLAB MEX targets: mex_tdl_chan, mex_cdl_chan, mex_sls_chan")

else()
    # Look for Octave mkoctfile
    find_program(MKOCTFILE mkoctfile)
    if(MKOCTFILE)
        message(STATUS "MATLAB not found, Octave mkoctfile found -- building MEX with mkoctfile --mex")

        set(MEX_SOURCES mex_tdl_chan.cpp mex_cdl_chan.cpp mex_sls_chan.cpp)
        set(MEX_TARGETS "")

        set(MEX_SHARED_HEADERS
            ${CMAKE_CURRENT_LIST_DIR}/mex_cuda_context.hpp)
        set(MEX_INCLUDE_ARGS
            -I${CMAKE_CURRENT_LIST_DIR}/../src
            -I${CMAKE_CURRENT_LIST_DIR}/../src/tdl_chan_src
            -I${CMAKE_CURRENT_LIST_DIR}/../src/cdl_chan_src
            -I${CMAKE_CURRENT_LIST_DIR}/../src/sls_chan_src
            -I${LIBCUDACXX_HOST_INCLUDE_DIR})
        foreach(MEX_INCLUDE_DIR IN LISTS CUDAToolkit_INCLUDE_DIRS HDF5_C_INCLUDE_DIRS)
            list(APPEND MEX_INCLUDE_ARGS -I${MEX_INCLUDE_DIR})
        endforeach()

        foreach(SRC IN LISTS MEX_SOURCES)
            get_filename_component(TARGET_NAME ${SRC} NAME_WE)
            add_custom_command(
                OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}.mex
                COMMAND ${MKOCTFILE} --mex
                    -DOCTAVE_MEX_FILE
                    ${MEX_INCLUDE_ARGS}
                    -L$<TARGET_FILE_DIR:gpu3gppchan>
                    -L${CUDAToolkit_LIBRARY_DIR}
                    -lgpu3gppchan -lcuda -lcurand -lyaml-cpp
                    -o ${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}.mex
                    ${CMAKE_CURRENT_LIST_DIR}/${SRC}
                DEPENDS ${CMAKE_CURRENT_LIST_DIR}/${SRC} ${MEX_SHARED_HEADERS} gpu3gppchan
                COMMENT "Building Octave MEX: ${TARGET_NAME}.mex"
                COMMAND_EXPAND_LISTS
                VERBATIM
            )
            list(APPEND MEX_TARGETS ${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}.mex)
        endforeach()

        add_custom_target(octave_mex ALL DEPENDS ${MEX_TARGETS})
        message(STATUS "Octave MEX targets: mex_tdl_chan.mex, mex_cdl_chan.mex, mex_sls_chan.mex")

    else()
        message(FATAL_ERROR "MATLAB/Octave MEX support was requested, but neither "
                            "MATLAB nor Octave mkoctfile was found. Install MATLAB "
                            "or octave-dev, or disable ACAR_GPU3GPPCHAN_BUILD_MATLAB.")
    endif()
endif()
