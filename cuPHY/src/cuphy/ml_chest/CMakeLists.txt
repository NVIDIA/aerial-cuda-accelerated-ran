# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# ----------------------------------------------------------------------
# One-symbol ML-based ChEst runtime library (C ABI mlbased*): the attention-only key-masked plan model (MODEL.md),
# vendored in model/third_party/ with the FP8 QAT weights model/weights/qat_bucket embedded through .incbin. cuphy dlopens the
# library when the chest factory YAML selects the ML-based ChEst estimator (examples/ch_est/chest_mlbased.yaml).
# Built when -DACAR_ENABLE_ML_CHEST=ON, with the plan table F = 192 / 384 / 768 / 1664 (ACAR_ML_CHEST_PLAN_MAX_PRBS="32;64;128;273", the
# default) and the weights model/weights/qat_bucket, when CMAKE_CUDA_ARCHITECTURES names a compute capability 12.0 and/or 12.1
# target.
# Device code: one sm_120f (family) cubin, which runs on every CC 12.x device: RTX PRO Blackwell (sm_120) and DGX Spark / GB10
# (sm_121). The family target keeps setmaxnreg (G12's 16-warp K2 engine); the baseline sm_120 target would not.
# ----------------------------------------------------------------------

# weights: ML_CHEST_WEIGHTS_DIR (empty = the in-tree weights)
set(ML_CHEST_WEIGHTS_DIR "" CACHE PATH
    "Directory with params.bin, params.idx and hc_numerics.json of the one-symbol model (empty: model/weights/qat_bucket)")
if (ML_CHEST_WEIGHTS_DIR STREQUAL "")
    set(_ml_chest_weights_dir "${CMAKE_CURRENT_LIST_DIR}/model/weights/qat_bucket")
else()
    set(_ml_chest_weights_dir "${ML_CHEST_WEIGHTS_DIR}")
endif()
cmake_path(NORMAL_PATH _ml_chest_weights_dir)
# (the resolved directory, read by the tests)
set(ML_CHEST_WEIGHTS_DIR_RESOLVED "${_ml_chest_weights_dir}" CACHE INTERNAL "resolved ML-based ChEst weights directory")

set(ML_CHEST_SKIP_REASON "")
if (NOT "${ML_CHEST_PLAN_MAX_PRBS_RESOLVED}" STREQUAL "32;64;128;273")
    set(ML_CHEST_SKIP_REASON
        "ACAR_ML_CHEST_PLAN_MAX_PRBS must be 32;64;128;273 (F = 192 / 384 / 768 / 1664), got '${ML_CHEST_PLAN_MAX_PRBS_RESOLVED}'")
elseif (NOT "${CMAKE_CUDA_ARCHITECTURES}" MATCHES "(^|;)12[01][af]?(-real|-virtual)?(;|$)")
    set(ML_CHEST_SKIP_REASON
        "CMAKE_CUDA_ARCHITECTURES must contain a 120 or 121 entry (120, 120a, 120f, 121, 121a, 121f; optional -real / -virtual), got '${CMAKE_CUDA_ARCHITECTURES}'")
elseif (CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.9)
    set(ML_CHEST_SKIP_REASON "the sm_120f family target needs CUDA 12.9 or newer (got ${CMAKE_CUDA_COMPILER_VERSION})")
else()
    foreach(_ml_chest_weight_file IN ITEMS params.bin params.idx hc_numerics.json)
        if (NOT EXISTS "${_ml_chest_weights_dir}/${_ml_chest_weight_file}")
            set(ML_CHEST_SKIP_REASON "weights are missing: ${_ml_chest_weights_dir}/${_ml_chest_weight_file}")
            break()
        endif()
    endforeach()
endif()
if (NOT ML_CHEST_SKIP_REASON)
    # params.bin is tracked with Git LFS; a non-hydrated clone leaves a text pointer that must not be embedded.
    file(READ "${_ml_chest_weights_dir}/params.bin" _ml_chest_weight_head LIMIT 40 HEX)
    if (_ml_chest_weight_head MATCHES "^76657273696f6e2068747470733a2f2f6769742d6c6673")
        set(ML_CHEST_SKIP_REASON
            "params.bin is a non-hydrated Git LFS pointer: ${_ml_chest_weights_dir}/params.bin (run 'git lfs pull' to enable)")
    endif()
endif()
if (ML_CHEST_SKIP_REASON)
    message(STATUS "One-symbol ML-based ChEst runtime library disabled: ${ML_CHEST_SKIP_REASON}")
    return()
endif()
# Device code of the runtime, independent of the SDK's list: 120f-real = one family cubin for CC 12.0 and 12.1. Override only for
# checks (e.g. "121a-real" compiles the chain for DGX Spark specifically; such a cubin does not load on CC 12.0).
set(ML_CHEST_CUDA_ARCHITECTURES "120f-real" CACHE STRING "CUDA_ARCHITECTURES of the ml_chest_runtime target")

# The chain kernels form one CUDA module: ml_chest_model.cu includes the kernel-family units (ml_chest_model_{g12,g2,k78,g4}.cu).
# ACAR_ML_CHEST_SPLIT_UNITS=ON (development builds only) compiles each family unit on its own instead: parallel, and a change to one
# family recompiles one unit, but every family is then its own CUDA module (measured: +1.5 / +6 / +8 us at plan 3, B 160 / 320 / 640,
# measured with the former concurrent plan-3 sub-chains, which interleaved launches of every module).
option(ACAR_ML_CHEST_SPLIT_UNITS "Compile the ml_chest kernel families as separate translation units / CUDA modules (development)" OFF)
set(_ml_chest_family_units)
if (ACAR_ML_CHEST_SPLIT_UNITS)
    set(_ml_chest_family_units model/ml_chest_model_g12.cu model/ml_chest_model_g2.cu model/ml_chest_model_k78.cu model/ml_chest_model_g4.cu)
endif()
add_library(ml_chest_runtime SHARED
    ml_chest_runtime.cpp
    ml_chest_runtime.h
    ml_chest_model.h
    model/ml_chest_model.cu
    ${_ml_chest_family_units}
    model/ml_chest_model_wide.cu
    model/ml_chest_embedded_weights.cpp
    model/ml_chest_embedded_weights.h)
add_library(ml_chest::runtime ALIAS ml_chest_runtime)
add_custom_target(ml_chest_runtimes DEPENDS ml_chest_runtime)
set_target_properties(ml_chest_runtime PROPERTIES
    CUDA_ARCHITECTURES "${ML_CHEST_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON)
# .incbin in this file resolves the blobs through the weights directory.
set_source_files_properties(model/ml_chest_embedded_weights.cpp PROPERTIES
    COMPILE_DEFINITIONS "ML_CHEST_WEIGHTS_DIR=\"${_ml_chest_weights_dir}\""
    OBJECT_DEPENDS "${_ml_chest_weights_dir}/params.bin;${_ml_chest_weights_dir}/params.idx;${_ml_chest_weights_dir}/hc_numerics.json")
target_include_directories(ml_chest_runtime
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}>
           $<INSTALL_INTERFACE:include>)
target_include_directories(ml_chest_runtime SYSTEM PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/model
    ${CMAKE_CURRENT_LIST_DIR}/model/third_party/core
    ${CMAKE_CURRENT_LIST_DIR}/model/third_party/chain
    ${CMAKE_CURRENT_LIST_DIR}/model/third_party/chain/common)
target_link_libraries(ml_chest_runtime PRIVATE
    CUDA::cuda_driver CUDA::cudart cuphy_ml_chest_plan_config sdk::options sdk::warnings)
if (ACAR_ML_CHEST_SPLIT_UNITS)
    target_compile_definitions(ml_chest_runtime PRIVATE MLC_SPLIT_UNITS=1)
endif()
# Keep the shared CUDA line-information policy without target_link_cuda(),
# which enables separable compilation and changes the chain's module behavior.
target_compile_options(ml_chest_runtime PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<OR:$<CONFIG:Debug,RelWithDebInfo>,$<BOOL:${ENABLE_LINE_INFO}>>>:--generate-line-info>)
target_compile_options(ml_chest_runtime PRIVATE
    # (-compress-all: every family unit's cubin compressed in the library, as the single unit's was by the size heuristic)
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr --extended-lambda -Xptxas=--uumn -Xfatbin=-compress-all
    # Diagnostics of the vendored kernels (unreachable loops, unused variables/functions).
    --diag-suppress=63,128,177,550>)
# Function-local statics of the vendored host code (attribute / geometry caches) would otherwise be emitted as STB_GNU_UNIQUE symbols,
# which the dynamic loader merges across every loaded copy of this library (even with RTLD_LOCAL): a second copy of the file would then
# skip its own one-time setup. Plain local symbols keep each copy of the library (one per cell) independent.
target_compile_options(ml_chest_runtime PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-fno-gnu-unique>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-gnu-unique>)
install(TARGETS ml_chest_runtime DESTINATION lib OPTIONAL)
install(FILES ml_chest_runtime.h ml_chest_model.h DESTINATION include)

# ML-based ChEst build loader search path.
if (BUILD_SHARED_LIBS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_property(TARGET cuphy APPEND PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:ml_chest_runtime>")
endif()
# End ML-based ChEst build loader search path.

message(STATUS
    "Using in-tree ML-based ChEst model source: ${CMAKE_CURRENT_LIST_DIR}/model/ml_chest_model.cu "
    "(weights: ${_ml_chest_weights_dir}; plans: ${_ml_chest_plan_max_prbs} PRBs; "
    "frequency rows: ${_ml_chest_plan_frequency_extents}; CUDA architectures: ${ML_CHEST_CUDA_ARCHITECTURES})")
