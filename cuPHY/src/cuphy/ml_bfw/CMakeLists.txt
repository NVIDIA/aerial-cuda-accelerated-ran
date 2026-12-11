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
# ML-based BFW runtime library - in-tree ML-BFW model and embedded weights
#
# Contract v5: one runtime library serves every topology its extents in
# ml_bfw_model.h admit, selected per UE group at bind() rather than per build.
# Configuring with -DACAR_ENABLE_ML_BFW=ON builds the library as part of the
# default target; `cmake --build <build-dir> --target ml_bfw_runtimes` still
# builds just it.
# cuphy only dlopens the library at runtime when the BFW YAML selects the
# ML-based algorithm.
# ----------------------------------------------------------------------

# model/ml_bfw_model_impl.cu owns both Aerial adaptation kernels and the
# unfolded-WMMSE FP32 core, plus the topology registry and the per-topology
# window routing contract v5 added. An override via
# ML_BFW_MODEL_SOURCE must implement v2 and remain free of cuBLAS/cuSOLVER.
set(ML_BFW_MODEL_SOURCE_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/model/ml_bfw_model_impl.cu")
set(ML_BFW_MODEL_WEIGHTS_DIR_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/weights")
set(ML_BFW_MODEL_SOURCE "${ML_BFW_MODEL_SOURCE_DEFAULT}"
    CACHE FILEPATH "In-tree ml_bfw::IModel implementation")
set(ML_BFW_MODEL_WEIGHTS_DIR "${ML_BFW_MODEL_WEIGHTS_DIR_DEFAULT}"
    CACHE PATH "Directory containing ML-BFW build-time weights")

set(ML_BFW_RUNTIME_SKIP_REASON "")
if (NOT EXISTS "${ML_BFW_MODEL_SOURCE}")
    set(ML_BFW_RUNTIME_SKIP_REASON "model source is missing: ${ML_BFW_MODEL_SOURCE}")
endif()

# The solver core is imported code with known NVCC and host warnings. Keep the
# runtime and integration sources strict through sdk::warnings, but silence
# warnings from the imported translation units so they do not obscure actionable
# logs.
#
# pg_*.cu are imported verbatim from the qualified model snapshot. Only these
# carry the blanket suppression.
set(ML_BFW_MODEL_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/model/pg_rzf.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/model/pg_gram.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/model/pg_aux.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/model/pg_phys.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/model/pg_glue.cu")

# ptxas schedules a whole PTX module at once, so an edit anywhere in a
# translation unit reshuffles the SASS of every kernel in it -- worth a few
# percent either way on the latency-critical solvers, deterministic per source
# but unpredictable in direction. The checkpoint pins these to a single
# compilation thread so their schedule is reproducible, and keeps the Gram
# kernels in their own unit so that editing them cannot perturb rZF. Both are
# codegen-only: the kernels, launch bounds and arithmetic order are unchanged,
# so results stay bit-identical. pg_glue.cu is deliberately left unpinned --
# pinning it measured slower for those memory-bound kernels.
set(ML_BFW_PINNED_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/model/pg_rzf.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/model/pg_gram.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/model/pg_aux.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/model/ml_bfw_body.cu")

# pg_phys.cu is pinned for the same reason, and is listed apart only because it
# also carries a register cap of its own. It hosts the K32 Woodbury solver, the
# pipeline's single largest stage, and it is the one unit the checkpoint pins
# that this build did not, which left the stage worth the most as the only one
# free to draw. It draws: compiling it three times under multi-threaded ptxas
# (CUDA 13.3, sm_120a) allocated 140/133/132 registers to the three heaviest
# instantiations once and 118/118/102 the other two times, so two builds in
# three shipped a schedule the checkpoint never measured. --split-compile=1
# reproduces the first allocation every time.
#
# Preserve the checkpoint's translation-unit register cap of 140. Woodbury
# kernels additionally declare shape-specific __maxnreg__ limits in pg_phys.cu.
# Changes to those limits or kernel code require resource/spill inspection and
# end-to-end measurements on the resulting binary; the historical allocations
# above do not establish the resource usage of a new specialization.
set(ML_BFW_PHYS_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/model/pg_phys.cu")

# ml_bfw_body.cu and ml_bfw_glue.cu are cuPHY's own: the embedded-weight
# body wrapper and the inactive-entry kernels, which exist precisely so that
# everything else can stay verbatim. They stay strict under sdk::warnings, so a
# defect in the adapter code fails the build rather than scrolling past. The
# body wrapper has to instantiate the imported pipeline templates, and their
# warnings surface at the instantiation; it scopes those to the imported
# #includes with pragmas instead of disarming the whole translation unit.
set(ML_BFW_CUPHY_OWNED_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/model/ml_bfw_glue.cu")
set(ML_BFW_BODY_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/model/ml_bfw_body.cu")
if (NOT ML_BFW_RUNTIME_SKIP_REASON)
    # 177 unused, 550 set-but-unused, 128 unreachable loop. The last one is what
    # a compile-time-specialized kernel looks like to -Werror=all-warnings: the
    # vectorized S/T store in wmmse_aux.h guards on `(oStride & 1) == 0` so an
    # odd stride falls back to scalar, and for the deployed instantiations
    # oStride constant-folds even, leaving that fallback provably dead. The guard
    # still has to be there for the mixed-rank shapes that do reach it. Suppress,
    # never hand-edit: these are verbatim champion sources.
    set_property(SOURCE "${ML_BFW_MODEL_SOURCE}" ${ML_BFW_MODEL_SOURCES}
        APPEND PROPERTY COMPILE_OPTIONS
        $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=128,177,550>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-w>)
    set_property(SOURCE ${ML_BFW_PINNED_SOURCES}
        APPEND PROPERTY COMPILE_OPTIONS
        $<$<COMPILE_LANGUAGE:CUDA>:--split-compile=1>)
    # Source-level options are appended after the target's, so this
    # --maxrregcount is the one ptxas honours. Excluded from Debug for the same
    # reason the target's cap is: it fights -G's own register usage.
    set_property(SOURCE "${ML_BFW_PHYS_SOURCE}"
        APPEND PROPERTY COMPILE_OPTIONS
        $<$<COMPILE_LANGUAGE:CUDA>:--split-compile=1>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:--maxrregcount=140>)
endif()

option(ACAR_ML_BFW_L2_PERSIST
    "Use the caller-reserved persisting L2 budget for MLBF channel cache hints" OFF)

# Weight blob, input SNR rescale and rZF regularizer live in their own module so
# test_ml_bfw_weight_set.cmake can exercise the cache handling and the pairing.
include("${CMAKE_CURRENT_LIST_DIR}/ml_bfw_weight_set.cmake")
if (NOT ML_BFW_RUNTIME_SKIP_REASON)
    if (NOT EXISTS "${ML_BFW_MODEL_WEIGHT_FILE}")
        set(ML_BFW_RUNTIME_SKIP_REASON
            "weight file is missing: ${ML_BFW_MODEL_WEIGHT_FILE}")
    else()
        # A blob tracked with Git LFS leaves a small text pointer in a
        # non-hydrated clone, which must not be embedded as model weights.
        file(READ "${ML_BFW_MODEL_WEIGHT_FILE}" ML_BFW_WEIGHT_HEAD LIMIT 40 HEX)
        if (ML_BFW_WEIGHT_HEAD MATCHES "^76657273696f6e2068747470733a2f2f6769742d6c6673")
            set(ML_BFW_RUNTIME_SKIP_REASON
                "weight file is a non-hydrated Git LFS pointer: ${ML_BFW_MODEL_WEIGHT_FILE} (run 'git lfs pull' to enable)")
        endif()
    endif()
endif()

if (ML_BFW_RUNTIME_SKIP_REASON)
    message(FATAL_ERROR
        "ACAR_ENABLE_ML_BFW=ON requires the ML-BFW runtime assets: ${ML_BFW_RUNTIME_SKIP_REASON}")
endif()

set(ML_BFW_WEIGHT_ID "ml_bfw_weights_bin")
set(ML_BFW_WEIGHT_STAGED_FILE
    "${CMAKE_CURRENT_BINARY_DIR}/ml_bfw_embedded_weights/${ML_BFW_WEIGHT_ID}")
set(ML_BFW_WEIGHT_OBJECT
    "${CMAKE_CURRENT_BINARY_DIR}/ml_bfw_embedded_weights/${ML_BFW_WEIGHT_ID}.o")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/ml_bfw_embedded_weights")
add_custom_command(
    OUTPUT "${ML_BFW_WEIGHT_OBJECT}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ML_BFW_MODEL_WEIGHT_FILE}" "${ML_BFW_WEIGHT_STAGED_FILE}"
    COMMAND ${CMAKE_LINKER} -r -b binary -z noexecstack
            -o "${ML_BFW_WEIGHT_OBJECT}" "${ML_BFW_WEIGHT_ID}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/ml_bfw_embedded_weights"
    DEPENDS "${ML_BFW_MODEL_WEIGHT_FILE}"
    COMMENT "Embedding ML-BFW weight ml_bfw_weights.bin"
    VERBATIM)
set_source_files_properties("${ML_BFW_WEIGHT_OBJECT}"
    PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
set(ML_BFW_EMBEDDED_WEIGHT_OBJECTS "${ML_BFW_WEIGHT_OBJECT}")
set(ML_BFW_EMBEDDED_WEIGHT_DECLARATIONS
    "extern const unsigned char _binary_${ML_BFW_WEIGHT_ID}_start[];\nextern const unsigned char _binary_${ML_BFW_WEIGHT_ID}_end[];\n")
set(ML_BFW_EMBEDDED_WEIGHT_ENTRIES
    "    {\"ml_bfw_weights.bin\", _binary_${ML_BFW_WEIGHT_ID}_start, _binary_${ML_BFW_WEIGHT_ID}_end},\n")

set(ML_BFW_EMBEDDED_WEIGHTS_SOURCE
    "${CMAKE_CURRENT_BINARY_DIR}/ml_bfw_embedded_weights/ml_bfw_embedded_weights.cpp")
configure_file(
    model/ml_bfw_embedded_weights.cpp.in
    "${ML_BFW_EMBEDDED_WEIGHTS_SOURCE}"
    @ONLY)

# ml_bfw_configure_model_target(<target>)
# Apply the ML-BFW runtime's language standards, include paths, CUDA flags and
# compile definitions (rank caps, L2 persistence, rZF regularizer) to <target>.
function(ml_bfw_configure_model_target target_name)
    # Host code follows C++20 while CUDA translation units retain the
    # repository-wide device C++17 contract.
    set_target_properties(${target_name} PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION OFF)
    target_include_directories(${target_name} PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include>)
    target_include_directories(${target_name} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../..
        ${CMAKE_CURRENT_SOURCE_DIR}/model
        ${ML_BFW_MODEL_WEIGHTS_DIR})
    target_link_libraries(${target_name} PRIVATE
        CUDA::cuda_driver
        CUDA::cudart
        aerial_utils
        nvlog
        sdk::options
        sdk::warnings)
    target_link_cuda(${target_name})
    # ML_BFW_CAP_DEFINITIONS is empty unless ACAR_ML_BFW_FULL_RANK was requested,
    # in which case the parent scope set it and cuphy itself carries the same list.
    # It is inherited rather than recomputed here so the two sides of the dlopen
    # boundary cannot drift: the module refuses a library whose reported extents
    # disagree with the header it was compiled against.
    if (ML_BFW_CAP_DEFINITIONS)
        target_compile_definitions(${target_name} PUBLIC
            ${ML_BFW_CAP_DEFINITIONS})
    endif()
    target_compile_definitions(${target_name} PRIVATE
        ML_BFW_L2_PERSIST=$<BOOL:${ACAR_ML_BFW_L2_PERSIST}>
        ML_BFW_INPUT_SNR_SCALE=$<BOOL:${ACAR_ML_BFW_INPUT_SNR_SCALE}>)
    target_compile_definitions(${target_name} PRIVATE ${ML_BFW_RZF_DEFINITIONS})
    target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${CUPHY_OPTS}>
        # The solver uses tensor-core intrinsics and relaxed-constexpr device
        # helpers throughout; --use_fast_math is what the checkpoint's Gate-1 L2
        # parity and Gate-2 KPI were measured with, so it is not optional.
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
        # Debug builds (CMAKE_BUILD_TYPE=Debug, e.g. for cuda-gdb) trade the
        # checkpoint-matching perf flags for device line info/symbols instead:
        # -G disables optimizations, which makes --use_fast_math irrelevant and
        # --maxrregcount actively harmful (it fights -G's own register usage).
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:--use_fast_math>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:--maxrregcount=128>)
endfunction()

# add_ml_bfw_runtime(<target>)
# Create the dlopen'd ML-BFW runtime shared library <target> from the model
# sources and embedded weights, configured by ml_bfw_configure_model_target.
function(add_ml_bfw_runtime target_name)
    # In ALL: the runtime is a dlopen'd artifact with no link dependency to
    # pull it in, so excluding it left an -DACAR_ENABLE_ML_BFW=ON build with no
    # library at all. ACAR_ENABLE_ML_BFW is already opt-in and defaults OFF, so
    # requesting it is enough to mean "build it".
    add_library(${target_name} SHARED
        ml_bfw_runtime.cpp
        ${ML_BFW_MODEL_SOURCE}
        ${ML_BFW_MODEL_SOURCES}
        ${ML_BFW_CUPHY_OWNED_SOURCES}
        "${ML_BFW_EMBEDDED_WEIGHTS_SOURCE}"
        ${ML_BFW_EMBEDDED_WEIGHT_OBJECTS}
        ml_bfw_runtime.h
        ml_bfw_model.h)
    ml_bfw_configure_model_target(${target_name})
    # The full-rank body peaks near 10 GiB for five GPU architectures; the
    # remaining runtime files fit the 3500-MiB CUDA allowance. Pool selection
    # is per target, so isolate the body while preserving its compile flags.
    add_library(${target_name}_heavy_obj OBJECT "${ML_BFW_BODY_SOURCE}")
    ml_bfw_configure_model_target(${target_name}_heavy_obj)
    set_target_properties(${target_name}_heavy_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(${target_name}_heavy_obj PRIVATE ${target_name}_EXPORTS)
    cuphy_target_compile_pool(${target_name}_heavy_obj "${ACAR_HEAVY_POOL_NAME}")
    cuphy_target_compile_pool(${target_name} "${ACAR_CUDA_POOL_NAME}")
    target_sources(${target_name} PRIVATE $<TARGET_OBJECTS:${target_name}_heavy_obj>)
    install(TARGETS ${target_name} DESTINATION lib OPTIONAL)
endfunction()

add_ml_bfw_runtime(ml_bfw_runtime)
# CMake supplies the platform "lib" prefix. The leading underscore here makes
# the deployed artifact exactly lib_ml_bfw_runtime.so.
set_target_properties(ml_bfw_runtime PROPERTIES OUTPUT_NAME "_ml_bfw_runtime")
add_library(ml_bfw::runtime ALIAS ml_bfw_runtime)
add_custom_target(ml_bfw_runtimes DEPENDS ml_bfw_runtime)

# dlopen() runs in cuphy. Build the enabled in-tree runtime for targeted cuPHY
# consumers too, without introducing a link dependency on the model.
add_dependencies(cuphy ml_bfw_runtime)
# The caller's search path must name the runtime's actual build directory.
if (BUILD_SHARED_LIBS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_property(TARGET cuphy APPEND PROPERTY BUILD_RPATH
        "$<TARGET_FILE_DIR:ml_bfw_runtime>")
endif()

install(FILES ml_bfw_runtime.h ml_bfw_model.h model/ml_bfw_embedded_weights.h DESTINATION include)
message(STATUS "Using in-tree ML-BFW model source: ${ML_BFW_MODEL_SOURCE} (stream bucket from ml_bfw_model.h)")
