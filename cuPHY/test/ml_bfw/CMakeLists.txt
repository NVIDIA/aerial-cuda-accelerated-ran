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

set(ML_BFW_RUNTIME_SOURCE_DIR "${PROJECT_SOURCE_DIR}/src/cuphy/ml_bfw")

add_test(NAME ml_bfw_mi_comparison_tests
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_compare_ml_bfw_mi.py")
set_tests_properties(ml_bfw_mi_comparison_tests PROPERTIES LABELS "cpu;mlbf;python")

add_executable(ml_bfw_config_tests
    test_ml_bfw_config.cpp)
target_include_directories(ml_bfw_config_tests PRIVATE
    "${PROJECT_SOURCE_DIR}/examples/common")
target_link_libraries(ml_bfw_config_tests PRIVATE
    cuphy
    sdk::options
    sdk::warnings)
target_link_system_libraries(ml_bfw_config_tests PRIVATE yaml-cpp)
add_test(NAME ml_bfw_config_tests COMMAND ml_bfw_config_tests)

if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Startup loader diagnostics need no CUDA context or model assets.
    add_executable(ml_bfw_library_path_tests test_ml_bfw_library_path.cpp)
    target_include_directories(ml_bfw_library_path_tests PRIVATE
        "${PROJECT_SOURCE_DIR}/src/cuphy")
    target_link_libraries(ml_bfw_library_path_tests PRIVATE sdk::options sdk::warnings)
    target_link_system_libraries(ml_bfw_library_path_tests PRIVATE ${CMAKE_DL_LIBS})
    add_test(NAME ml_bfw_library_path_tests COMMAND ml_bfw_library_path_tests)
endif()

# This smoke test launches native ELF fixtures; do not run target binaries
# directly when the SDK is cross-compiled.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME ml_bfw_library_search_tests
        COMMAND "${CMAKE_COMMAND}"
            "-DSDK_SOURCE_DIR=${PROJECT_SOURCE_DIR}/.."
            "-DTEST_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}/library_search"
            "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
            -P "${CMAKE_CURRENT_LIST_DIR}/test_ml_bfw_library_search.cmake")
endif()

# The C ABI contract test supplies a fake model, so it remains available when
# the in-tree model source or weight pack is absent.
if (ACAR_ENABLE_ML_BFW)
    add_executable(ml_bfw_runtime_contract_tests
        "${ML_BFW_RUNTIME_SOURCE_DIR}/ml_bfw_runtime.cpp"
        test_ml_bfw_runtime_contract.cpp)
    target_include_directories(ml_bfw_runtime_contract_tests PRIVATE
        "${ML_BFW_RUNTIME_SOURCE_DIR}")
    target_link_libraries(ml_bfw_runtime_contract_tests PRIVATE
        CUDA::cuda_driver
        gtest
        gtest_main
        sdk::options
        sdk::warnings)
    add_test(NAME ml_bfw_runtime_contract_tests COMMAND ml_bfw_runtime_contract_tests)
endif()

# End-to-end numerical validation through the public Aerial BFW API. The
# runtime is loaded dynamically so the executable can also validate an
# externally supplied runtime library.
add_executable(test_ml_bfw_integration
    test_ml_bfw_integration.cpp)
target_compile_features(test_ml_bfw_integration PRIVATE cxx_std_20)
target_include_directories(test_ml_bfw_integration PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cuphy"
    "${PROJECT_SOURCE_DIR}/examples/common"
    ${HDF5_INCLUDE_DIRS})
target_link_libraries(test_ml_bfw_integration PRIVATE
    cuphy
    cuphy_channels
    cuphy_hdf5
    CUDA::cuda_driver
    CUDA::cudart
    ${HDF5_C_LIBRARIES}
    gtest
    sdk::options
    sdk::warnings)

if (TARGET ml_bfw_runtime)
    add_dependencies(test_ml_bfw_integration ml_bfw_runtime)
    # The integration test dlopens the runtime instead of linking it, so copy
    # the runtime's public capacity definitions explicitly. Otherwise a
    # full-rank runtime is tested against the header's default rank-2 limits.
    target_compile_definitions(test_ml_bfw_integration PRIVATE
        $<TARGET_PROPERTY:ml_bfw_runtime,INTERFACE_COMPILE_DEFINITIONS>)
endif()

set(ACAR_ML_BFW_VALIDATION_TV_DIR "" CACHE PATH
    "Directory containing the ML-based BFW MI validation HDF5 test vectors")
set(ACAR_ML_BFW_VALIDATION_RUNTIME "" CACHE FILEPATH
    "ML-based BFW runtime shared library used by the integration test")
set(ACAR_ML_BFW_VALIDATION_OUTPUT_DIR "" CACHE PATH
    "Required output directory for ML-based BFW MI validation results")

set(_ml_bfw_validation_runtime "")
if (ACAR_ML_BFW_VALIDATION_RUNTIME)
    set(_ml_bfw_validation_runtime "${ACAR_ML_BFW_VALIDATION_RUNTIME}")
elseif (TARGET ml_bfw_runtime)
    set(_ml_bfw_validation_runtime "$<TARGET_FILE:ml_bfw_runtime>")
endif()

add_test(NAME test_ml_bfw_integration
    COMMAND test_ml_bfw_integration
        --ml-bfw-runtime "${_ml_bfw_validation_runtime}"
        --ml-bfw-tv-dir "${ACAR_ML_BFW_VALIDATION_TV_DIR}"
        --ml-bfw-output-dir "${ACAR_ML_BFW_VALIDATION_OUTPUT_DIR}"
        --ml-bfw-skip-missing-assets)
set_tests_properties(test_ml_bfw_integration PROPERTIES
    LABELS "gpu;mlbf;integration"
    SKIP_RETURN_CODE 77)
cuphy_label_gpu_tests(test_ml_bfw_integration)

unset(_ml_bfw_validation_runtime)

# Routing contract tests consume the delivered runtime. Production source
# targets do not depend on this test directory.
# ml_bfw_configure_model_test_target(<target>)
# Configure a test executable built against the delivered runtime: language
# standards, model include paths, and links to ml_bfw_runtime and CUDA.
function(ml_bfw_configure_model_test_target target_name)
    set_target_properties(${target_name} PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION OFF)
    target_include_directories(${target_name} PRIVATE
        "${ML_BFW_RUNTIME_SOURCE_DIR}"
        "${ML_BFW_RUNTIME_SOURCE_DIR}/model"
        "${ML_BFW_RUNTIME_SOURCE_DIR}/../"
        "${ML_BFW_RUNTIME_SOURCE_DIR}/../../")
    target_link_libraries(${target_name} PRIVATE
        ml_bfw_runtime
        CUDA::cuda_driver
        CUDA::cudart
        sdk::options
        sdk::warnings)

    target_link_cuda(${target_name})
endfunction()

if (TARGET ml_bfw_runtime)
    add_executable(ml_bfw_fusion_parity_tests test_ml_bfw_fusion_parity.cpp)
    ml_bfw_configure_model_test_target(ml_bfw_fusion_parity_tests)
    # The input SNR rescale disables input fusion; the test expects that.
    target_compile_definitions(ml_bfw_fusion_parity_tests PRIVATE
        ML_BFW_INPUT_SNR_SCALE=$<BOOL:${ACAR_ML_BFW_INPUT_SNR_SCALE}>)
    target_link_system_libraries(ml_bfw_fusion_parity_tests PRIVATE gtest gtest_main)
    add_test(NAME ml_bfw_fusion_parity_tests COMMAND ml_bfw_fusion_parity_tests)
    set_tests_properties(ml_bfw_fusion_parity_tests PROPERTIES
        LABELS "gpu;mlbf;integration;mlbf-qualification"
        SKIP_REGULAR_EXPRESSION "Fusion qualification requires SM120 / 82 SMs")
    cuphy_label_gpu_tests(ml_bfw_fusion_parity_tests)

    add_executable(ml_bfw_physics_parity_tests
        test_ml_bfw_physics_parity.cpp
        test_ml_bfw_packing.cu)
    ml_bfw_configure_model_test_target(ml_bfw_physics_parity_tests)
    target_link_system_libraries(ml_bfw_physics_parity_tests PRIVATE gtest gtest_main)
    add_test(NAME ml_bfw_physics_parity_tests COMMAND ml_bfw_physics_parity_tests)
    set_tests_properties(ml_bfw_physics_parity_tests PROPERTIES
        LABELS "gpu;mlbf;integration;mlbf-qualification"
        SKIP_REGULAR_EXPRESSION "GPU qualification requires SM120 / 82 SMs"
        ENVIRONMENT "ML_M3_HPRESTAGE=1")
    cuphy_label_gpu_tests(ml_bfw_physics_parity_tests)

    # Input SNR rescale against host FP64 expectations: per-UE target power,
    # saturation of an out-of-range report, dead columns, all-zero UE, inactive
    # entry. Launches the production kernel from its header, so it runs whether
    # or not ACAR_ML_BFW_INPUT_SNR_SCALE enables it in the runtime.
    add_executable(ml_bfw_input_snr_scale_tests test_ml_bfw_input_snr_scale.cu)
    ml_bfw_configure_model_test_target(ml_bfw_input_snr_scale_tests)
    target_link_system_libraries(ml_bfw_input_snr_scale_tests PRIVATE gtest gtest_main)
    # The kernel cases and the host clamp case are separate CTest entries, so a
    # host without a device reports the kernel entry Skipped instead of Passed.
    add_test(NAME ml_bfw_input_snr_scale_tests
             COMMAND ml_bfw_input_snr_scale_tests --gtest_filter=InputSnrScale.*)
    set_tests_properties(ml_bfw_input_snr_scale_tests PROPERTIES
        LABELS "gpu;mlbf"
        SKIP_REGULAR_EXPRESSION "Input SNR rescale requires a CUDA device")
    cuphy_label_gpu_tests(ml_bfw_input_snr_scale_tests)
    add_test(NAME ml_bfw_input_snr_saturation_tests
             COMMAND ml_bfw_input_snr_scale_tests --gtest_filter=InputSnrSaturation.*)
    set_tests_properties(ml_bfw_input_snr_saturation_tests PROPERTIES LABELS "mlbf")

    # The rescale as the runtime launches it: binding, a production window, an
    # eager stream run, a captured graph and a partial replay, each held to a
    # host FP64 expectation. With the rescale off it requires the unscaled channel.
    add_executable(ml_bfw_input_snr_scale_runtime_tests test_ml_bfw_input_snr_scale_runtime.cpp)
    ml_bfw_configure_model_test_target(ml_bfw_input_snr_scale_runtime_tests)
    target_compile_definitions(ml_bfw_input_snr_scale_runtime_tests PRIVATE
        ML_BFW_INPUT_SNR_SCALE=$<BOOL:${ACAR_ML_BFW_INPUT_SNR_SCALE}>)
    target_link_system_libraries(ml_bfw_input_snr_scale_runtime_tests PRIVATE gtest gtest_main)
    add_test(NAME ml_bfw_input_snr_scale_runtime_tests COMMAND ml_bfw_input_snr_scale_runtime_tests)
    set_tests_properties(ml_bfw_input_snr_scale_runtime_tests PROPERTIES
        LABELS "gpu;mlbf;integration"
        SKIP_REGULAR_EXPRESSION "Input SNR rescale (requires a CUDA device|runtime case requires)")
    cuphy_label_gpu_tests(ml_bfw_input_snr_scale_runtime_tests)

    # v3.6.4 parity fixes against independent references: softmax row max, SPD
    # floor, split reconstruction arithmetic, the batch-256 route boundary and
    # rZF scratch precision. The regularizer must match the runtime's weight set.
    add_executable(ml_bfw_numerics_tests test_ml_bfw_numerics.cu)
    ml_bfw_configure_model_test_target(ml_bfw_numerics_tests)
    target_link_system_libraries(ml_bfw_numerics_tests PRIVATE gtest gtest_main)
    target_compile_definitions(ml_bfw_numerics_tests PRIVATE ${ML_BFW_RZF_DEFINITIONS})
    add_test(NAME ml_bfw_numerics_tests COMMAND ml_bfw_numerics_tests)

    # Non-default ML_BFW_RZF_ZS_FP16=0: the executable carries its own rZF unit,
    # which takes precedence over the runtime's for the test's direct calls.
    add_executable(ml_bfw_numerics_rzf_fp32_scratch_tests
        test_ml_bfw_numerics.cu
        "${ML_BFW_RUNTIME_SOURCE_DIR}/model/pg_rzf.cu")
    ml_bfw_configure_model_test_target(ml_bfw_numerics_rzf_fp32_scratch_tests)
    target_link_system_libraries(ml_bfw_numerics_rzf_fp32_scratch_tests PRIVATE gtest gtest_main)
    target_compile_definitions(ml_bfw_numerics_rzf_fp32_scratch_tests PRIVATE
        ML_BFW_RZF_ZS_FP16=0 ${ML_BFW_RZF_DEFINITIONS})
    # Whole-program CUDA, not separable: target_link_cuda turns separable
    # compilation on, and with it this pg_rzf.cu defines the same exported
    # __cudaRegisterLinkedBinary_*_pg_rzf_cu symbol as the runtime's copy. The
    # runtime library then binds its registration to the executable's, and every
    # rZF kernel lookup fails with CUDA_ERROR_NOT_FOUND.
    set_target_properties(ml_bfw_numerics_rzf_fp32_scratch_tests PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF)
    add_test(NAME ml_bfw_numerics_rzf_fp32_scratch_tests
        COMMAND ml_bfw_numerics_rzf_fp32_scratch_tests --gtest_filter=*MlBfwRzfScratch*)

    set_tests_properties(ml_bfw_numerics_tests ml_bfw_numerics_rzf_fp32_scratch_tests PROPERTIES
        LABELS "gpu;mlbf;mlbf-qualification"
        SKIP_REGULAR_EXPRESSION "GPU qualification requires SM120 / 82 SMs")

    # The cross-talk gate is built by default because routing regressions yield
    # plausible weights for the wrong samples.
    add_executable(ml_bfw_mixed_routing
        test_ml_bfw_mixed_routing.cu)
    ml_bfw_configure_model_test_target(ml_bfw_mixed_routing)

    add_test(NAME ml_bfw_mixed_routing_same_bucket
             COMMAND ml_bfw_mixed_routing --mix 8x1,4x2,16x1 --prgs 34)
    cuphy_label_gpu_tests(ml_bfw_mixed_routing_same_bucket)
    add_test(NAME ml_bfw_mixed_routing_cross_bucket
             COMMAND ml_bfw_mixed_routing --mix 8x1,12x2,16x2 --prgs 34)
    cuphy_label_gpu_tests(ml_bfw_mixed_routing_cross_bucket)
    add_test(NAME ml_bfw_mixed_routing_all_points
             COMMAND ml_bfw_mixed_routing --prgs 7 --mix
                     1x1,2x1,3x1,4x1,5x1,6x1,7x1,8x1,9x1,10x1,11x1,12x1,13x1,14x1,15x1,16x1,1x2,2x2,3x2,4x2,5x2,6x2,7x2,8x2,9x2,10x2,11x2,12x2,13x2,14x2,15x2,16x2)
    add_test(NAME ml_bfw_mixed_routing_rank3
             COMMAND ml_bfw_mixed_routing --prgs 20 --mix 4x3,5x3,8x3,8x2,4x4)
    add_test(NAME ml_bfw_mixed_routing_nonuniform
             COMMAND ml_bfw_mixed_routing --prgs 14 --mix 2+2+1+1,1+2+1+2,2+1+1+1,4x2)
    add_test(NAME ml_bfw_mixed_routing_nonuniform_wide
             COMMAND ml_bfw_mixed_routing --prgs 12 --mix
                     2+2+2+2+2+1+1+1+1+1,1+1+1+1+1+1+1+1+1+2,16x2,12x1)
    add_test(NAME ml_bfw_mixed_routing_nonuniform_rank4
             COMMAND ml_bfw_mixed_routing --prgs 12 --mix 3+3+2+1,4+3+2+1+1,8x2,5x3)
    set_tests_properties(
        ml_bfw_mixed_routing_all_points
        ml_bfw_mixed_routing_rank3
        ml_bfw_mixed_routing_nonuniform
        ml_bfw_mixed_routing_nonuniform_wide
        ml_bfw_mixed_routing_nonuniform_rank4
        PROPERTIES SKIP_RETURN_CODE 77)
    cuphy_label_gpu_tests(
        ml_bfw_mixed_routing_all_points
        ml_bfw_mixed_routing_rank3
        ml_bfw_mixed_routing_nonuniform
        ml_bfw_mixed_routing_nonuniform_wide
        ml_bfw_mixed_routing_nonuniform_rank4)

endif()

# Host-side recovery of per-UE ranks and fallback policy has no runtime or GPU
# dependency, so keep it available when the in-tree model is disabled.
add_executable(ml_bfw_group_rank
    test_ml_bfw_group_rank.cpp)
target_include_directories(ml_bfw_group_rank PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cuphy"
    "${PROJECT_SOURCE_DIR}/src/cuphy/bfc")
target_include_directories(ml_bfw_group_rank SYSTEM PRIVATE
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_features(ml_bfw_group_rank PRIVATE cxx_std_20)
target_link_libraries(ml_bfw_group_rank PRIVATE sdk::options sdk::warnings)
target_link_system_library(ml_bfw_group_rank PRIVATE fmt::fmt)
add_test(NAME ml_bfw_group_rank COMMAND ml_bfw_group_rank)

add_executable(ml_bfw_module_tests
    test_ml_bfw_module.cpp
    "${PROJECT_SOURCE_DIR}/src/cuphy/bfc/bfw_fallback_module.cpp")
target_include_directories(ml_bfw_module_tests PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cuphy"
    "${PROJECT_SOURCE_DIR}/src/cuphy/bfc"
    "${PROJECT_SOURCE_DIR}/examples/common")
target_compile_features(ml_bfw_module_tests PRIVATE cxx_std_20)
target_link_libraries(ml_bfw_module_tests PRIVATE
    cuphy
    sdk::options
    sdk::warnings)
add_test(NAME ml_bfw_module_tests COMMAND ml_bfw_module_tests)

add_executable(ml_bfw_transformer_compile_tests
    test_ml_bfw_transformer_compile.cu)
target_include_directories(ml_bfw_transformer_compile_tests PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cuphy/ml_bfw/model")
target_compile_features(ml_bfw_transformer_compile_tests PRIVATE cxx_std_20)
set_target_properties(ml_bfw_transformer_compile_tests PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON)
target_link_libraries(ml_bfw_transformer_compile_tests PRIVATE
    CUDA::cuda_driver
    CUDA::cudart
    sdk::options
    sdk::warnings)
target_link_cuda(ml_bfw_transformer_compile_tests)
add_test(NAME ml_bfw_transformer_compile_tests COMMAND ml_bfw_transformer_compile_tests)
add_test(NAME ml_bfw_body_sample_boundaries
    COMMAND ml_bfw_transformer_compile_tests --sample-boundaries)
set_tests_properties(ml_bfw_transformer_compile_tests PROPERTIES ENVIRONMENT "ML_TX_TCCAP=1")

# Compile actual full-body dispatch for each documented FP32 override. These
# tests run without a GPU and reject fusion before touching the launch API.
foreach(_ml_bfw_precision IN ITEMS 10 01 11)
    string(SUBSTRING "${_ml_bfw_precision}" 0 1 _ml_bfw_acc_fp32)
    string(SUBSTRING "${_ml_bfw_precision}" 1 1 _ml_bfw_reduce_fp32)
    set(_ml_bfw_precision_target "ml_bfw_transformer_precision_${_ml_bfw_precision}_tests")
    add_executable(${_ml_bfw_precision_target} test_ml_bfw_transformer_compile.cu)
    target_include_directories(${_ml_bfw_precision_target} PRIVATE
        "${PROJECT_SOURCE_DIR}/src/cuphy/ml_bfw/model")
    target_compile_definitions(${_ml_bfw_precision_target} PRIVATE
        ML_BFW_TEST_ACC_FP32=${_ml_bfw_acc_fp32}
        ML_BFW_TEST_REDUCE_FP32=${_ml_bfw_reduce_fp32})
    set_target_properties(${_ml_bfw_precision_target} PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(${_ml_bfw_precision_target} PRIVATE
        CUDA::cuda_driver CUDA::cudart sdk::options sdk::warnings)
    target_link_cuda(${_ml_bfw_precision_target})
    add_test(NAME ${_ml_bfw_precision_target} COMMAND ${_ml_bfw_precision_target})
    add_test(NAME ml_bfw_body_sample_boundaries_${_ml_bfw_precision}
        COMMAND ${_ml_bfw_precision_target} --sample-boundaries)
    set_tests_properties(${_ml_bfw_precision_target} PROPERTIES ENVIRONMENT "ML_TX_TCCAP=1")
endforeach()
unset(_ml_bfw_precision)
unset(_ml_bfw_acc_fp32)
unset(_ml_bfw_reduce_fp32)
unset(_ml_bfw_precision_target)

set(ML_BFW_MODEL_SOURCE_DIR "${PROJECT_SOURCE_DIR}/src/cuphy/ml_bfw/model")
add_executable(ml_bfw_physics_compile_tests
    test_ml_bfw_physics_compile.cu
    "${ML_BFW_MODEL_SOURCE_DIR}/pg_aux.cu"
    "${ML_BFW_MODEL_SOURCE_DIR}/pg_glue.cu"
    "${ML_BFW_MODEL_SOURCE_DIR}/pg_gram.cu"
    "${ML_BFW_MODEL_SOURCE_DIR}/pg_phys.cu"
    "${ML_BFW_MODEL_SOURCE_DIR}/pg_rzf.cu")
# Physics now also instantiates the shared BFP9 compressor and its model types.
target_include_directories(ml_bfw_physics_compile_tests PRIVATE
    "${ML_BFW_RUNTIME_SOURCE_DIR}"
    "${ML_BFW_MODEL_SOURCE_DIR}"
    "${PROJECT_SOURCE_DIR}/src/cuphy"
    "${PROJECT_SOURCE_DIR}/src")
if (TARGET ml_bfw_runtime)
    target_compile_definitions(ml_bfw_physics_compile_tests PRIVATE
        $<TARGET_PROPERTY:ml_bfw_runtime,INTERFACE_COMPILE_DEFINITIONS>)
endif()
target_compile_features(ml_bfw_physics_compile_tests PRIVATE cxx_std_20)
set_target_properties(ml_bfw_physics_compile_tests PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON)
target_link_libraries(ml_bfw_physics_compile_tests PRIVATE
    CUDA::cuda_driver
    CUDA::cudart
    aerial_utils
    nvlog
    sdk::options
    sdk::warnings)
# Imported solver units use the production source-level compile policy. Source
# properties are directory-scoped, so the compile test must inherit them here;
# its own test driver and the fusion policy tests remain under sdk::warnings.
foreach(_ml_bfw_unit pg_aux.cu pg_glue.cu pg_gram.cu pg_phys.cu pg_rzf.cu)
    set(_ml_bfw_source "${ML_BFW_MODEL_SOURCE_DIR}/${_ml_bfw_unit}")
    if (TARGET ml_bfw_runtime)
        get_source_file_property(_ml_bfw_options "${_ml_bfw_source}"
            DIRECTORY "${ML_BFW_RUNTIME_SOURCE_DIR}" COMPILE_OPTIONS)
    else()
        # Keep the standalone compile lane available without a runtime/weights.
        set(_ml_bfw_options
            "$<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=128,177,550>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-w>")
    endif()
    if (_ml_bfw_options)
        set_property(SOURCE "${_ml_bfw_source}" APPEND PROPERTY
            COMPILE_OPTIONS ${_ml_bfw_options})
    endif()
endforeach()
unset(_ml_bfw_unit)
unset(_ml_bfw_source)
unset(_ml_bfw_options)
target_link_cuda(ml_bfw_physics_compile_tests)
target_link_system_libraries(ml_bfw_physics_compile_tests PRIVATE gtest gtest_main)
# Wrap only this host-only executable; production CUDA calls remain unchanged.
target_link_options(ml_bfw_physics_compile_tests PRIVATE
    "LINKER:--wrap=cuCtxGetCurrent,--wrap=cudaGetFuncBySymbol,--wrap=cuFuncLoad")
add_test(NAME ml_bfw_physics_compile_tests COMMAND ml_bfw_physics_compile_tests)

# Capture-time fusion defaults are pure host policy and need no CUDA context.
add_executable(ml_bfw_fusion_policy_tests
    test_ml_bfw_fusion_policy.cpp
    test_ml_bfw_body_arithmetic_policy.cpp
    test_ml_bfw_projection_policy.cpp)
target_include_directories(ml_bfw_fusion_policy_tests PRIVATE
    "${ML_BFW_RUNTIME_SOURCE_DIR}/model"
    "${PROJECT_SOURCE_DIR}/src/cuphy/bfc")
target_link_libraries(ml_bfw_fusion_policy_tests PRIVATE
    sdk::options sdk::warnings)
target_link_system_libraries(ml_bfw_fusion_policy_tests PRIVATE gtest gtest_main)
add_test(NAME ml_bfw_fusion_policy_tests COMMAND ml_bfw_fusion_policy_tests)

# Weight blob and rZF regularizer must switch together across option toggles.
add_test(NAME ml_bfw_weight_set_tests
    COMMAND "${CMAKE_COMMAND}"
        "-DSDK_SOURCE_DIR=${PROJECT_SOURCE_DIR}/.."
        "-DTEST_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}/weight_set"
        -P "${CMAKE_CURRENT_LIST_DIR}/test_ml_bfw_weight_set.cmake")

set_tests_properties(
    ml_bfw_weight_set_tests
    ml_bfw_group_rank
    ml_bfw_fusion_policy_tests
    ml_bfw_physics_compile_tests
    ml_bfw_transformer_compile_tests
    ml_bfw_body_sample_boundaries
    ml_bfw_transformer_precision_10_tests
    ml_bfw_transformer_precision_01_tests
    ml_bfw_transformer_precision_11_tests
    ml_bfw_body_sample_boundaries_10
    ml_bfw_body_sample_boundaries_01
    ml_bfw_body_sample_boundaries_11
    PROPERTIES LABELS "mlbf-host")
