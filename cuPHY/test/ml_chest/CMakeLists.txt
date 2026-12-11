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

set(ML_CHEST_RUNTIME_SOURCE_DIR "${PROJECT_SOURCE_DIR}/src/cuphy/ml_chest")

add_test(NAME ml_chest_ci_runner_tests
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/test_ml_chest_ci.py")
set_tests_properties(ml_chest_ci_runner_tests PROPERTIES LABELS "cpu;mlbased")

# Packed-entry activity is pure host policy, independent of model availability.
add_executable(ml_chest_entry_activity_tests ml_chest_entry_activity_tests.cpp)
target_include_directories(ml_chest_entry_activity_tests PRIVATE "${ML_CHEST_RUNTIME_SOURCE_DIR}")
target_link_libraries(ml_chest_entry_activity_tests PRIVATE sdk::options sdk::warnings)
target_link_system_library(ml_chest_entry_activity_tests PRIVATE gtest)
target_link_system_library(ml_chest_entry_activity_tests PRIVATE gtest_main)
add_test(NAME ml_chest_entry_activity_tests COMMAND ml_chest_entry_activity_tests)
set_tests_properties(ml_chest_entry_activity_tests PROPERTIES LABELS "cpu;mlbased")

# G4 segment geometry is host policy; do not instantiate the CUDA kernel catalog.
add_executable(ml_chest_g4_geometry_tests ml_chest_g4_geometry_tests.cpp)
target_include_directories(ml_chest_g4_geometry_tests SYSTEM PRIVATE
    "${ML_CHEST_RUNTIME_SOURCE_DIR}/model/third_party/core"
    "${ML_CHEST_RUNTIME_SOURCE_DIR}/model/third_party/chain")
target_link_libraries(ml_chest_g4_geometry_tests PRIVATE CUDA::toolkit sdk::options sdk::warnings)
target_link_system_library(ml_chest_g4_geometry_tests PRIVATE gtest)
target_link_system_library(ml_chest_g4_geometry_tests PRIVATE gtest_main)
add_test(NAME ml_chest_g4_geometry_tests COMMAND ml_chest_g4_geometry_tests)
set_tests_properties(ml_chest_g4_geometry_tests PROPERTIES LABELS "cpu;mlbased")

# Descriptor expansion and interpolation exercise the shared pure host helpers.
foreach(_ml_chest_host_test IN ITEMS
        ml_chest_descriptor_expansion_host_tests ml_chest_interpolation_host_tests)
    add_executable(${_ml_chest_host_test} ${_ml_chest_host_test}.cpp)
    target_include_directories(${_ml_chest_host_test} PRIVATE "${PROJECT_SOURCE_DIR}/src/cuphy")
    target_link_libraries(${_ml_chest_host_test} PRIVATE sdk::options sdk::warnings)
    target_link_system_library(${_ml_chest_host_test} PRIVATE gtest)
    target_link_system_library(${_ml_chest_host_test} PRIVATE gtest_main)
    add_test(NAME ${_ml_chest_host_test} COMMAND ${_ml_chest_host_test})
    set_tests_properties(${_ml_chest_host_test} PROPERTIES LABELS "cpu;mlbased")
endforeach()
unset(_ml_chest_host_test)
target_link_libraries(ml_chest_descriptor_expansion_host_tests PRIVATE
    cuphy_ml_chest_plan_config CUDA::toolkit NamedType::NamedType)

# Resource-owner tests exercise host storage and never initialize CUDA.
add_executable(ml_chest_staging_buffer_host_tests
    ml_chest_staging_buffer_host_tests.cpp ml_chest_test_allocation.cpp)
target_include_directories(ml_chest_staging_buffer_host_tests SYSTEM PRIVATE
    "${ML_CHEST_RUNTIME_SOURCE_DIR}/model/third_party/core")
target_link_libraries(ml_chest_staging_buffer_host_tests PRIVATE
    CUDA::cuda_driver CUDA::cudart sdk::options sdk::warnings)
target_link_system_library(ml_chest_staging_buffer_host_tests PRIVATE gtest)
target_link_system_library(ml_chest_staging_buffer_host_tests PRIVATE gtest_main)
add_test(NAME ml_chest_staging_buffer_host_tests COMMAND ml_chest_staging_buffer_host_tests)
set_tests_properties(ml_chest_staging_buffer_host_tests PROPERTIES LABELS "cpu;mlbased")

# Compile pure tensor regressions as C++, without opting into model/GPU builds.
add_executable(ml_chest_tensor_host_tests ../ml_chest_tensor/ml_chest_tensor_host_tests.cpp)
target_include_directories(ml_chest_tensor_host_tests SYSTEM PRIVATE
    "${ML_CHEST_RUNTIME_SOURCE_DIR}/model/third_party/core")
target_link_libraries(ml_chest_tensor_host_tests PRIVATE
    CUDA::cuda_driver CUDA::cudart sdk::options sdk::warnings)
target_link_system_library(ml_chest_tensor_host_tests PRIVATE gtest)
target_link_system_library(ml_chest_tensor_host_tests PRIVATE gtest_main)
add_test(NAME ml_chest_tensor_host_tests COMMAND ml_chest_tensor_host_tests)
set_tests_properties(ml_chest_tensor_host_tests PROPERTIES LABELS "cpu;mlbased")

add_executable(ml_chest_staged_params_tests ml_chest_staged_params_tests.cpp ml_chest_test_allocation.cpp)
target_include_directories(ml_chest_staged_params_tests PRIVATE
    "${ML_CHEST_RUNTIME_SOURCE_DIR}"
    "${ML_CHEST_RUNTIME_SOURCE_DIR}/model")
target_link_libraries(ml_chest_staged_params_tests PRIVATE CUDA::toolkit sdk::options sdk::warnings)
add_test(NAME ml_chest_staged_params_tests COMMAND ml_chest_staged_params_tests)
set_tests_properties(ml_chest_staged_params_tests PROPERTIES LABELS "cpu;mlbased")

# Parameter-loader tests use CUDA headers only, without linking a GPU runtime.
add_executable(ml_chest_parameter_loader_tests ml_chest_parameter_loader_tests.cpp)
# Match the model target's system-header treatment of the vendored loader.
target_include_directories(ml_chest_parameter_loader_tests SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/src/cuphy")
target_link_libraries(ml_chest_parameter_loader_tests PRIVATE CUDA::toolkit sdk::options sdk::warnings)
target_link_system_library(ml_chest_parameter_loader_tests PRIVATE gtest)
target_link_system_library(ml_chest_parameter_loader_tests PRIVATE gtest_main)
set(_ml_chest_test_weights_dir "${ML_CHEST_RUNTIME_SOURCE_DIR}/model/weights/qat_bucket")
if (DEFINED ML_CHEST_WEIGHTS_DIR_RESOLVED)
    set(_ml_chest_test_weights_dir "${ML_CHEST_WEIGHTS_DIR_RESOLVED}")
endif()
if (EXISTS "${_ml_chest_test_weights_dir}/params.bin" AND
        NOT IS_DIRECTORY "${_ml_chest_test_weights_dir}/params.bin")
    file(READ "${_ml_chest_test_weights_dir}/params.bin" _ml_chest_test_weight_head LIMIT 40 HEX)
    if (NOT _ml_chest_test_weight_head MATCHES "^76657273696f6e2068747470733a2f2f6769742d6c6673")
        target_compile_definitions(ml_chest_parameter_loader_tests PRIVATE
            ML_CHEST_TEST_WEIGHTS_DIR="${_ml_chest_test_weights_dir}")
    endif()
endif()
unset(_ml_chest_test_weight_head)
unset(_ml_chest_test_weights_dir)
add_test(NAME ml_chest_parameter_loader_tests COMMAND ml_chest_parameter_loader_tests)
set_tests_properties(ml_chest_parameter_loader_tests PROPERTIES LABELS "cpu;mlbased")

# Routing decisions have no CUDA or runtime-library dependency.
add_executable(ml_chest_routing_tests ml_chest_routing_tests.cpp)
target_include_directories(ml_chest_routing_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/cuphy")
target_link_libraries(ml_chest_routing_tests PRIVATE sdk::options sdk::warnings NamedType::NamedType)
target_link_system_library(ml_chest_routing_tests PRIVATE gtest)
target_link_system_library(ml_chest_routing_tests PRIVATE gtest_main)
add_test(NAME ml_chest_routing_tests COMMAND ml_chest_routing_tests)
set_tests_properties(ml_chest_routing_tests PROPERTIES LABELS "cpu;mlbased")
add_test(NAME ml_chest_routing_config
    COMMAND ${CMAKE_COMMAND}
        "-DCUPHY_CMAKE_FILE=${PROJECT_SOURCE_DIR}/src/cuphy/CMakeLists.txt"
        "-DTEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/ml_chest_routing_config_test"
        -P "${CMAKE_CURRENT_LIST_DIR}/test_ml_chest_routing_config.cmake")
set_tests_properties(ml_chest_routing_config PROPERTIES LABELS "cpu;mlbased;cmake")

# These existing private implementations are hidden in shared cuphy builds.
# Match cuPHY's implementation settings and apply the SDK policy to the new target.
add_library(ml_chest_test_impl OBJECT
    ${PROJECT_SOURCE_DIR}/src/cuphy/ch_est/ml_chest/ml_chest_batch_assembler.cpp
    ${PROJECT_SOURCE_DIR}/src/cuphy/ch_est/ml_chest/ml_chest_graph_mgr.cpp
    ${PROJECT_SOURCE_DIR}/src/cuphy/ch_est/ch_est_graph_mgr.cpp)
target_link_libraries(ml_chest_test_impl PRIVATE cuphy NamedType::NamedType sdk::options sdk::warnings)
# Keep implementation sources under sdk::warnings without applying consumer
# warnings retroactively to the dependency's legacy SDK headers.
target_include_directories(ml_chest_test_impl SYSTEM PRIVATE $<TARGET_PROPERTY:cuphy,INCLUDE_DIRECTORIES>)
target_include_directories(ml_chest_test_impl SYSTEM PRIVATE $<TARGET_PROPERTY:cuphy,SYSTEM_INCLUDE_DIRECTORIES>)
target_compile_definitions(ml_chest_test_impl PRIVATE $<TARGET_PROPERTY:cuphy,COMPILE_DEFINITIONS>)
target_compile_options(ml_chest_test_impl PRIVATE $<TARGET_PROPERTY:cuphy,COMPILE_OPTIONS>)
# Legacy CUDA-check/NVLOG macros expand VectorCAST pragmas at the call site,
# outside SYSTEM-header protection. Ignore those unsupported instrumentation
# markers only for this private implementation target; retain sdk::warnings.
target_compile_options(ml_chest_test_impl PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wno-unknown-pragmas>)
set_property(TARGET ml_chest_test_impl PROPERTY POSITION_INDEPENDENT_CODE ON)
get_property(_ml_chest_test_cuphy_type TARGET cuphy PROPERTY TYPE)
get_property(_ml_chest_test_cuphy_symbol TARGET cuphy PROPERTY DEFINE_SYMBOL)
if (_ml_chest_test_cuphy_type STREQUAL SHARED_LIBRARY OR _ml_chest_test_cuphy_type STREQUAL MODULE_LIBRARY)
    if (NOT _ml_chest_test_cuphy_symbol)
        set(_ml_chest_test_cuphy_symbol cuphy_EXPORTS)
    endif()
    target_compile_definitions(ml_chest_test_impl PRIVATE ${_ml_chest_test_cuphy_symbol})
endif()

# Metadata validation inspects descriptors only; no CUDA context is required.
# Compile the private implementation into this test instead of exporting it from cuphy.
add_executable(ml_chest_validation_tests
    ml_chest_validation_tests.cpp
    $<TARGET_OBJECTS:ml_chest_test_impl>)
target_include_directories(ml_chest_validation_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/cuphy")
target_link_libraries(ml_chest_validation_tests PRIVATE
    cuphy NamedType::NamedType CUDA::cuda_driver CUDA::cudart sdk::options sdk::warnings)
target_link_system_library(ml_chest_validation_tests PRIVATE gtest)
target_link_system_library(ml_chest_validation_tests PRIVATE gtest_main)
add_test(NAME ml_chest_validation_tests COMMAND ml_chest_validation_tests)
# A separate process ensures no earlier metadata case has registered these sites.
add_test(NAME ml_chest_validation_concurrent_first_use
    COMMAND ml_chest_validation_tests
        --gtest_filter=MlBasedGroupValidation.ConcurrentFirstUseRejectionWithoutAssembler)
set_tests_properties(ml_chest_validation_tests ml_chest_validation_concurrent_first_use
    PROPERTIES LABELS "mlbased;metadata")

# Graph topology tests use synthetic kernels, not model weights or TVs.
add_executable(ml_chest_nested_graph_tests
    ml_chest_nested_graph_tests.cpp
    ml_chest_dgl_test_kernel.cu
    $<TARGET_OBJECTS:ml_chest_test_impl>)
target_include_directories(ml_chest_nested_graph_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/cuphy")
target_link_libraries(ml_chest_nested_graph_tests PRIVATE
    cuphy CUDA::cuda_driver CUDA::cudart sdk::options sdk::warnings)
target_link_system_library(ml_chest_nested_graph_tests PRIVATE gtest)
target_link_system_library(ml_chest_nested_graph_tests PRIVATE gtest_main)
target_link_cuda(ml_chest_nested_graph_tests)
add_test(NAME ml_chest_nested_graph_tests COMMAND ml_chest_nested_graph_tests)
set_tests_properties(ml_chest_nested_graph_tests PROPERTIES LABELS "gpu;mlbased")
cuphy_label_gpu_tests(ml_chest_nested_graph_tests)

# Loader diagnostic policy uses injected queries and needs no CUDA or model assets.
add_executable(ml_chest_library_path_tests test_ml_chest_library_path.cpp)
target_include_directories(ml_chest_library_path_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/cuphy")
target_link_libraries(ml_chest_library_path_tests PRIVATE sdk::options sdk::warnings)
target_link_system_library(ml_chest_library_path_tests PRIVATE gtest)
target_link_system_library(ml_chest_library_path_tests PRIVATE gtest_main)
add_test(NAME ml_chest_library_path_tests COMMAND ml_chest_library_path_tests)
set_tests_properties(ml_chest_library_path_tests PROPERTIES LABELS "cpu;mlbased")

# The loader fixture launches native ELF binaries, not cross-compiled targets.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME ml_chest_loader_rpath
        COMMAND ${CMAKE_COMMAND}
            "-DCUPHY_CMAKE_FILE=${PROJECT_SOURCE_DIR}/src/cuphy/CMakeLists.txt"
            "-DRUNTIME_CMAKE_FILE=${ML_CHEST_RUNTIME_SOURCE_DIR}/CMakeLists.txt"
            "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}"
            "-DTEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/ml_chest_loader_rpath_test"
            -P "${CMAKE_CURRENT_LIST_DIR}/test_ml_chest_loader_rpath.cmake")
    set_tests_properties(ml_chest_loader_rpath PROPERTIES LABELS "cuphy;cmake" TIMEOUT 180)
endif()

# Padding and fake-model C ABI tests need neither a GPU nor the in-tree model.
add_executable(ml_chest_padding_tests ml_chest_padding_tests.cpp)
target_include_directories(ml_chest_padding_tests PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cuphy")
target_link_libraries(ml_chest_padding_tests PRIVATE
    cuphy_ml_chest_plan_config CUDA::cudart sdk::options sdk::warnings)
target_link_system_library(ml_chest_padding_tests PRIVATE gtest)
target_link_system_library(ml_chest_padding_tests PRIVATE gtest_main)
add_test(NAME ml_chest_padding_tests COMMAND ml_chest_padding_tests)

add_executable(ml_chest_runtime_contract_tests
    "${ML_CHEST_RUNTIME_SOURCE_DIR}/ml_chest_runtime.cpp"
    ml_chest_runtime_contract_tests.cpp)
target_include_directories(ml_chest_runtime_contract_tests PRIVATE
    "${ML_CHEST_RUNTIME_SOURCE_DIR}")
target_link_libraries(ml_chest_runtime_contract_tests PRIVATE
    CUDA::cuda_driver CUDA::cudart sdk::options sdk::warnings)
target_link_system_library(ml_chest_runtime_contract_tests PRIVATE gtest)
target_link_system_library(ml_chest_runtime_contract_tests PRIVATE gtest_main)
add_test(NAME ml_chest_runtime_contract_tests COMMAND ml_chest_runtime_contract_tests)
set_tests_properties(ml_chest_padding_tests ml_chest_runtime_contract_tests
    PROPERTIES LABELS "cpu;mlbased")

# These fixtures compile production selectors or model initialization, but
# intercept Driver operations. Compilation requires opting into model builds.
if (ACAR_ENABLE_ML_CHEST AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
    set(_ml_chest_driver_fixture_targets ml_chest_prepared_launch_tests)
    if (TARGET ml_chest_runtime)
        list(APPEND _ml_chest_driver_fixture_targets ml_chest_model_init_tests)
    endif()
    foreach(_ml_chest_driver_fixture IN LISTS _ml_chest_driver_fixture_targets)
        add_executable(${_ml_chest_driver_fixture} ${_ml_chest_driver_fixture}.cu)
        set_target_properties(${_ml_chest_driver_fixture} PROPERTIES
            CUDA_ARCHITECTURES "120f-real"
            CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED ON
            CUDA_SEPARABLE_COMPILATION OFF)
        target_include_directories(${_ml_chest_driver_fixture} SYSTEM PRIVATE
            "${ML_CHEST_RUNTIME_SOURCE_DIR}"
            "${ML_CHEST_RUNTIME_SOURCE_DIR}/model"
            "${ML_CHEST_RUNTIME_SOURCE_DIR}/model/third_party/core"
            "${ML_CHEST_RUNTIME_SOURCE_DIR}/model/third_party/chain"
            "${ML_CHEST_RUNTIME_SOURCE_DIR}/model/third_party/chain/common")
        target_link_libraries(${_ml_chest_driver_fixture} PRIVATE
            CUDA::cuda_driver CUDA::cudart sdk::options sdk::warnings)
        target_compile_options(${_ml_chest_driver_fixture} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr --extended-lambda
            -Xptxas=--uumn -Xfatbin=-compress-all --diag-suppress=63,128,177,550>
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<OR:$<CONFIG:Debug,RelWithDebInfo>,$<BOOL:${ENABLE_LINE_INFO}>>>:--generate-line-info>)
        if (_ml_chest_driver_fixture STREQUAL "ml_chest_model_init_tests")
            target_sources(${_ml_chest_driver_fixture} PRIVATE ml_chest_test_allocation.cpp)
            target_link_libraries(${_ml_chest_driver_fixture} PRIVATE cuphy_ml_chest_plan_config)
            add_test(NAME ${_ml_chest_driver_fixture}
                COMMAND ${_ml_chest_driver_fixture} "${ML_CHEST_WEIGHTS_DIR_RESOLVED}")
        else()
            add_test(NAME ${_ml_chest_driver_fixture} COMMAND ${_ml_chest_driver_fixture})
        endif()
        set_tests_properties(${_ml_chest_driver_fixture} PROPERTIES LABELS "cpu;mlbased")
    endforeach()
    unset(_ml_chest_driver_fixture)
    unset(_ml_chest_driver_fixture_targets)
elseif (ACAR_ENABLE_ML_CHEST)
    message(STATUS "ML ChEst prepared-launch fixture requires NVIDIA CUDA 12.9 or newer")
endif()

# These tests execute the delivered model and are available only when the
# in-tree runtime target was created successfully.
if (TARGET ml_chest_runtime)
    add_executable(ml_chest_model_inactive_tests
        ml_chest_model_inactive_tests.cpp
        ml_chest_dgl_test_kernel.cu)
    # (the shipped weights, the base of the params-mode rejection test)
    target_compile_definitions(ml_chest_model_inactive_tests PRIVATE
        ML_CHEST_TEST_WEIGHTS_DIR="${ML_CHEST_WEIGHTS_DIR_RESOLVED}")
    target_link_libraries(ml_chest_model_inactive_tests PRIVATE
        ml_chest_runtime
        CUDA::cuda_driver
        CUDA::cudart
        gtest
        gtest_main
        sdk::options
        sdk::warnings)
    target_link_cuda(ml_chest_model_inactive_tests)
    add_test(NAME ml_chest_model_inactive_tests COMMAND ml_chest_model_inactive_tests)
    set_tests_properties(ml_chest_model_inactive_tests PROPERTIES LABELS "gpu;mlbased")
    cuphy_label_gpu_tests(ml_chest_model_inactive_tests)

    find_program(ML_CHEST_COMPUTE_SANITIZER NAMES compute-sanitizer
        HINTS "${CUDAToolkit_BIN_DIR}")
    if (ML_CHEST_COMPUTE_SANITIZER)
        add_test(NAME ml_chest_model_lifecycle_memcheck
            COMMAND "${ML_CHEST_COMPUTE_SANITIZER}" --tool memcheck --leak-check full --error-exitcode 1
                $<TARGET_FILE:ml_chest_model_inactive_tests>
                --gtest_filter=MlBasedModelInactiveTest.RepeatedPeerDestructionPreservesEveryPlan)
        set_tests_properties(ml_chest_model_lifecycle_memcheck PROPERTIES
            LABELS "gpu;mlbased;sanitizer" TIMEOUT 180)
        cuphy_label_gpu_tests(ml_chest_model_lifecycle_memcheck)

        # Keep the 12-replay stress test in the regular suite. Instrument the
        # bounded two-input regressions for paired, unpaired, and split rings.
        foreach(_ml_chest_ring_sanitizer IN ITEMS racecheck synccheck)
            add_test(NAME ml_chest_model_ring_${_ml_chest_ring_sanitizer}
                COMMAND "${ML_CHEST_COMPUTE_SANITIZER}" --tool ${_ml_chest_ring_sanitizer} --error-exitcode 1
                    $<TARGET_FILE:ml_chest_model_inactive_tests>
                    --gtest_filter=MlBasedModelInactiveTest.CompactRingSanitizerMatchesStreamDuringGraphReplay:MlBasedModelInactiveTest.SplitRingReuseMatchesStreamDuringGraphReplay)
            set_tests_properties(ml_chest_model_ring_${_ml_chest_ring_sanitizer} PROPERTIES
                LABELS "gpu;mlbased;sanitizer" TIMEOUT 600)
            cuphy_label_gpu_tests(ml_chest_model_ring_${_ml_chest_ring_sanitizer})
        endforeach()
    endif()
endif()

# Reuse the SDK's standard PUSCH-TV loaders so the diagnostic MMSE run
# receives the same DataRx and configuration as cuphy_ex_ch_est.
add_executable(test_ml_chest_integration
    test_ml_chest_integration.cpp
    ml_chest_dgl_test_kernel.cu
    $<TARGET_OBJECTS:ml_chest_test_impl>
    ${PROJECT_SOURCE_DIR}/examples/common/datasets.cpp)
target_compile_features(test_ml_chest_integration PRIVATE cxx_std_20)
target_include_directories(test_ml_chest_integration PRIVATE
    ${PROJECT_SOURCE_DIR}/src/cuphy
    ${HDF5_INCLUDE_DIRS})
target_link_libraries(test_ml_chest_integration PRIVATE
    sdk::options
    aerial::common
    NamedType::NamedType
    cuphy
    cuphy_channels
    cuphy_hdf5
    CUDA::cudart
    ${HDF5_C_LIBRARIES}
    gtest)
target_link_cuda(test_ml_chest_integration)

# Preserve production's GSL contract policy in TUs that share its span types.
# sdk::options (and aerial::common) otherwise add a throwing policy to tests.
# Keep their standard/sanitizer settings without changing cuphy's behavior.
set(_ml_chest_cuphy_definitions
    "$<TARGET_GENEX_EVAL:cuphy,$<TARGET_PROPERTY:cuphy,COMPILE_DEFINITIONS>>")
set(_ml_chest_cuphy_throws
    "$<BOOL:$<FILTER:${_ml_chest_cuphy_definitions},INCLUDE,^gsl_CONFIG_CONTRACT_VIOLATION_THROWS(=.*)?$>>")
foreach(_ml_chest_cuphy_consumer IN ITEMS
        ml_chest_test_impl ml_chest_validation_tests ml_chest_nested_graph_tests test_ml_chest_integration)
    # Private implementation objects and their consumers must agree on the
    # selected plan geometry and sample-capacity accounting.
    target_link_libraries(${_ml_chest_cuphy_consumer} PRIVATE cuphy_ml_chest_plan_config)
    target_compile_options(${_ml_chest_cuphy_consumer} PRIVATE
        "$<$<AND:$<COMPILE_LANGUAGE:CXX,CUDA>,$<NOT:${_ml_chest_cuphy_throws}>>:-Ugsl_CONFIG_CONTRACT_VIOLATION_THROWS>")
endforeach()
unset(_ml_chest_cuphy_consumer)
unset(_ml_chest_cuphy_throws)
unset(_ml_chest_cuphy_definitions)

# The integration test can also load an externally supplied runtime. When the
# in-tree runtime is configured, building the test target produces it too.
if (TARGET ml_chest_runtime)
    add_dependencies(test_ml_chest_integration ml_chest_runtime)
    add_library(ml_chest_submission_failure_runtime SHARED ml_chest_submission_failure_runtime.cpp)
    target_link_libraries(ml_chest_submission_failure_runtime PRIVATE
        ml_chest_runtime CUDA::cuda_driver CUDA::cudart ${CMAKE_DL_LIBS} sdk::options sdk::warnings)
    target_compile_definitions(ml_chest_submission_failure_runtime PRIVATE
        ML_CHEST_REAL_RUNTIME_PATH="$<TARGET_FILE:ml_chest_runtime>")
    target_compile_definitions(test_ml_chest_integration PRIVATE
        ML_CHEST_FAILURE_RUNTIME_PATH="$<TARGET_FILE:ml_chest_submission_failure_runtime>")
    target_link_libraries(test_ml_chest_integration PRIVATE ${CMAKE_DL_LIBS})
    add_dependencies(test_ml_chest_integration ml_chest_submission_failure_runtime)
endif()

# The TVs and runtime are external test assets, so register with CTest only
# when their paths are explicitly supplied at configure time.
set(ML_CHEST_VALIDATION_TV_DIR "" CACHE PATH
    "Directory containing the ML-based ChEst integration HDF5 test vectors")
set(ML_CHEST_VALIDATION_RUNTIME "" CACHE FILEPATH
    "ML-based ChEst runtime shared library used by the integration test")

set(_ml_chest_validation_runtime "")
if (ML_CHEST_VALIDATION_RUNTIME)
    set(_ml_chest_validation_runtime "${ML_CHEST_VALIDATION_RUNTIME}")
elseif (TARGET ml_chest_runtime)
    set(_ml_chest_validation_runtime "$<TARGET_FILE:ml_chest_runtime>")
endif()

if (ML_CHEST_VALIDATION_TV_DIR AND _ml_chest_validation_runtime)
    add_test(NAME test_ml_chest_integration
        COMMAND test_ml_chest_integration
            --mlbased-runtime "${_ml_chest_validation_runtime}"
            --mlbased-tv-dir "${ML_CHEST_VALIDATION_TV_DIR}")
    set_tests_properties(test_ml_chest_integration PROPERTIES LABELS "gpu;mlbased;integration")
    cuphy_label_gpu_tests(test_ml_chest_integration)
endif()

unset(_ml_chest_validation_runtime)
