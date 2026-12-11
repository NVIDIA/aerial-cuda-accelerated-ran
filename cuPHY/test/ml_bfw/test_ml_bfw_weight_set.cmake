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

# Weight-set regression: the build embeds the alpha-fairness blob with its rZF
# regularizer as one pair, an existing build tree that still caches the removed
# base blob (or the removed ACAR_ML_BFW_ALPHA_FAIRNESS option) moves to that
# pair, and an explicit ML_BFW_MODEL_WEIGHT_FILE is never replaced.
#
# Usage: cmake -DSDK_SOURCE_DIR=<repo> -DTEST_BINARY_DIR=<dir> -P test_ml_bfw_weight_set.cmake

cmake_minimum_required(VERSION 3.20)

set(ml_bfw_dir "${SDK_SOURCE_DIR}/cuPHY/src/cuphy/ml_bfw")
set(weights "${ml_bfw_dir}/weights")
set(alpha "${weights}/ml_bfw_weights_conv_h_p4_alpha.bin")
set(removed_base "${weights}/ml_bfw_weights_conv_h_p4.bin")
# The default regularizer is the fixed lam = 0.3 * K; empty selects adaptive,
# which is only accepted with the input SNR rescale off.
set(fixed_lambda "ML_BFW_RZF_LAMBDA_C=0.3f")
set(adaptive_lambda "")

if (NOT EXISTS "${alpha}")
    message(FATAL_ERROR "Missing in-tree weight blob: ${alpha}")
endif()

set(fixture "${TEST_BINARY_DIR}/fixture")
set(build "${TEST_BINARY_DIR}/build")
file(REMOVE_RECURSE "${TEST_BINARY_DIR}")
file(MAKE_DIRECTORY "${fixture}")
file(WRITE "${fixture}/CMakeLists.txt" "
cmake_minimum_required(VERSION 3.20)
project(ml_bfw_weight_set_probe NONE)
set(ML_BFW_MODEL_WEIGHTS_DIR \"${weights}\")
include(\"${ml_bfw_dir}/ml_bfw_weight_set.cmake\")
# Evaluate the definitions as a target would.
file(GENERATE OUTPUT \"\${CMAKE_BINARY_DIR}/selection.txt\"
    CONTENT \"\${ML_BFW_MODEL_WEIGHT_FILE}\\n\${ML_BFW_RZF_DEFINITIONS}\\n\")
")

# Configure the same build tree again with extra cache arguments and check the
# selected blob and regularizer as one pair. With expect_warning set, the
# configure output must also carry the removed-option warning.
function(expect_selection step expected_blob expected_definitions expect_warning)
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${fixture}" -B "${build}" ${ARGN}
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "${step}: configure failed (${result})\n${output}\n${error}")
    endif()
    file(STRINGS "${build}/selection.txt" selection)
    list(LENGTH selection count)
    list(GET selection 0 blob)
    set(definitions "")
    if (count GREATER 1)
        list(GET selection 1 definitions)
    endif()
    if (NOT blob STREQUAL expected_blob OR NOT definitions STREQUAL expected_definitions)
        message(FATAL_ERROR "${step}: got blob '${blob}' with '${definitions}', "
            "expected '${expected_blob}' with '${expected_definitions}'")
    endif()
    string(FIND "${error}" "ACAR_ML_BFW_ALPHA_FAIRNESS was removed" warning_at)
    if (expect_warning AND warning_at EQUAL -1)
        message(FATAL_ERROR "${step}: missing the removed-option warning\n${error}")
    elseif (NOT expect_warning AND NOT warning_at EQUAL -1)
        message(FATAL_ERROR "${step}: unexpected removed-option warning\n${error}")
    endif()
    file(STRINGS "${build}/CMakeCache.txt" stale REGEX "^ACAR_ML_BFW_ALPHA_FAIRNESS:")
    if (stale)
        message(FATAL_ERROR "${step}: the removed option is still cached: ${stale}")
    endif()
    message(STATUS "${step}: ${blob} [${definitions}]")
endfunction()

# Configure the same build tree with arguments that must be refused, and check
# the diagnostic names the reason.
function(expect_rejection step expected_message)
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${fixture}" -B "${build}" ${ARGN}
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if (result EQUAL 0)
        message(FATAL_ERROR "${step}: configure accepted ${ARGN}")
    endif()
    string(FIND "${error}" "${expected_message}" message_at)
    if (message_at EQUAL -1)
        message(FATAL_ERROR "${step}: missing '${expected_message}'\n${error}")
    endif()
    message(STATUS "${step}: rejected")
endfunction()

expect_selection("default" "${alpha}" "${fixed_lambda}" FALSE)
# Old build trees: the removed option and the removed base blob path.
expect_selection("removed option OFF" "${alpha}" "${fixed_lambda}" TRUE -DACAR_ML_BFW_ALPHA_FAIRNESS=OFF)
expect_selection("removed option ON" "${alpha}" "${fixed_lambda}" TRUE -DACAR_ML_BFW_ALPHA_FAIRNESS=ON)
expect_selection("cached base blob" "${alpha}" "${fixed_lambda}" FALSE
    "-DML_BFW_MODEL_WEIGHT_FILE=${removed_base}")
expect_selection("reconfigure" "${alpha}" "${fixed_lambda}" FALSE)

# An explicit blob is the user's choice and survives reconfiguration; the
# regularizer is selected independently of the blob.
set(custom "${TEST_BINARY_DIR}/custom_weights.bin")
file(WRITE "${custom}" "custom")
expect_selection("custom path" "${custom}" "${fixed_lambda}" FALSE "-DML_BFW_MODEL_WEIGHT_FILE=${custom}")
expect_selection("custom path, reconfigure" "${custom}" "${fixed_lambda}" FALSE)

# Valid floating-point literals are passed through unchanged, and a plain
# decimal integer is emitted as a float literal.
expect_selection("nondefault lambda" "${custom}" "ML_BFW_RZF_LAMBDA_C=0.25f" FALSE
    -DACAR_ML_BFW_RZF_LAMBDA_C=0.25f)
expect_selection("exponent lambda" "${custom}" "ML_BFW_RZF_LAMBDA_C=1e-3f" FALSE
    -DACAR_ML_BFW_RZF_LAMBDA_C=1e-3f)
expect_selection("integer lambda" "${custom}" "ML_BFW_RZF_LAMBDA_C=1.0f" FALSE
    -DACAR_ML_BFW_RZF_LAMBDA_C=1)

# Invalid syntax and zero mantissas are rejected before emitting a definition.
foreach (invalid IN ITEMS "-0.3f" "0" "0.0f" "abc" "0.3f+1" "inf" "nan" "1f" "08")
    expect_rejection("invalid lambda ${invalid}" "is not a strictly positive float literal"
        "-DACAR_ML_BFW_RZF_LAMBDA_C=${invalid}")
endforeach()

# The adaptive regularizer is opt-in and requires the input SNR rescale off; it
# survives reconfiguration and can be reverted.
expect_rejection("adaptive lambda with rescale" "requires ACAR_ML_BFW_INPUT_SNR_SCALE=OFF"
    -DACAR_ML_BFW_RZF_LAMBDA_C= -DACAR_ML_BFW_INPUT_SNR_SCALE=ON)
expect_selection("adaptive lambda" "${custom}" "${adaptive_lambda}" FALSE
    -DACAR_ML_BFW_RZF_LAMBDA_C= -DACAR_ML_BFW_INPUT_SNR_SCALE=OFF)
expect_selection("adaptive lambda, reconfigure" "${custom}" "${adaptive_lambda}" FALSE)
expect_rejection("rescale back on with adaptive lambda" "requires ACAR_ML_BFW_INPUT_SNR_SCALE=OFF"
    -DACAR_ML_BFW_INPUT_SNR_SCALE=ON)
expect_selection("fixed lambda again" "${custom}" "${fixed_lambda}" FALSE
    -DACAR_ML_BFW_RZF_LAMBDA_C=0.3f -DACAR_ML_BFW_INPUT_SNR_SCALE=ON)
