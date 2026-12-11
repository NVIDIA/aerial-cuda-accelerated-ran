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

# Embedded weight blob and rZF regularizer for the ML-BFW runtime.
#
# Inputs:  ML_BFW_MODEL_WEIGHTS_DIR (directory holding the in-tree blob).
# Outputs: ML_BFW_MODEL_WEIGHT_FILE (cache; an explicit user path is kept),
#          ACAR_ML_BFW_INPUT_SNR_SCALE (option) and ML_BFW_RZF_DEFINITIONS (the
#          solver compile definitions selected by ACAR_ML_BFW_RZF_LAMBDA_C,
#          global so tests that recompute rZF use the same regularizer).

# Rescale each UE's SRS channel so its mean per-element power is 10^(snr_db/10)
# before the model, the noise = 1 convention the checkpoint was trained with.
# snr_db is the reported per-UE SNR saturated to the model's
# [ML_BFW_SNR_MIN_DB, ML_BFW_SNR_MAX_DB] range. On by default; it bypasses the
# fused input kernel.
option(ACAR_ML_BFW_INPUT_SNR_SCALE
    "Rescale each UE's SRS channel to its (saturated) reported SNR before the ML-BFW model" ON)

# The embedded weight set is the alpha-fairness fine-tune of the conv_h_p4
# checkpoint (alpha-fair per-UE rate loss, alpha = 0.1).
#
# ACAR_ML_BFW_RZF_LAMBDA_C selects the regularizer of the initial rZF solve:
#   a C float, default "0.3f"  fixed MMSE-form lam = c * K, the form the
#                    alpha-fairness checkpoint was fine-tuned with. It assumes
#                    the channel is in the noise = 1 convention
#                    (ACAR_ML_BFW_INPUT_SNR_SCALE).
#   empty            adaptive lam = 0.5 * K / ||H||_F^2, the v3.6.2 form. It
#                    follows the channel power, so it shrinks at high SNR: on a
#                    rescaled channel it falls below the FP32 spacing of the
#                    Gram diagonal and regularizes nothing. It therefore
#                    requires ACAR_ML_BFW_INPUT_SNR_SCALE=OFF.
# A fixed factor must be positive and keep c * K finite in FP32.
set(ACAR_ML_BFW_RZF_LAMBDA_C "0.3f" CACHE STRING
    "Fixed ML-BFW rZF regularizer factor c (lam = c * K); empty selects the adaptive lam = 0.5 * K / ||H||_F^2")

# ACAR_ML_BFW_ALPHA_FAIRNESS selected between the original conv_h_p4 weights and
# this set. The alpha-fairness set is now the only one, so the option is gone;
# drop a stale cache entry so it cannot suggest a choice that no longer exists.
if (DEFINED ACAR_ML_BFW_ALPHA_FAIRNESS)
    message(WARNING "ACAR_ML_BFW_ALPHA_FAIRNESS was removed: the alpha-fairness "
        "ML-BFW weight set is always embedded. The setting is ignored.")
    unset(ACAR_ML_BFW_ALPHA_FAIRNESS CACHE)
    unset(ACAR_ML_BFW_ALPHA_FAIRNESS)
endif()

# The model loads a single embedded blob via findEmbeddedWeight("ml_bfw_weights.bin"):
# the weight set above in MLBFWPK1 v1 format (38 tensors).
# Override with -DML_BFW_MODEL_WEIGHT_FILE=<path>.
set(ML_BFW_MODEL_WEIGHT_FILE_DEFAULT
    "${ML_BFW_MODEL_WEIGHTS_DIR}/ml_bfw_weights_conv_h_p4_alpha.bin")
set(ML_BFW_MODEL_WEIGHT_FILE "${ML_BFW_MODEL_WEIGHT_FILE_DEFAULT}"
    CACHE FILEPATH "Embedded ML-BFW weight blob (findEmbeddedWeight(\"ml_bfw_weights.bin\"))")
# An existing build tree may still cache the removed base blob; move it to the
# current set. An explicit user override (any other path) is kept. Compare
# normalized paths: CMake normalizes FILEPATH values given on the command line.
set(ML_BFW_MODEL_WEIGHT_FILE_CACHED "${ML_BFW_MODEL_WEIGHT_FILE}")
set(ML_BFW_MODEL_WEIGHT_FILE_REMOVED "${ML_BFW_MODEL_WEIGHTS_DIR}/ml_bfw_weights_conv_h_p4.bin")
cmake_path(NORMAL_PATH ML_BFW_MODEL_WEIGHT_FILE_CACHED)
cmake_path(NORMAL_PATH ML_BFW_MODEL_WEIGHT_FILE_REMOVED)
if (ML_BFW_MODEL_WEIGHT_FILE_CACHED STREQUAL ML_BFW_MODEL_WEIGHT_FILE_REMOVED)
    set_property(CACHE ML_BFW_MODEL_WEIGHT_FILE PROPERTY VALUE "${ML_BFW_MODEL_WEIGHT_FILE_DEFAULT}")
    set(ML_BFW_MODEL_WEIGHT_FILE "${ML_BFW_MODEL_WEIGHT_FILE_DEFAULT}")
endif()
# Target-scoped regularizer; consumers add it to every target that compiles rZF.
if (ACAR_ML_BFW_RZF_LAMBDA_C STREQUAL "")
    if (ACAR_ML_BFW_INPUT_SNR_SCALE)
        message(FATAL_ERROR "The adaptive ML-BFW rZF regularizer (empty "
            "ACAR_ML_BFW_RZF_LAMBDA_C) requires ACAR_ML_BFW_INPUT_SNR_SCALE=OFF: on a "
            "channel rescaled to its SNR the adaptive lam rounds away in FP32.")
    endif()
    set(ML_BFW_RZF_DEFINITIONS_VALUE "")
else()
    # Treat plain positive decimal integers as floating-point factors. Reject
    # malformed literals such as 1f and bare leading-zero values such as 08.
    set(ml_bfw_rzf_factor "${ACAR_ML_BFW_RZF_LAMBDA_C}")
    if (ml_bfw_rzf_factor MATCHES "^[1-9][0-9]*$")
        string(APPEND ml_bfw_rzf_factor ".0f")
    endif()
    if ((NOT ml_bfw_rzf_factor MATCHES "^([0-9]+\\.[0-9]*|\\.[0-9]+)([eE][+-]?[0-9]+)?[fF]?$"
         AND NOT ml_bfw_rzf_factor MATCHES "^[0-9]+[eE][+-]?[0-9]+[fF]?$")
        OR NOT ml_bfw_rzf_factor MATCHES "^[0.]*[1-9]")
        message(FATAL_ERROR "ACAR_ML_BFW_RZF_LAMBDA_C='${ACAR_ML_BFW_RZF_LAMBDA_C}' is not a "
            "strictly positive float literal (for example 0.3f); leave it empty for the "
            "adaptive regularizer.")
    endif()
    set(ML_BFW_RZF_DEFINITIONS_VALUE "ML_BFW_RZF_LAMBDA_C=${ml_bfw_rzf_factor}")
endif()
set(ML_BFW_RZF_DEFINITIONS "${ML_BFW_RZF_DEFINITIONS_VALUE}"
    CACHE INTERNAL "rZF compile definitions selected by ACAR_ML_BFW_RZF_LAMBDA_C")
