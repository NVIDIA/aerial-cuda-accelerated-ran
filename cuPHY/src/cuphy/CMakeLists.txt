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

# CUDA::nvToolsExt is deprecated in cmake 3.25 and not present in newer CTKs.
# Define a fake target to avoid cmake 3.25 error message in find_package(CUDAToolkit) with newer CTKs.
if (NOT TARGET CUDA::nvToolsExt)
    add_library(CUDA::nvToolsExt IMPORTED INTERFACE)
endif()
find_package(CUDAToolkit REQUIRED)
find_package(gsl-lite REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(WiseEnum REQUIRED)

find_path(CUPHY_TENSORRT_INCLUDE_DIR NvInfer.h REQUIRED)
find_package(mathdx REQUIRED COMPONENTS cufftdx CONFIG PATHS "/usr/local/nvidia/mathdx/26.03/")

# Generation of compile time LUTs for CRC

set (LUTS_DIR "${CMAKE_CURRENT_BINARY_DIR}/LUTS")

file(MAKE_DIRECTORY ${LUTS_DIR})

add_executable(genLUT crc/gen_crc_LUTs.cpp descrambling/descrambling.hpp)

target_include_directories(genLUT PUBLIC ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
target_link_libraries(genLUT PUBLIC aerial_utils)

add_custom_command( OUTPUT
            ${LUTS_DIR}/G_CRC_24_A_P_LUT.h
            ${LUTS_DIR}/G_CRC_24_B_P_LUT.h
            ${LUTS_DIR}/G_CRC_16_P_LUT.h
            ${LUTS_DIR}/GOLD_1_SEQ_LUT.h
            ${LUTS_DIR}/GOLD_2_32_P_LUT.h
            DEPENDS crc/crc.hpp crc/gen_crc_LUTs.cpp descrambling/descrambling.hpp cuphy.h
            COMMAND genLUT ${LUTS_DIR}
            COMMENT "Generating LUTs for CRC and Descrambling")

add_custom_target(CRCLUTGEN DEPENDS
            ${LUTS_DIR}/G_CRC_24_A_P_LUT.h
            ${LUTS_DIR}/G_CRC_24_B_P_LUT.h
            ${LUTS_DIR}/G_CRC_16_P_LUT.h
            ${LUTS_DIR}/GOLD_1_SEQ_LUT.h
            ${LUTS_DIR}/GOLD_2_32_P_LUT.h
            )

if (NOT CMAKE_BUILD_TYPE MATCHES "Release" OR ENABLE_LINE_INFO)
    list(APPEND CUPHY_NVCC_FLAGS -lineinfo)
endif()
#message("lineinfo flag value: ${CUPHY_NVCC_FLAGS}")

# LDPC library sources are a subset of the cuPHY library sources
set(CUPHY_LDPC_SOURCES
    cuphy.h
    cuphy_ldpc.cpp
    cuphy_common.cpp
    ldpc/ldpc_api.cpp
    ldpc/ldpc_api.hpp
    ldpc/ldpc_cb_kernel_api.h
    ldpc/ldpc_cb_kernel_spi.cpp
    ldpc/ldpc_cb_prepare_launch.cpp

    cuphy_context.hpp
    cuphy_context.cpp
    tensor_desc.cpp
    convert_tensor.cuh
    convert_tensor.cu

    soft_demapper/soft_demapper.hpp
    soft_demapper/soft_demapper.cu
    soft_demapper/soft_demapper.cuh
    soft_demapper/soft_demapper_tables.cuh
    soft_demapper/soft_demapper_tables.h

    error_correction/nrLDPC.cuh
    error_correction/nrLDPC_flat.cuh
    error_correction/ldpc.cuh
    error_correction/ldpc2_sign.cuh
    error_correction/ldpc2_sign_split.cuh
    error_correction/ldpc2_llr_loader.cuh
    error_correction/ldpc2_min_sum_update_half_0.cuh
    error_correction/ldpc2_min_sum_update_half_1.cuh
    error_correction/ldpc2_c2v.cuh
    error_correction/ldpc2_box_plus.cuh
    error_correction/ldpc.hpp
    error_correction/ldpc_load_store.cuh
    error_correction/ldpc2_dec_output.cuh
    error_correction/ldpc.cpp
    error_correction/ldpc2.hpp
    error_correction/ldpc2_bg_desc_8.cpp
    error_correction/ldpc2_bg_desc_16.cpp
    error_correction/ldpc2_bg_desc_nzs_16.cpp
    error_correction/ldpc2_bg_adj_desc_8.cpp
    error_correction/ldpc2_bg_adj_desc_16.cpp
    error_correction/ldpc2_bg_adj_desc_nzs_16.cpp
    error_correction/ldpc2_bg_adj_desc_nzs_32.cpp
    error_correction/ldpc2_bg_adj_desc_32.cpp
    error_correction/ldpc2_bg_desc.hpp
    error_correction/ldpc2_c2v_cache_register.cuh
    error_correction/ldpc2_c2v_cache_global.cuh
    error_correction/ldpc2_c2v_cache_shared.cuh
    error_correction/ldpc2_c2v_cache_split.cuh
    error_correction/ldpc2_schedule_dynamic_desc.cuh
    error_correction/ldpc2_app_address.cuh
    error_correction/ldpc2_app_address_fp.cuh
    error_correction/ldpc2_app_address_fp_desc.cuh
    error_correction/ldpc2_app_address_fp_dp_desc.cuh
    error_correction/ldpc2_app_address_nzs_util.cuh
    error_correction/ldpc2_reg_index_fp_desc_dyn.hpp
    error_correction/ldpc2_reg_index_fp_desc_dyn.cu
    error_correction/ldpc2_reg_index_fp_desc_dyn_small.hpp
    error_correction/ldpc2_reg_index_fp_desc_dyn_small.cu
    error_correction/ldpc2_reg_index_fp_x2_desc_dyn.hpp
    error_correction/ldpc2_reg_index_fp_x2_desc_dyn.cu
    error_correction/ldpc2_reg_index_fp_desc_dyn_row_dep.hpp
    error_correction/ldpc2_reg_index_fp_desc_dyn_row_dep.cu
    error_correction/ldpc2_reg_index_fp_dp_desc_dyn_row_dep.hpp
    error_correction/ldpc2_reg_index_fp_dp_desc_dyn_row_dep.cu
    error_correction/ldpc2_shm_index_fp_desc_dyn.hpp
    error_correction/ldpc2_shm_index_fp_desc_dyn.cu
    error_correction/ldpc2_index_fp_x2_allreg.hpp
    error_correction/ldpc2_index_fp_x2_allreg.cu
    error_correction/ldpc2_index_fp_x2_allreg_regapp.hpp
    error_correction/ldpc2_index_fp_x2_allreg_regapp.cu
    error_correction/ldpc2_split_index_bp_x2_desc_dyn.hpp
    error_correction/ldpc2_split_index_bp_x2_desc_dyn.cu
    error_correction/ldpc2_index_bp_x2_lowp.hpp
    error_correction/ldpc2_index_bp_x2_lowp.cu
    # Band decoders: the BG1 / p=4 / Z=384 point kernel and the four
    # consolidated Z >= 256 band kernels.
    error_correction/ldpc2_algo103.hpp
    error_correction/ldpc2_algo103.cuh
    error_correction/ldpc2_algo103.cu
    error_correction/ldpc2_algo103_clm_pairs.hpp
    error_correction/ldpc2_algo103_clm_pairs.cuh
    error_correction/ldpc2_algo103_clm_pairs.cu
    error_correction/ldpc2_algo201.hpp
    error_correction/ldpc2_algo201.cu
    error_correction/ldpc2_algo202.hpp
    error_correction/ldpc2_algo202.cu
    error_correction/ldpc2_algo203.hpp
    error_correction/ldpc2_algo203.cu
    error_correction/ldpc2_algo204.hpp
    error_correction/ldpc2_algo204.cu
    error_correction/ldpc2_algo205.hpp
    error_correction/ldpc2_algo205.cu
    error_correction/ldpc2_shuffled.hpp
    error_correction/ldpc2_shuffled.cu
    error_correction/ldpc2_algo211.hpp
    error_correction/ldpc2_algo211.cu
    error_correction/ldpc2_algo212.hpp
    error_correction/ldpc2_algo212.cu
    error_correction/ldpc2_c2v_cache_split_band.cuh
    error_correction/ldpc2_app_address_dp_z_imm.cuh
    error_correction/ldpc2_box_plus_x2.cuh
    error_correction/ldpc2_split_index_dp_x2_desc_dyn.hpp
    error_correction/ldpc2_split_index_dp_x2_desc_dyn.cu
    error_correction/ldpc2_split_index_p_x2_desc_dyn.hpp
    error_correction/ldpc2_split_index_p_x2_desc_dyn.cu
    error_correction/ldpc2_split_index_fp_x2_desc_dyn.hpp
    error_correction/ldpc2_split_index_fp_x2_desc_dyn.cu
    error_correction/ldpc2_split_index_fp_dp_x2_desc_dyn.hpp
    error_correction/ldpc2_split_index_fp_dp_x2_desc_dyn.cu
    error_correction/ldpc2_reg_box_plus_fp.hpp
    error_correction/ldpc2_reg_box_plus_fp.cu
    error_correction/ldpc2_reg_box_plus_fp_dp.hpp
    error_correction/ldpc2_reg_box_plus_fp_dp.cu
    error_correction/ldpc2_reg_box_plus_fp8_fp.hpp
    error_correction/ldpc2_reg_box_plus_fp8_fp.cu
    error_correction/ldpc2_reg_box_plus_fp8_fp_dp.hpp
    error_correction/ldpc2_reg_box_plus_fp8_fp_dp.cu
    error_correction/ldpc2_reg_box_plus_spec.hpp
    error_correction/ldpc2_reg_box_plus_spec.cu
    error_correction/ldpc2_reg_box_plus_spec_high.hpp
    error_correction/ldpc2_reg_box_plus_spec_high.cu
    error_correction/ldpc2_c2v_fp8.cuh
    error_correction/ldpc2_c2v_x2.cuh
    error_correction/ldpc2.cuh
    error_correction/ldpc2.cpp
    error_correction/ldpc_encode.cu
    error_correction/nrLDPC_templates.cuh

    rate_matching/rate_matching.cu

    dl_rate_matching/dl_rate_matching.cuh
    dl_rate_matching/dl_rate_matching.cu

    crc/crc.cu
)

# ----------------------------------------------------------------------
# Main cuphy library - links against cuphy_ldpc
# ----------------------------------------------------------------------

add_library(cuphy
    cuphy_err.hpp
    cuphy_utils.hpp
    cuphy.cpp
    cuphy_internal.h
    common_utils.hpp
    device.hpp
    device.cpp
    type_convert.hpp
    empty_kernels.hpp
    empty_kernels.cu
    cuphy_kernel_util.cuh
    bfc/bfc.cu
    bfc/bfw_fallback_policy.h
    bfc/bfw_module.hpp
    bfc/bfw_module.cpp
    bfc/bfw_fallback_module.cpp
    bfc/rzf_bfw_module.cpp
    bfc/ml_based_bfw_module.cpp
    ch_est/IModule.hpp
    ch_est/IGraph_mgr.hpp
    ch_est/IStream.hpp
    ch_est/chest_factory.hpp
    ch_est/chest_factory.cpp
    ch_est/ch_est.hpp
    ch_est/ch_est_stream.hpp
    ch_est/ch_est_stream.cpp
    ch_est/ch_est_graph_mgr.hpp
    ch_est/ch_est_graph_mgr.cpp
    ch_est/ch_est_utils.hpp
    ch_est/ch_est_null_graphs.hpp
    ch_est/ch_est_types.hpp
    ch_est/trtengine_chest.cpp
    ch_est/trtengine_chest.hpp
    ch_est/ml_chest/ml_chest.cpp
    ch_est/ml_chest/ml_chest.hpp
    ch_est/ml_chest/ml_chest_graph_mgr.cpp
    ch_est/ml_chest/ml_chest_graph_mgr.hpp
    ch_est/ml_chest/ml_chest_batch_assembler.cpp
    ch_est/ml_chest/ml_chest_batch_assembler.hpp
    ch_est/ml_chest/ml_chest_adapter.cpp
    ch_est/ml_chest/ml_chest_adapter.hpp
    ch_est/ml_chest/ml_chest_sample_desc.hpp
    ch_est/ml_chest/ml_chest_wrapper.cu
    ch_est/ml_chest/ml_chest_wrapper.hpp
    ch_est/ch_est_config_loader.hpp
    ch_est/ch_est_yaml_loader.cpp
    ch_est/ch_est_trtengine_pre_post_conversion.hpp
    ch_est/ch_est_trtengine_pre_post_converion.cu
    pusch_start_kernels_interface.hpp
    pusch_start_kernels.hpp
    pusch_start_kernels.cu
    pusch_noise_intf_est/pusch_noise_intf_est.cu
    cfo_ta_est/cfo_ta_est.hpp
    cfo_ta_est/cfo_ta_est.cu
    descrambling/descrambling.cu
    pusch_rssi/pusch_rssi.cu
    pucch_receiver/rm_decoder.cu
    pucch_receiver/rm_decoder.hpp
    simplex_decoder/simplex_decoder.cu
    simplex_decoder/simplex_decoder.hpp
    prach_receiver/prach_receiver.cu
    modulation_mapper/modulation_mapper.cu
    pdcch/embed_pdcch_tf_signal.cu
    pdcch/pdcch_fused_tx.cu
    pdsch_dmrs/pdsch_dmrs.cu
    ss/ss.cu
    trt_engine/trt_engine.cpp
    trt_engine/trt_engine.hpp
    trt_engine/trt_engine_params.hpp
    trt_engine/trt_engine_interfaces.hpp
    polar_encoder/polar_encoder.cu
    comp_cwTreeTypes/comp_cwTreeTypes.cu
    comp_cwTreeTypes/comp_cwTreeTypes.hpp
    pucch_F0_receiver/pucch_F0_receiver.cu
    pucch_F0_receiver/pucch_F0_receiver.hpp
    pucch_F1_receiver/pucch_F1_receiver.cu
    pucch_F1_receiver/pucch_F1_receiver.hpp
    pucch_F2_front_end/pucch_F2_front_end.cu
    pucch_F2_front_end/pucch_F2_front_end.hpp
    pucch_F3_front_end/pucch_F3_front_end.cu
    pucch_F3_front_end/pucch_F3_front_end.hpp
    pucch_F3_front_end/pucch_F3_csi2Ctrl.cu
    pucch_F3_front_end/pucch_F3_csi2Ctrl.hpp
    pucch_F3_front_end/pucch_F3_segLLRs.cu
    pucch_F3_front_end/pucch_F3_segLLRs.hpp
    pucch_F234_uci_seg/pucch_F234_uci_seg.cu
    pucch_F234_uci_seg/pucch_F234_uci_seg.hpp
    csirs/csirs.cuh
    csirs/csirs_tf_signal.cu
    csirs_rx/csirs_rx.cuh
    csirs_rx/csirs_rx.cu
    srstx/srstx_tf_signal.cu
    rng/rng.hpp
    rng/rng.cu
    variant.hpp
    variant.cpp
    tensor_fill.hpp
    tensor_fill.cu
    tensor_tile.hpp
    tensor_tile.cu
    tensor_elementwise.hpp
    tensor_elementwise.cu
    tensor_reduction.hpp
    tensor_reduction.cu
    polar_seg_deRm_deItl/polar_seg_deRm_deItl.cu
    polar_seg_deRm_deItl/polar_seg_deRm_deItl.hpp
    uci_on_pusch/uciOnPusch_segLLRs1.cu
    uci_on_pusch/uciOnPusch_segLLRs1.hpp
    polar_decoder/polar_decoder.cu
    polar_decoder/polar_decoder.hpp
    uci_on_pusch/uciOnPusch_segLLRs2.cu
    uci_on_pusch/uciOnPusch_segLLRs2.hpp
    uci_on_pusch/uciOnPusch_segLLRs0.cu
    uci_on_pusch/uciOnPusch_segLLRs0.hpp
    uci_on_pusch/uciOnPusch_csi2Ctrl.cu
    uci_on_pusch/uciOnPusch_csi2Ctrl.hpp
    srs_chEst/srs_chEst.cu
    srs_chEst/srs_chEst.hpp
    cuphy_pti.cpp
    cuphy_pti.cu
    copy_kernel.cu
    cupti_helper.cpp
)

# Route this target's compiles through the memory-bounded 'cuda' Ninja job pool.
# Its .cu kernels are measured compile-memory heavy (channel_eq.cu is the largest); the pool depth is
# auto-derived from available RAM in cmake/JobPools.cmake.
cuphy_target_compile_pool(cuphy "${ACAR_CUDA_POOL_NAME}")


# ----------------------------------------------------------------------
# cuphy_pti library - Performance Timing Interface
# ----------------------------------------------------------------------
add_library(cuphy_pti STATIC cuphy_pti.cpp cuphy_pti.cu)
set_property(TARGET cuphy_pti PROPERTY POSITION_INDEPENDENT_CODE ON)
target_compile_options(cuphy_pti PRIVATE ${AERIAL_ARCH_TUNE_FLAGS})

# Public headers for cuphy_pti
target_include_directories(cuphy_pti PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

# cuphy_pti dependencies
set(NVLOG_LIB nvlog)
if (NOT BUILD_SHARED_LIBS)
    set(NVLOG_LIB nvlog_static)
endif()
target_link_libraries(cuphy_pti PUBLIC CUDA::cudart ${NVLOG_LIB})
target_link_libraries(cuphy_pti PUBLIC aerial_utils)

# Install cuphy_pti
install(TARGETS cuphy_pti DESTINATION lib)
install(FILES cuphy_pti.hpp DESTINATION include)

# Create an alias for namespaced usage
add_library(cuphy::cuphy_pti ALIAS cuphy_pti)

# ----------------------------------------------------------------------
# Main cuphy library
# ----------------------------------------------------------------------

set_property(TARGET cuphy PROPERTY POSITION_INDEPENDENT_CODE ON)

target_compile_options(cuphy PRIVATE ${AERIAL_ARCH_TUNE_FLAGS})

target_link_options(cuphy PRIVATE $<$<CONFIG:Release>:-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cuphy.map -s>)
set_property(TARGET cuphy APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cuphy.map")

add_dependencies(cuphy CRCLUTGEN)
target_include_directories(cuphy PUBLIC ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        # If wise_enum is installed in the container, we could just have it in target_link_libraries WiseEnum::wise_enum
        # and the include would be wise_enum/wise_enum.
        ${wise_enum_SOURCE_DIR})
target_include_directories(cuphy PRIVATE crc
                                         ../../examples/common/
                                         ../compression_decompression
       	                                 bfc
                                         channel_eq
                                         ch_est
                                         csirs
                                         csirs_rx
                                         pusch_noise_intf_est
                                         Gold_sequence
                                         pucch_F0_receiver
                                         pucch_F1_receiver
                                         pucch_F2_front_end
                                         pucch_F3_front_end
                                         pucch_F234_uci_seg
                                         cfo_ta_est
                                         descrambling
                                         dl_rate_matching
                                         rate_matching
                                         modulation_mapper
                                         "${CMAKE_CURRENT_BINARY_DIR}/LUTS"
                                         error_correction
                                         pusch_rssi
                                         pucch_receiver
                                         simplex_decoder
                                         prach_receiver
                                         pdsch_dmrs
                                         polar_encoder
                                         pdcch
                                         ss
                                         trt_engine
                                         soft_demapper
                                         rng
                                         comp_cwTreeTypes
                                         polar_seg_deRm_deItl
                                         uci_on_pusch
                                         polar_decoder
                                         srs_chEst
                                         ml_chest
                                         ../../nvlog
                                         )

set(CUPHY_OPTS ${CUPHY_PTXAS_OPTIONS} --cudart static ${CUPHY_NVCC_FLAGS} --threads 0 --expt-relaxed-constexpr)

# ML-based ChEst frequency plans are compile-time kernel specializations. Configure only
# their PRB coverage; the native frequency extents are derived as
# align_up(max_prb * 6, 64) in ml_chest_plan_config.hpp.
# The in-tree model runs PRB <= 32 / 64 / 128 / 273 -> F 192 / 384 / 768 / 1664 (the grids the model was trained and evaluated on).
set(ACAR_ML_CHEST_PLAN_MAX_PRBS "32;64;128;273"
    CACHE STRING "Ascending ML-based ChEst compile-time frequency-plan widths in PRBs")
set(_ml_chest_plan_max_prbs ${ACAR_ML_CHEST_PLAN_MAX_PRBS})
# (the resolved table, read by the runtime target and the tests)
set(ML_CHEST_PLAN_MAX_PRBS_RESOLVED "${_ml_chest_plan_max_prbs}" CACHE INTERNAL "resolved ML-based ChEst plan table")
list(LENGTH _ml_chest_plan_max_prbs _ml_chest_plan_count)
if (NOT _ml_chest_plan_count EQUAL 4)
    message(FATAL_ERROR
        "ACAR_ML_CHEST_PLAN_MAX_PRBS must contain exactly four PRB widths (got ${_ml_chest_plan_count})")
endif()

set(_ml_chest_plan_definitions "")
set(_ml_chest_plan_frequency_extents "")
set(_ml_chest_previous_prb 0)
set(_ml_chest_previous_frequency_extent 0)
foreach(_ml_chest_plan_index RANGE 0 3)
    list(GET _ml_chest_plan_max_prbs ${_ml_chest_plan_index} _ml_chest_plan_prb)
    if (NOT _ml_chest_plan_prb MATCHES "^[1-9][0-9]*$" OR _ml_chest_plan_prb GREATER 273)
        message(FATAL_ERROR
            "ACAR_ML_CHEST_PLAN_MAX_PRBS entry ${_ml_chest_plan_index} must be an integer in [1, 273] (got ${_ml_chest_plan_prb})")
    endif()
    if (_ml_chest_plan_prb LESS_EQUAL _ml_chest_previous_prb)
        message(FATAL_ERROR "ACAR_ML_CHEST_PLAN_MAX_PRBS must be strictly ascending")
    endif()

    math(EXPR _ml_chest_plan_frequency_extent "((${_ml_chest_plan_prb} * 6 + 63) / 64) * 64")
    if (_ml_chest_plan_frequency_extent LESS_EQUAL _ml_chest_previous_frequency_extent)
        message(FATAL_ERROR
            "ACAR_ML_CHEST_PLAN_MAX_PRBS entries must produce distinct ascending 64-row-aligned frequency extents")
    endif()

    list(APPEND _ml_chest_plan_definitions
        "MLBASED_PLAN_${_ml_chest_plan_index}_MAX_PRB=${_ml_chest_plan_prb}")
    list(APPEND _ml_chest_plan_frequency_extents "${_ml_chest_plan_frequency_extent}")
    set(_ml_chest_previous_prb ${_ml_chest_plan_prb})
    set(_ml_chest_previous_frequency_extent ${_ml_chest_plan_frequency_extent})
endforeach()

# Routing ceilings per plan (PRBs; 0 = the default margin rule). AUTO: the in-tree table 32;64;128;273 routes up to each plan's
# physical ceiling (the model is trained with bands that fill their grid); any other table the margin rule.
if (_ml_chest_plan_max_prbs STREQUAL "32;64;128;273")
    set(_ml_chest_routing_default "32;64;128;273")
else()
    set(_ml_chest_routing_default "0;0;0;0")
endif()
set(ACAR_ML_CHEST_PLAN_ROUTING_MAX_PRBS "AUTO"
    CACHE STRING "Per-plan ML-based ChEst routing ceilings in PRBs (0 = default margin rule; AUTO: the plan table's default)")
if (ACAR_ML_CHEST_PLAN_ROUTING_MAX_PRBS STREQUAL "AUTO")
    set(_ml_chest_routing_max_prbs ${_ml_chest_routing_default})
else()
    set(_ml_chest_routing_max_prbs ${ACAR_ML_CHEST_PLAN_ROUTING_MAX_PRBS})
endif()
list(LENGTH _ml_chest_routing_max_prbs _ml_chest_routing_count)
if (NOT _ml_chest_routing_count EQUAL 4)
    message(FATAL_ERROR "ACAR_ML_CHEST_PLAN_ROUTING_MAX_PRBS must contain exactly four entries")
endif()
foreach(_ml_chest_plan_index RANGE 0 3)
    list(GET _ml_chest_routing_max_prbs ${_ml_chest_plan_index} _ml_chest_routing_prb)
    list(GET _ml_chest_plan_max_prbs ${_ml_chest_plan_index} _ml_chest_plan_prb)
    if (NOT _ml_chest_routing_prb MATCHES "^(0|[1-9][0-9]*)$" OR _ml_chest_routing_prb GREATER _ml_chest_plan_prb)
        message(FATAL_ERROR
            "ACAR_ML_CHEST_PLAN_ROUTING_MAX_PRBS entry ${_ml_chest_plan_index} must be 0 or in [1, ${_ml_chest_plan_prb}], written in decimal without leading zeros (got ${_ml_chest_routing_prb})")
    endif()
    list(APPEND _ml_chest_plan_definitions "MLBASED_PLAN_${_ml_chest_plan_index}_ROUTING_MAX_PRB=${_ml_chest_routing_prb}")
endforeach()

add_library(cuphy_ml_chest_plan_config INTERFACE)
target_compile_definitions(cuphy_ml_chest_plan_config INTERFACE ${_ml_chest_plan_definitions})

target_compile_options(cuphy PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CUPHY_OPTS}>)
target_compile_definitions(cuphy PRIVATE CUPHY_CLMAD_BUILD_ENABLED=${CUPHY_CLMAD_BUILD_ENABLED})
target_link_libraries(cuphy PRIVATE cuphy_ml_chest_plan_config)

# ----------------------------------------------------------------------
# ML-based ChEst runtime library - built in ml_chest/, loaded by cuphy via dlopen.
# Gated behind an option so default configures never process model sources;
# configure with -DACAR_ENABLE_ML_CHEST=ON to request the ml_chest_runtime target.
# The subdirectory reports and skips the target when its model or weights are
# unavailable, while cuphy can still load an externally supplied runtime.
# ----------------------------------------------------------------------

option(ACAR_ENABLE_ML_CHEST "Build the one-symbol ML-based ChEst runtime" OFF)

# ML-based ChEst loader search paths.
# Automatic discovery is limited to enabled Linux shared builds, as for ML BFW.
# Installed runtimes sit beside libcuphy; static builds use explicit paths.
if (ACAR_ENABLE_ML_CHEST AND BUILD_SHARED_LIBS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_property(TARGET cuphy APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
    target_link_options(cuphy PRIVATE "LINKER:--enable-new-dtags")
endif()
# End ML-based ChEst loader search paths.

if (ACAR_ENABLE_ML_CHEST)
    add_subdirectory(ml_chest)
endif()

set_source_files_properties(prach_receiver/prach_receiver.cu PROPERTIES COMPILE_FLAGS --use_fast_math)
set_source_files_properties(ss/ss.cu PROPERTIES COMPILE_FLAGS --use_fast_math)
set_source_files_properties(srs_chEst/srs_chEst.cu PROPERTIES COMPILE_FLAGS --use_fast_math)

# ---------------------------------------------------------------------------
# Heavy-TU pool: channel_eq.cu and ch_est.cu are the two measured compile-memory
# heavy translation units.  They get their own depth-N 'heavy' Ninja pool (auto-derived
# from RAM in cmake/JobPools.cmake) so they do NOT consume slots in the 'cuda' pool shared
# with the rest of cuphy, and at depth 1 they never overlap each other (no combined
# spike).  They must be a separate OBJECT library because
# JOB_POOL_COMPILE is per-target (there is no per-source pool in CMake 3.28).
add_library(cuphy_heavy_obj OBJECT
    channel_eq/channel_eq.cu
    ch_est/ch_est.cu
)
add_dependencies(cuphy_heavy_obj CRCLUTGEN)
set_property(TARGET cuphy_heavy_obj PROPERTY POSITION_INDEPENDENT_CODE ON)
# Inherit cuphy's compile environment (includes/definitions/options) verbatim so
# these two files compile exactly as they would inside cuphy.  cuphy's COMPILE_OPTIONS already carry
# AERIAL_ARCH_TUNE_FLAGS and the CUDA CUPHY_OPTS, so do NOT re-add them here (would duplicate).
# Preserve -isystem (warning behavior under -Werror) by mirroring SYSTEM includes too.
target_include_directories(cuphy_heavy_obj PRIVATE $<TARGET_PROPERTY:cuphy,INCLUDE_DIRECTORIES>)
target_include_directories(cuphy_heavy_obj SYSTEM PRIVATE $<TARGET_PROPERTY:cuphy,SYSTEM_INCLUDE_DIRECTORIES>)
target_compile_definitions(cuphy_heavy_obj PRIVATE $<TARGET_PROPERTY:cuphy,COMPILE_DEFINITIONS>)
target_compile_options(cuphy_heavy_obj PRIVATE $<TARGET_PROPERTY:cuphy,COMPILE_OPTIONS>)
# Mirror cuphy's shared-library DEFINE_SYMBOL (CMake auto-defaults to <target>_EXPORTS for
# SHARED/MODULE but the property can be unset while CMake still applies it) so the heavy objects
# see the same export-visibility defines as compiles inside cuphy.
get_property(_cuphy_type TARGET cuphy PROPERTY TYPE)
get_property(_cuphy_sym  TARGET cuphy PROPERTY DEFINE_SYMBOL)
if(_cuphy_type STREQUAL SHARED_LIBRARY OR _cuphy_type STREQUAL MODULE_LIBRARY)
    if(NOT _cuphy_sym)
        set(_cuphy_sym cuphy_EXPORTS)     # documented CMake fallback for the auto DEFINE_SYMBOL
    endif()
    target_compile_definitions(cuphy_heavy_obj PRIVATE ${_cuphy_sym})
endif()
set_source_files_properties(channel_eq/channel_eq.cu PROPERTIES COMPILE_FLAGS --use_fast_math)
set_source_files_properties(ch_est/ch_est.cu PROPERTIES COMPILE_FLAGS --use_fast_math)
cuphy_target_compile_pool(cuphy_heavy_obj "${ACAR_HEAVY_POOL_NAME}")
# Pull the heavy objects into cuphy (they are excluded from cuphy's source list above).
target_sources(cuphy PRIVATE $<TARGET_OBJECTS:cuphy_heavy_obj>)

# ----------------------------------------------------------------------
# ML-based BFW runtime library, loaded at runtime by cuphy's BFW module
# adapter. This option only controls the in-tree runtime artifact; cuphy can
# always load an external runtime. The generic adapter remains in cuphy.
# ----------------------------------------------------------------------

option(ACAR_ENABLE_ML_BFW "Configure the ML-based BFW runtime targets (ml_bfw/)" OFF)

# Rank 3 and rank 4 coverage, plus mixed rank inside one UE group. The model's
# extents are compile-time because its layouts, its aux and physics
# specializations and its body instantiations are all selected from them, so a
# build either emits the 4-wide forms or it does not.
#
# MAX_RANK is 4 and not 3 deliberately: 3 divides neither stream bucket, so a
# rank-3 UE rides the 4-wide layout with one zero-padded slot. ml_bfw_model.h
# rejects 3 with an #error rather than letting it reach the physics.
#
# The other three are pinned rather than left to their own derivations, each of
# which would otherwise move somewhere nobody asked for:
#
#   MAX_UES derives as MAX_STREAMS / MAX_RANK, which is 8 here, and that drops
#     16x1 and 16x2 out of the registry entirely.
#   DEFAULT_RANK derives as MAX_RANK and DEFAULT_UES as 16 / DEFAULT_RANK, which
#     moves the default point from 8x2 to 4x4. Under graph mode the default point
#     is the one point that always holds a captured graph, so that shift would
#     send every 8x2 slot to rZF without reporting anything.
#
# The definitions are set in this directory scope and applied to cuphy
# (PRIVATE); the ml_bfw subdirectory inherits the list and applies it to the
# in-tree runtime too, so both sides of the dlopen share the capacities. An
# externally built runtime must pass matching ML_BFW_MODEL_* definitions
# through its own build. ml_based_bfw_module.cpp checks the library's
# reported capacities against the header it was itself compiled with and
# refuses the pair at creation when they disagree.
option(ACAR_ML_BFW_FULL_RANK
       "Build the ML-based BFW model with rank 1/2/3/4 and mixed-rank coverage" OFF)
if (ACAR_ML_BFW_FULL_RANK)
    set(ML_BFW_CAP_DEFINITIONS
        ML_BFW_MODEL_MAX_STREAMS=32u
        ML_BFW_MODEL_MAX_RANK=4u
        ML_BFW_MODEL_MAX_UES=16u
        ML_BFW_MODEL_DEFAULT_RANK=2u
        ML_BFW_MODEL_DEFAULT_UES=8u)
    target_compile_definitions(cuphy PRIVATE ${ML_BFW_CAP_DEFINITIONS})
    message(STATUS "ML-BFW: rank 1/2/3/4 coverage, 16 UE capacity, default point 8x2")
endif()

# Add automatic runtime discovery only for MLBF-enabled shared builds.
# Installed runtimes sit beside libcuphy, so basename lookup remains relocatable.
# RUNPATH lets an intentional LD_LIBRARY_PATH override take precedence.
if (ACAR_ENABLE_ML_BFW AND BUILD_SHARED_LIBS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_property(TARGET cuphy APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
    target_link_options(cuphy PRIVATE "LINKER:--enable-new-dtags")
endif()

if (ACAR_ENABLE_ML_BFW)
    add_subdirectory(ml_bfw)
endif()

# The public runtime/model ABI is needed by external ML-BFW implementations even
# when the optional in-tree model artifact is disabled.
install(FILES ml_bfw/ml_bfw_runtime.h ml_bfw/ml_bfw_model.h DESTINATION include)

set_source_files_properties(cfo_est/cfo_est.cu PROPERTIES COMPILE_FLAGS --use_fast_math)
set_source_files_properties(pusch_noise_intf_est/pusch_noise_intf_est.cu PROPERTIES COMPILE_FLAGS --use_fast_math)
set_source_files_properties(pusch_rssi/pusch_rssi.cu PROPERTIES COMPILE_FLAGS --use_fast_math)

install(TARGETS cuphy DESTINATION lib)
install(FILES cuphy.h utils.cuh DESTINATION include)

target_include_directories(cuphy SYSTEM PRIVATE "${CUPHY_TENSORRT_INCLUDE_DIR}")
if (BUILD_SHARED_LIBS)
    # Let dlopen find a private TensorRT installation when running from the build tree.
    find_library(NVINFER NAMES nvinfer)
    if (NVINFER)
        get_filename_component(tensorrt_library_dir "${NVINFER}" DIRECTORY)
        set_property(TARGET cuphy APPEND PROPERTY BUILD_RPATH "${tensorrt_library_dir}")
    endif()
endif()

set(NVLOG_LIB nvlog)
if (NOT BUILD_SHARED_LIBS)
    set(NVLOG_LIB nvlog_static)
endif()

# Link with cuda library for driver API
target_link_libraries(cuphy PUBLIC cuda CUDA::nvtx3 ${NVLOG_LIB} gsl-lite::gsl-lite yaml-cpp mathdx::cufftdx)
# ml_chest_adapter.cpp is always compiled into cuphy and uses dlopen/dlsym to
# load externally supplied runtimes. ACAR_ENABLE_ML_CHEST only controls whether the
# in-tree runtime is built; CMAKE_DL_LIBS supplies the platform loader library.
target_link_libraries(cuphy PRIVATE ${CMAKE_DL_LIBS})
target_link_libraries(cuphy PRIVATE NamedType::NamedType)
target_link_libraries(cuphy PUBLIC aerial_utils)
target_link_libraries(cuphy PUBLIC CUDA::cupti)
target_link_libraries(cuphy PUBLIC cuphy_ldpc)

# Header-only INTERFACE library for cuPHY
add_library(cuphy_h INTERFACE)
add_library(cuphy::cuphy_h ALIAS cuphy_h)

target_include_directories(cuphy_h INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

target_compile_features(cuphy_h INTERFACE cxx_std_20)

# ----------------------------------------------------------------------
# Stripped down cuphy_ldpc library
# ----------------------------------------------------------------------

add_library(cuphy_ldpc ${CUPHY_LDPC_SOURCES})
# Heavy target: ldpc2_bg_* tables + ldpc2_*.cu kernels are measured compile-memory heavy.  Pool-bounded.
cuphy_target_compile_pool(cuphy_ldpc "${ACAR_CUDA_POOL_NAME}")
target_compile_definitions(cuphy_ldpc PRIVATE CUPHY_CLMAD_BUILD_ENABLED=${CUPHY_CLMAD_BUILD_ENABLED})
if(CUPHY_LDPC_REVERSE_ROWS)
    target_compile_definitions(cuphy_ldpc PRIVATE CUPHY_LDPC_REVERSE_ROWS=1)
endif()
add_library(cuphy::cuphy_ldpc ALIAS cuphy_ldpc)

add_dependencies(cuphy_ldpc CRCLUTGEN)

target_include_directories(cuphy_ldpc
    PUBLIC
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../examples/common>
    PRIVATE
        ../../nvlog
        error_correction
        rate_matching
        dl_rate_matching
        descrambling
        crc
        "${CMAKE_CURRENT_BINARY_DIR}/LUTS"
)

target_link_libraries(cuphy_ldpc PUBLIC cuda CUDA::nvtx3 ${NVLOG_LIB} gsl-lite::gsl-lite)
target_link_libraries(cuphy_ldpc PUBLIC aerial_utils)

set_target_properties(cuphy_ldpc PROPERTIES
    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES $<TARGET_PROPERTY:cuphy_ldpc,INTERFACE_INCLUDE_DIRECTORIES>
)

target_compile_options(cuphy_ldpc PRIVATE
                       ${AERIAL_ARCH_TUNE_FLAGS}
                       $<$<COMPILE_LANGUAGE:CUDA>:${CUPHY_OPTS}>)

target_compile_definitions(cuphy_ldpc PRIVATE
    CUPHY_LDPC_SPLIT_DUMP_KERNELS=$<BOOL:${CUPHY_LDPC_SPLIT_DUMP_KERNELS}>)
