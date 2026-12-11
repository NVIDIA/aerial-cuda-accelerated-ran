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

"""Line-by-line translation seed for ``nr_matlab/config/cfgSimCtrl.m``."""

from __future__ import annotations

from aerial_lls.interop.matlab.structure import struct


def cfgSimCtrl() -> struct:
    """Create the subset of ``SimCtrl`` needed by translated TV slices."""

    SimCtrl = struct()
    SimCtrl.relNum = 10000
    SimCtrl.N_UE = 1
    SimCtrl.N_frame = 1
    SimCtrl.N_slot_run = 1
    SimCtrl.timeDomainSim = 0
    SimCtrl.enableGnbRx = 0
    SimCtrl.enableCS = 0
    SimCtrl.prachFalseAlarmTest = 0

    SimCtrl.puschHARQ = struct()
    SimCtrl.puschHARQ.EnableAutoHARQ = 0
    SimCtrl.puschHARQ.MaxTransmissions = 1
    SimCtrl.puschHARQ.MinTransmissions = 1
    SimCtrl.puschHARQ.rvTable = [0, 2, 3, 1]
    SimCtrl.puschHARQ.MAX_gNB_HARQ_BUFFERS = 32

    SimCtrl.force_pucch_payload_as = "random"

    SimCtrl.plotFigure = struct()
    SimCtrl.plotFigure.tfGrid = 0
    SimCtrl.plotFigure.constellation = 0

    SimCtrl.printCheckDet = 0

    SimCtrl.bf = struct()
    SimCtrl.bf.N_SRS_CHEST_BUFF = 0

    SimCtrl.enable_codebook_BF = 1
    SimCtrl.enable_dynamic_BF = 0

    SimCtrl.genTV = struct()
    SimCtrl.genTV.enable = 0
    SimCtrl.genTV.enableUE = 0
    SimCtrl.genTV.tvDirName = "GPU_test_input"
    SimCtrl.genTV.genYamlCfg = 0
    SimCtrl.genTV.cuPHY = 1
    SimCtrl.genTV.FAPI = 1
    SimCtrl.genTV.launchPattern = 0
    SimCtrl.genTV.fhMsgMode = 0
    SimCtrl.genTV.FAPIyaml = 0
    SimCtrl.genTV.slotIdx = [0]
    SimCtrl.genTV.forceSlotIdxFlag = 0
    SimCtrl.genTV.bypassComp = 0
    SimCtrl.genTV.idx = 0
    SimCtrl.genTV.TVname = []
    SimCtrl.genTV.polDbg = 0
    SimCtrl.genTV.enable_logging_tx_Xtf = 0
    SimCtrl.genTV.enable_logging_carrier_and_channel_info = 0
    SimCtrl.genTV.enable_logging_dbg_pusch_chest = 1
    SimCtrl.genTV.add_LS_chEst = 0

    SimCtrl.oranComp = struct()
    SimCtrl.oranComp.iqWidth = [14, 9]
    SimCtrl.oranComp.Ref_c = [0, 0]
    SimCtrl.oranComp.FSOffset = [0, 0]
    SimCtrl.oranComp.Nre_max = 273 * 12
    SimCtrl.oranComp.max_amp_ul = 65504

    SimCtrl.oranFixedPoint = struct()
    SimCtrl.oranFixedPoint.iqWidth_UL = 16
    SimCtrl.oranFixedPoint.beta_UL = 2**11
    SimCtrl.oranFixedPoint.iqWidth_DL = 16
    SimCtrl.oranFixedPoint.beta_DL = 2**11

    SimCtrl.BFPforCuphy = 14
    SimCtrl.FixedPointforCuphy = 0

    SimCtrl.alg = struct()
    SimCtrl.alg.enableRssiMeas = 1
    SimCtrl.alg.enableSinrMeas = 1
    SimCtrl.alg.enableIrc = 1
    SimCtrl.alg.Rww_regularizer_val = 1e-8
    SimCtrl.alg.enable_nCov_shrinkage = 1
    SimCtrl.alg.nCov_shrinkage_method = 0
    SimCtrl.alg.pusch_sinr_selector = 1
    SimCtrl.alg.LDPC_maxItr = 10
    SimCtrl.alg.LDPC_enableEarlyTerm = 0
    SimCtrl.alg.LDPC_earlyTermAlg = "SAFEET"
    SimCtrl.alg.LDPC_earlyTerm_NBF_num_consecutive_itr = 2
    SimCtrl.alg.LDPC_earlyTerm_SAFEET_badItrThres = 2
    SimCtrl.alg.LDPC_flags = 2
    SimCtrl.alg.LDPC_DMI_method = "LUT_spef"
    SimCtrl.alg.LDPC_DMI_ML_model_path = ""
    SimCtrl.alg.LDPC_DMI_ML_confidence_thres = 0
    SimCtrl.alg.LDPC_DMI_LUT_SNRmargin_dB = 0
    SimCtrl.alg.LDPC_DMI_LUT_numItr_vec = [10, 7]
    SimCtrl.alg.LDPC_use_5Gtoolbox_flag = 0
    SimCtrl.alg.tdi1_alg = "linInterp"
    SimCtrl.alg.ChEst_use_vPRBs = 0
    SimCtrl.alg.enableEarlyHarq = 1
    SimCtrl.alg.lastEarlyHarqSymZeroIndexed = 3
    SimCtrl.alg.dft_s_ofdm_enable_bluestein_fft = 1
    SimCtrl.alg.dft_s_ofdm_bluestein_fft_size_lut_row1 = [5, 10, 21, 42, 85, 170, 270]
    SimCtrl.alg.dft_s_ofdm_bluestein_fft_size_lut_row2 = [
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
    ]
    SimCtrl.alg.ChEst_alg_selector = 1
    SimCtrl.alg.ChEst_MMSE_w_delay_and_spread_est_opt = 2
    SimCtrl.alg.ChEst_enable_update_W = 0
    SimCtrl.alg.ChEst_enable_quantize_delay_spread_est = 1
    SimCtrl.alg.ChEst_quantize_levels_delay_spread_est = [
        7.22e-8,
        1.4430000000000001e-7,
        2.887e-7,
        5.774e-7,
    ]
    SimCtrl.alg.pusch_equalizer_bias_corr_limit = 10
    SimCtrl.alg.srs_chEst_alg_selector = 0
    SimCtrl.alg.srs_chEst_toL2_normalization_algo_selector = 1
    SimCtrl.alg.srs_chEst_toL2_constant_scaler = 32768
    SimCtrl.alg.enableNoiseEstForZf = 1
    SimCtrl.alg.fakeSNRdBForZf = 36

    SimCtrl.delaySpread = 1e-6

    SimCtrl.fp16AlgoSel = 2
    SimCtrl.fp_flag_global = 0
    SimCtrl.fp_flag_pusch_chest = 0
    SimCtrl.fp_flag_pusch_equalizer = 0
    SimCtrl.fp_flag_pusch_demapper = 0
    SimCtrl.fp_flag_pusch_demapper_out_llr = 0
    SimCtrl.fp_flag_pusch_ldpc_decoder = 0

    SimCtrl.forceRxZero = 0
    SimCtrl.forceRxVal = 0
    SimCtrl.useCuphySoftDemapper = 2

    SimCtrl.alg.enableCfoEstimation = 1
    SimCtrl.alg.enableCfoCorrection = 1
    SimCtrl.alg.enableWeightedAverageCfo = 0
    SimCtrl.alg.enableToEstimation = 1
    SimCtrl.alg.enableToCorrection = 0
    SimCtrl.alg.enableDftSOfdm = 0
    SimCtrl.alg.TdiMode = 1
    SimCtrl.alg.TdiModePf3 = 1
    SimCtrl.alg.dtxModePf2 = 1
    SimCtrl.alg.dtxModePf3 = 1
    SimCtrl.alg.dtxModeUciOnPusch = 1
    SimCtrl.alg.useNrUCIDecode = 0
    SimCtrl.alg.listLength = 8
    SimCtrl.alg.enablePrcdBf = 0
    SimCtrl.alg.enable_get_genie_meas = 0
    SimCtrl.alg.enable_use_genie_nCov = 0
    SimCtrl.alg.genie_nCov_method = "genie_interfNoise_based"
    SimCtrl.alg.enable_sphere_decoder = 0
    SimCtrl.alg.enable_use_genie_channel_for_equalizer = 0
    SimCtrl.alg.enable_avg_nCov_prbs_fd = 0
    SimCtrl.alg.win_size_avg_nCov_prbs_fd = 3
    SimCtrl.alg.threshold_avg_nCov_prbs_fd_dB = 3
    SimCtrl.alg.enable_instant_equ_coef_cfo_corr = 1

    SimCtrl.checkSrsHestErr = 0
    SimCtrl.forceCsiPart2Length = 0

    SimCtrl.capSamp = struct()
    SimCtrl.capSamp.enable = 0
    SimCtrl.capSamp.fileName = []
    SimCtrl.capSamp.isComp = 0

    SimCtrl.ul_gain_calibration = 48.68

    SimCtrl.enableUeRx = 0
    SimCtrl.enableDlTxBf = 0
    SimCtrl.enableUlRxBf = 0
    SimCtrl.enableSrsState = 0
    SimCtrl.BfKnownChannel = 0
    SimCtrl.nSlotSrsUpdate = 1

    SimCtrl.results = []

    SimCtrl.N_Interfering_UE_UL = 0

    SimCtrl.batchsim = struct()
    SimCtrl.batchsim.save_results = 0
    SimCtrl.batchsim.save_results_short = 0
    SimCtrl.batchsim.save_results_LDPC = 0
    SimCtrl.batchsim.save_results_PUSCH_ChEst = 0

    SimCtrl.seed = 0

    SimCtrl.enable_get_genie_channel_matrix = 0
    SimCtrl.enable_freeze_tx_and_channel = 0
    SimCtrl.enable_freeze_tx = 0

    SimCtrl.ml = struct()
    SimCtrl.ml.enable = 0
    SimCtrl.ml.python_executable = (
        "/home/Aerial/python_env/anaconda3/envs/ENV5G_v3/bin/python"
    )
    SimCtrl.ml.python_ExecutionMode = "OutOfProcess"
    SimCtrl.ml.dataset = struct()
    SimCtrl.ml.dataset.enable_save_dataset = 0
    SimCtrl.ml.dataset.channel = "pusch"

    SimCtrl.oranCompressBetaForce = 0
    SimCtrl.enable_print_idxFrame = 0
    SimCtrl.enable_snapshot_gNB_UE_into_SimCtrl = 0

    SimCtrl.bfw = struct()
    SimCtrl.bfw.compressBitWidth = 9
    SimCtrl.bfw.beta = 2**14
    SimCtrl.bfw.enable_prg_chest = 0

    SimCtrl.subslot_proc_option = 0
    SimCtrl.normalize_pusch_tx_power_over_layers = 0

    SimCtrl.negTV = struct()
    SimCtrl.negTV.enable = 0
    SimCtrl.negTV.channel = []
    SimCtrl.negTV.pduFieldName = []
    SimCtrl.negTV.pduFieldValue = []

    SimCtrl.enable_UL_Rx_RF_impairments = 0
    SimCtrl.enable_DL_Tx_RF_impairments = 0
    SimCtrl.enable_EVM_calculation = 0
    SimCtrl.UL_Rx_power_scaling_dB = 0
    SimCtrl.enable_normalize_Xtf_perUeg = 0

    SimCtrl.enable_multi_csiP2_fapiv3 = 0
    SimCtrl.nCsi2Maps = 4
    SimCtrl.MAX_NUM_CSI1_PRM = 4
    SimCtrl.MAX_NUM_CSI2_MAPS = 4
    SimCtrl.MAX_NUM_CSI2_REPORTS = 16

    SimCtrl.csi2Maps_nPart1Prms = [1, 2, 1, 1]
    SimCtrl.csi2Maps_part1PrmSizes = [2, 0, 0, 0, 1, 2, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0]
    SimCtrl.csi2Maps_sumOfPrmSizes = [2, 3, 2, 2]
    SimCtrl.csi2Maps_bufferStartIdxs = [0, 4, 12, 16]
    SimCtrl.csi2Maps_buffer = [
        5,
        5,
        4,
        4,
        4,
        8,
        10,
        5,
        2,
        11,
        20,
        8,
        8,
        8,
        3,
        3,
        5,
        7,
        8,
        11,
    ]

    SimCtrl.enable_static_dynamic_beamforming = 0
    SimCtrl.num_static_beamIdx = 1024
    SimCtrl.num_TRX_beamforming = 64

    SimCtrl.alg.bfwPowerNormAlg_selector = 1
    SimCtrl.nPort_enable_csirs_compression = 33
    SimCtrl.UL_Rx_power_scaling_dB = 0
    SimCtrl.enable_normalize_Xtf_perUeg = 0

    SimCtrl.timeline = struct()
    SimCtrl.timeline.pusch_seg0_Tchan_start_offset = 1000
    SimCtrl.timeline.pusch_seg0_Tchan_duration = 4500
    SimCtrl.timeline.pusch_seg1_Tchan_start_offset = 1000
    SimCtrl.timeline.pusch_seg1_Tchan_duration = 2000

    SimCtrl.usePuschRxForPdsch = 0
    SimCtrl.enableUlDlCoSim = 0

    SimCtrl.UE = [
        struct(
            tx=struct(alloc=[]),
            rx=struct(alloc=[]),
        )
    ]
    return SimCtrl
