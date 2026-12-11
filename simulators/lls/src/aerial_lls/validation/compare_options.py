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

"""Lightweight shared H5 comparison policies for regression validators."""

from __future__ import annotations

from .compare_h5 import CompareOptions

PUCCH_FAPI_INTEGER_ABSOLUTE_TOLERANCES = (
    # PUCCH SINR can straddle a 0.002 dB half-LSB boundary because MATLAB
    # and Python/GPU reductions differ below one micro-dB. Keep the allowance
    # confined to the final signed-int16 FAPI SNR report.
    (r"IND\d+\.SNR", 1),
)


PUCCH_COMPARE_OPTIONS = CompareOptions(
    rms_rtol=1e-4,
    integer_absolute_tolerances=PUCCH_FAPI_INTEGER_ABSOLUTE_TOLERANCES,
    # RSRP is serialized in dB. Near 0 dB, relative error is ill-conditioned.
    absolute_rms_tolerances=(
        (".RSRP", 1e-4),
        # The aggregate buffer is binary16-projected before float32 storage.
        ("pucchF234_refRsrpBuffer", 2e-4),
        # One microsecond unit here makes 1e-6 a one-picosecond absolute gate.
        (".taEstMicroSec", 1e-6),
        # These detector references are explicitly projected to binary16.
        ("f2FrontEndLLRs0", 0.25),
        ("pucchF234_refLLRbuffer", 0.25),
    )
    + CompareOptions().absolute_rms_tolerances,
)


def dlmix_compare_options(name: str) -> CompareOptions:
    return CompareOptions(
        rms_rtol=1e-4,
        matlab_hdf5_fp16_datasets=("DBT_real", "DBT_imag"),
        allow_bfw_compression_projection_equivalence="_BFW_gNB_CUPHY_" in name,
    )


def ulmix_compare_options(name: str, case_id: int) -> CompareOptions:
    defaults = CompareOptions()
    indexed_near_zero = tuple(
        item
        for index in range(64)
        for item in (
            (f"reference_cfoAngle{index}", 1e-10),
            (f"reference_cfoEstHz{index}", 3e-6),
            (f"reference_taEst{index}", 3e-10),
            (f"reference_taEstMicroSec{index}", 1e-8),
            (f"reference_taEstSec{index}", 1e-14),
        )
    )
    return CompareOptions(
        rms_rtol=1e-4,
        integer_absolute_tolerances=PUCCH_FAPI_INTEGER_ABSOLUTE_TOLERANCES,
        # Admit one packed rbSNR boundary in a 272-RB vector while rejecting
        # a second such boundary.
        numeric_integer_tolerances=(
            (r"IND\d+_rbSNR", 3.3e-4),
            (r"IND\d+\.sinrdB(?:_ehq)?", 1e-4),
            (r"IND\d+\.postEqSinrdB", 1e-4),
            # MATLAB and Python can land on adjacent integer report units
            # after the final PRACH power/timing rounding step.
            (r"IND\d+_PreamblePwr", 1.2e-5),
            (r"IND\d+\.TimingAdvanceNano", 1.8e-4),
        ),
        # Relative timing/CFO error is ill-conditioned around zero. These
        # absolute bounds remain far below one nanosecond.
        absolute_rms_tolerances=defaults.absolute_rms_tolerances
        + (
            ("reference_taEstMicroSecPerUe", 1e-8),
            ("reference_cfoAngle", 1e-10),
            ("reference_cfoEstHzPerUe", 3e-6),
            (".cfoEstHz", 3e-6),
            (".toEstMicroSec", 1e-8),
            # MATLAB and Python can land on adjacent integer nanosecond
            # reports after the final timing quantization.  Express this as
            # the actual one-report-unit boundary rather than a value-
            # dependent relative tolerance.
            (r"re:IND\d+\.TimingAdvanceNano", 1.0),
        )
        + indexed_near_zero,
        matlab_hdf5_fp16_datasets=("DBT_real", "DBT_imag"),
        # UCI de-segmentation LLRs are stored after FP16 projection.
        adjacent_fp16_dataset_patterns=(
            r"reference_(?:harq|csi1|csi2)LLRs\d+",
            # MATLAB and CUDA reduce the PUCCH DMRS energy in different
            # orders.  TC21854 straddles one binary16 RSSI boundary for one
            # UE while its detector input and every hard decision are exact.
            r"pucchF234_refRssiBuffer",
        ),
        numerically_real_complex_patterns=(r"reference_Ree\d+",),
        allow_srs_hest_projection_equivalence="_SRS_gNB_CUPHY_" in name,
        allow_bfw_compression_projection_equivalence="_BFW_gNB_CUPHY_" in name,
        # These are intentionally invalid negative TVs; both sides fail every
        # TB, so the hard decoder output has no payload contract.
        allow_failed_decode_output_variance=case_id in {606, 607},
    )
