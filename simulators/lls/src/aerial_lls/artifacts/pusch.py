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

"""Compatibility facade for PUSCH artifact serialization."""

from pathlib import Path

from .pusch_cuphy import write_pusch_ue_cuphy, write_pusch_ue_cuphy_multi
from .pusch_fapi import write_pusch_fapi_core
from .pusch_gnb import write_pusch_gnb_core
from .pusch_multi import (
    write_pusch_fapi_core_multi,
    write_pusch_gnb_core_multi,
)
from .pusch_receiver_legacy import saveTV_polar_debug, saveTV_pusch_cuphy
from .pusch_schema import (
    _INVALID_FAPI_FIELDS as _INVALID_FAPI_FIELDS,
)
from .pusch_schema import (
    _INVALID_FAPI_OVERRIDES as _INVALID_FAPI_OVERRIDES,
)
from .pusch_schema import (
    _artifact_dmrs_positions as _artifact_dmrs_positions,
)
from .pusch_schema import (
    _artifact_num_prgs as _artifact_num_prgs,
)
from .pusch_schema import (
    _artifact_prg_size as _artifact_prg_size,
)
from .pusch_schema import (
    _bitmask as _bitmask,
)
from .pusch_schema import (
    _compound as _compound,
)
from .pusch_schema import (
    _is_early_harq as _is_early_harq,
)
from .pusch_schema import (
    _low_papr_parameters as _low_papr_parameters,
)
from .pusch_schema import (
    _lsb_bitmask as _lsb_bitmask,
)
from .pusch_schema import (
    _matlab_round as _matlab_round,
)
from .pusch_schema import (
    _packed_bits as _packed_bits,
)
from .pusch_schema import (
    _packed_uci_bits as _packed_uci_bits,
)
from .pusch_schema import (
    _padded_fapi_v3_csi2_fields as _padded_fapi_v3_csi2_fields,
)
from .pusch_schema import (
    _parameters as _parameters,
)
from .pusch_schema import (
    _quantize_post_eq_sinr as _quantize_post_eq_sinr,
)
from .pusch_schema import (
    _quantize_sinr as _quantize_sinr,
)
from .pusch_schema import (
    _quantize_sinr_ehq as _quantize_sinr_ehq,
)
from .pusch_schema import (
    _receiver_uci_output as _receiver_uci_output,
)
from .pusch_schema import (
    _reverse_axes as _reverse_axes,
)
from .pusch_schema import (
    _rx_measurements as _rx_measurements,
)
from .pusch_schema import (
    _static_chest_tables as _static_chest_tables,
)
from .pusch_schema import (
    _structured_complex as _structured_complex,
)
from .pusch_schema import (
    _structured_complex_fp16 as _structured_complex_fp16,
)
from .pusch_schema import (
    _structured_complex_fp64 as _structured_complex_fp64,
)
from .pusch_schema import (
    _uci_crc_from_status as _uci_crc_from_status,
)
from .pusch_schema import (
    _uci_detection_status as _uci_detection_status,
)
from .pusch_schema import (
    _write_carrier_channel_parameters as _write_carrier_channel_parameters,
)
from .pusch_schema import (
    _write_rkhs_tables as _write_rkhs_tables,
)
from .simulation import register_artifact_renderer

# Importing this facade installs the renderers used by lazy artifact dispatch.
register_artifact_renderer("pusch.receiver", saveTV_pusch_cuphy)
register_artifact_renderer("pusch.polar_debug", saveTV_polar_debug)


def compare_h5_exact(candidate: Path | str, reference: Path | str) -> dict[str, object]:
    """Compatibility entry point owned by :mod:`aerial_lls.validation`."""

    from aerial_lls.validation.h5_compare import compare_h5_exact as compare

    return compare(candidate, reference)


__all__ = [
    "compare_h5_exact",
    "write_pusch_fapi_core",
    "write_pusch_fapi_core_multi",
    "write_pusch_gnb_core",
    "write_pusch_gnb_core_multi",
    "write_pusch_ue_cuphy",
    "write_pusch_ue_cuphy_multi",
]
