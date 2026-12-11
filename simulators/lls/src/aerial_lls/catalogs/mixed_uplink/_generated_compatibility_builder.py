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

"""Private MATLAB-compatible ULMIX pre-simulation builder.

Originally translated with SMOP; the historical live-builder generator was not
retained in this source tree. Maintain this Python compatibility engine as
described in ``docs/lls_complexity.md``, preserving MATLAB source mappings.
Final snapshots are validation oracles only.
"""

# Generated with SMOP  0.41
from dataclasses import dataclass

from aerial_lls.catalogs._diagnostics import _plot_mixed_time_frequency_grid
from aerial_lls.catalogs.mixed_uplink.live_support import (
    MAPS as MAPS,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    NA as NA,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    TABLES as TABLES,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    Any as Any,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    ConfigurationCaptured as ConfigurationCaptured,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    ContextVar as ContextVar,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    Mapping as Mapping,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    MatlabMap as MatlabMap,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    MatlabRngStream as MatlabRngStream,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    MatlabStruct as MatlabStruct,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    Path as Path,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    WriteYaml as WriteYaml,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    abs as abs,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    all as all,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    annotations as annotations,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    any as any,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    arange as arange,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    assert_ as assert_,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    bin2dec as bin2dec,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    builtins as builtins,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    ceil as ceil,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    cell as cell,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    cell2mat as cell2mat,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    cellarray as cellarray,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    cellfun as cellfun,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    cellstr as cellstr,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    cfgChan as cfgChan,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    cfgPrach as cfgPrach,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    cfgPucch as cfgPucch,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    cfgPusch as cfgPusch,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    cfgSrs as cfgSrs,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    char as char,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    checkDetError as checkDetError,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    clc as clc,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    concat as concat,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    containers as containers,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    contains as contains,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    convert_CSI2_prms_from_FAPI_02_to_04 as convert_CSI2_prms_from_FAPI_02_to_04,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    copy as copy,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    copyfile as copyfile,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    deal as deal,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    deepcopy as deepcopy,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    disp as disp,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    dot as dot,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    eig as eig,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    end as end,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    eps as eps,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    error as error,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    exist as exist,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    exp as exp,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    false as false,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    fflush as fflush,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    fft2 as fft2,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    filesep as filesep,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    find as find,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    findDmrsSymbPos as findDmrsSymbPos,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    fix as fix,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    flatten_cell as flatten_cell,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    floor as floor,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    fopen as fopen,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    fprintf as fprintf,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    fullfile as fullfile,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    function as function,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    gamma as gamma,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    inf as inf,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    initSysPar as initSysPar,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    int32 as int32,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    intersect as intersect,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    inv as inv,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    isa as isa,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    iscell as iscell,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    iscellstr as iscellstr,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    ischar as ischar,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    isempty as isempty,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    isequal as isequal,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    isfield as isfield,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    ismatrix as ismatrix,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    ismember as ismember,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    isnumeric as isnumeric,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    isreal as isreal,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    isscalar as isscalar,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    isvector as isvector,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    isvector_or_scalar as isvector_or_scalar,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    length as length,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    load as load,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    log as log,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    log10 as log10,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    logical_and as logical_and,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    logical_not as logical_not,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    logical_or as logical_or,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    lru_cache as lru_cache,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    matlabarray as matlabarray,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    max as max,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    min as min,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    mkdir as mkdir,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    mod as mod,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    multiply as multiply,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    ndims as ndims,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    normalize_ulmix_syspar as normalize_ulmix_syspar,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    np as np,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    nrSimulator as nrSimulator,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    num2str as num2str,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    numel as numel,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    numpy as numpy,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    ones as ones,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    os as os,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    perf_pattern_tv_table as perf_pattern_tv_table,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    perfPatternTvYaml as perfPatternTvYaml,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    print_usage as print_usage,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    prod as prod,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    qr as qr,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    rand as rand,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    randn as randn,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    ravel as ravel,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    rbgIdx2rbMap as rbgIdx2rbMap,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    repelem as repelem,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    repmat as repmat,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    reset_cfg_case as reset_cfg_case,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    reshape as reshape,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    rng as rng,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    roots as roots,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    round as round,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    rows as rows,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    schur as schur,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    select_cfg_case as select_cfg_case,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    set_launch_output_dir as set_launch_output_dir,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    setdiff as setdiff,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    setfield as setfield,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    shared as shared,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    shutil as shutil,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    size as size,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    size_equal as size_equal,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    smop_value as smop_value,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    sort as sort,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    sprintf as sprintf,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    sqrt as sqrt,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    stderr as stderr,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    stdin as stdin,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    stdout as stdout,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    strcat as strcat,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    strcmp as strcmp,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    string as string,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    strread as strread,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    strrep as strrep,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    struct as struct,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    sum as sum,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    sys as sys,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    take_captured_syspar as take_captured_syspar,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    tic as tic,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    time as time,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    toc as toc,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    toupper as toupper,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    true as true,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    ulmixTable as ulmixTable,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    unique as unique,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    unittest as unittest,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    updateAlgFlag as updateAlgFlag,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    version as version,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    warning as warning,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    warnings as warnings,
)
from aerial_lls.catalogs.mixed_uplink.live_support import (
    zeros as zeros,
)

#

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


_ULMIX_CARRIER_CELL_ID_OFFSETS = (
    (522, 537, 4),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:350
    (540, 555, 4),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:352
    (556, 571, 4),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:354
    (572, 603, 8),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:356
    (604, 635, 8),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:358
    (636, 667, 8),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:360
    (668, 699, 8),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:362
    (700, 763, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:364
    (828, 891, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:366
    (892, 955, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:368
    (1000, 1063, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:370
    (1064, 1127, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:372
    (1128, 1159, 8),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:374
    (1160, 1223, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:376
    (1224, 1287, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:378
    (1288, 1351, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:380
    (1352, 1383, 8),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:382
    (1384, 1415, 8),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:384
    (1416, 1479, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:386
    (1480, 1511, 8),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:388
    (1512, 1575, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:390
    (1584, 1631, 12),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:392
    (1632, 1695, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:394
    (1696, 1743, 12),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:396
    (1744, 1791, 12),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:398
    (1792, 1839, 12),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:400
    (1840, 1903, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:402
    (1904, 1967, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:404
    (1968, 2015, 12),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:406
    (2016, 2079, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:408
    (2080, 2143, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:410
    (2144, 2223, 20),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:412
    (2224, 2287, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:414
    (2416, 2495, 20),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:416
    (2304, 2351, 12),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:418
    (2352, 2415, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:420
    (2496, 2559, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:422
    (2560, 2639, 20),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:424
    (2896, 2959, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:426
    (2960, 3039, 20),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:428
    (2640, 2687, 12),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:430
    (2688, 2735, 12),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:432
    (2736, 2799, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:434
    (2800, 2863, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:436
    (2864, 2895, 8),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:438
    (3040, 3119, 20),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:440
    (3200, 3279, 20),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:442
    (3280, 3359, 20),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:444
    (3360, 3439, 20),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:446
    (3520, 3599, 20),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:448
    (3760, 3839, 20),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:450
    (4220, 4299, 20),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:452
)


def _apply_ulmix_carrier_cell_id_offset(SysPar, caseNum, CFG_Cell, idxCfg) -> None:
    """Apply the first authored case-range carrier cell id offset."""
    for first_case, last_case, period in _ULMIX_CARRIER_CELL_ID_OFFSETS:
        if ismember(caseNum, concat([arange(first_case, last_case)])):
            SysPar.carrier.N_ID_CELL = copy(
                CFG_Cell[idxCfg, 3] + mod(caseNum - first_case, period)
            )
            return


_ULMIX_PUSCH_RNTI_OFFSETS = (
    (604, 635, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:966
    (636, 667, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:968
    (668, 699, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:970
    (700, 763, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:972
    (764, 827, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:974
    (828, 891, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:976
    (892, 955, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:978
    (1000, 1063, 1),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:980
    (1064, 1127, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:982
    (1128, 1159, 16),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:984
    (1160, 1223, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:986
    (1224, 1287, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:988
    (1288, 1351, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:990
    (1352, 1383, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:992
    (1384, 1415, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:994
    (1416, 1479, 1),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:996
    (1480, 1511, 1),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:998
    (1512, 1575, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1000
    (1584, 1631, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1002
    (1632, 1695, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1004
    (1696, 1743, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1006
    (1744, 1791, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1008
    (1792, 1839, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1010
    (1840, 1903, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1012
    (1904, 1967, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1014
    (1968, 2015, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1016
    (2016, 2079, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1018
    (2080, 2143, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1020
    (2144, 2223, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1022
    (2224, 2287, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1024
    (2416, 2495, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1026
    (2304, 2351, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1028
    (2352, 2415, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1030
    (2496, 2559, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1032
    (2560, 2639, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1034
    (2896, 2959, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1036
    (2960, 3039, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1038
    (2640, 2687, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1040
    (2688, 2735, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1042
    (2736, 2799, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1044
    (2800, 2863, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1046
    (2864, 2895, 8),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1048
    (3040, 3119, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1050
    (3200, 3279, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1052
    (3280, 3359, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1054
    (3360, 3439, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1056
    (3520, 3599, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1058
    (3760, 3839, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1060
    (4220, 4299, 6),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1062
)


def _apply_ulmix_pusch_rnti_offset(SysPar, idx, caseNum, CFG_PUSCH, idxCfg) -> None:
    """Apply the first authored case-range pusch rnti offset."""
    for first_case, last_case, stride in _ULMIX_PUSCH_RNTI_OFFSETS:
        if ismember(caseNum, concat([arange(first_case, last_case)])):
            SysPar.pusch[idx].RNTI = copy(
                CFG_PUSCH[idxCfg, 12] + dot(stride, caseNum - first_case)
            )
            return


_ULMIX_PUCCH_RNTI_OFFSETS = (
    (522, 537, 16, 522),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:705
    (540, 555, 16, 540),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:707
    (556, 571, 16, 556),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:709
    (572, 603, 16, 572),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:711
    (604, 635, 16, 604),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:713
    (636, 667, 16, 636),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:715
    (668, 699, 24, 668),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:717
    (700, 763, 24, 700),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:719
    (764, 827, 24, 764),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:721
    (828, 891, 24, 828),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:723
    (892, 955, 24, 892),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:725
    (1064, 1127, 24, 1064),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:727
    (1128, 1159, 16, 1128),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:729
    (1160, 1223, 24, 1160),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:731
    (1224, 1287, 24, 1224),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:733
    (1288, 1351, 24, 1288),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:735
    (1352, 1383, 24, 1288),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:737
    (1384, 1415, 24, 1384),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:739
    (1416, 1479, 24, 1416),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:741
    (1480, 1511, 24, 1480),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:743
    (1512, 1575, 24, 1512),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:745
    (1584, 1631, 24, 1584),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:747
    (1632, 1695, 24, 1632),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:749
    (1696, 1743, 24, 1696),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:751
    (1744, 1791, 24, 1744),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:753
    (1792, 1839, 24, 1792),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:755
    (1840, 1903, 24, 1840),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:757
    (1904, 1967, 24, 1904),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:759
    (1968, 2015, 24, 1968),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:761
    (2016, 2079, 24, 2016),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:763
    (2080, 2143, 24, 2080),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:765
    (2144, 2223, 24, 2144),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:767
    (2224, 2287, 24, 2224),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:769
    (2416, 2495, 24, 2416),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:771
    (2304, 2351, 24, 2304),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:773
    (2352, 2415, 12, 2352),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:775
    (2496, 2559, 24, 2496),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:777
    (2560, 2639, 24, 2560),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:779
    (2896, 2959, 24, 2896),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:781
    (2960, 3039, 24, 2960),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:783
    (2640, 2687, 24, 2640),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:785
    (2688, 2735, 24, 2688),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:787
    (2736, 2799, 24, 2736),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:789
    (2800, 2863, 24, 2800),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:791
    (2864, 2895, 24, 2864),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:793
    (3040, 3119, 24, 3040),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:795
    (3200, 3279, 24, 3200),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:797
    (3280, 3359, 24, 3280),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:799
    (3360, 3439, 24, 3360),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:801
    (3520, 3599, 24, 3520),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:803
    (3760, 3839, 24, 3760),  # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:805
)


def _apply_ulmix_pucch_rnti_offset(pucchTemp, idxUe, caseNum) -> None:
    """Apply the first authored PUCCH RNTI range or special-case offset."""
    for first_case, last_case, stride, offset_origin in _ULMIX_PUCCH_RNTI_OFFSETS:
        if ismember(caseNum, concat([arange(first_case, last_case)])):
            pucchTemp.RNTI = copy(idxUe - 1 + dot(stride, caseNum - offset_origin))
            return
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:807-813
    if ismember(caseNum, concat([3925])):
        pucchTemp.RNTI = copy(idxUe - 1 + 20001)
    elif ismember(caseNum, concat([arange(3926, 3927)])):
        pucchTemp.RNTI = copy(idxUe - 1 + dot(24, caseNum - 3926 + 1))
    elif ismember(caseNum, concat([arange(3928, 3941)])):
        pucchTemp.RNTI = copy(idxUe - 1 + dot(24, mod(caseNum - 3928, 3)))
    elif ismember(caseNum, concat([arange(4220, 4299)])):
        pucchTemp.RNTI = copy(idxUe - 1 + dot(24, caseNum - 4220))


def _seed_ulmix_case_rng(caseNum) -> None:
    """Seed the existing Threefry stream using the authored case-specific rules."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:275-275
    if caseNum == 710:
        rng(0, "threefry")
    elif caseNum == 602:
        rng(1, "threefry")
    elif caseNum == 883:
        rng(2, "threefry")
    elif ismember(caseNum, concat([834, 854])):
        rng(100, "threefry")
    elif caseNum == 840:
        rng(200, "threefry")
    elif caseNum == 859:
        rng(300, "threefry")
    elif caseNum == 1064:
        rng(400, "threefry")
    elif caseNum == 1100:
        rng(500, "threefry")
    elif ismember(
        caseNum,
        concat(
            [
                1128,
                2107,
                2451,
                2453,
                2487,
                2519,
                2524,
                2525,
                3589,
                3630,
                4254,
                4358,
                5397,
            ]
        ),
    ):
        rng(600, "threefry")
    elif ismember(
        caseNum,
        concat(
            [
                1198,
                1221,
                1223,
                1300,
                1341,
                1359,
                1392,
                1810,
                2116,
                2462,
                2571,
                2237,
                2446,
                2217,
                2474,
                2453,
                2885,
                3307,
                3413,
                4316,
                4342,
                4382,
                4242,
                4573,
                5225,
                5534,
                5794,
                5812,
                6140,
                8621,
                8793,
                21845,
            ]
        ),
    ):
        rng(caseNum + 100, "threefry")
    else:
        rng(caseNum, "threefry")


def _configure_ulmix_tv_output(
    genTV, caseNum, TcFapiOnly, SysPar, slotIdx, disabled_TC, nCuphyTV, nFapiTV
):
    """Configure TV emission fields and preserve the existing output counters."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:280-300
    if genTV:
        if ismember(caseNum, TcFapiOnly):
            SysPar.SimCtrl.genTV.cuPHY = copy(0)
        else:
            SysPar.SimCtrl.genTV.cuPHY = copy(1)
            nCuphyTV = nCuphyTV + 1
        SysPar.SimCtrl.genTV.FAPI = copy(1)
        nFapiTV = nFapiTV + 1
        SysPar.SimCtrl.genTV.enable = copy(1)
        SysPar.SimCtrl.genTV.slotIdx = copy(slotIdx)
        SysPar.SimCtrl.genTV.forceSlotIdxFlag = copy(1)
        SysPar.SimCtrl.genTV.genYamlCfg = copy(0)
        if caseNum < 1000:
            SysPar.SimCtrl.genTV.TVname = copy(sprintf("TVnr_%04d", caseNum))
        else:
            SysPar.SimCtrl.genTV.TVname = copy(sprintf("TVnr_ULMIX_%04d", caseNum))
        if ismember(caseNum, disabled_TC):
            if caseNum < 1000:
                SysPar.SimCtrl.genTV.TVname = copy(
                    sprintf("disabled_TVnr_%04d", caseNum)
                )
            else:
                SysPar.SimCtrl.genTV.TVname = copy(
                    sprintf("disabled_TVnr_ULMIX_%04d", caseNum)
                )
    return (nCuphyTV, nFapiTV)


def _configure_ulmix_negative_pdu_fields(caseNum, SysPar) -> None:
    """Apply authored invalid PUSCH and PRACH control fields for negative cases."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:308-327
    if caseNum == 609:
        SysPar.SimCtrl.negTV.enable = copy(1)
        SysPar.SimCtrl.negTV.channel = copy(
            concat([SysPar.SimCtrl.negTV.channel, cellarray(["PUSCH"])])
        )
        SysPar.SimCtrl.negTV.pduFieldName = copy(
            cellarray(["csiPart1BitLength", "rank"])
        )
        SysPar.SimCtrl.negTV.pduFieldValue = copy(cellarray([33, 1]))
    if caseNum == 611:
        SysPar.SimCtrl.negTV.enable = copy(1)
        SysPar.SimCtrl.negTV.channel = copy(
            concat([SysPar.SimCtrl.negTV.channel, cellarray(["PUSCH"])])
        )
        SysPar.SimCtrl.negTV.pduFieldName = copy(
            cellarray(["csiPart1BitLength", "rank"])
        )
        SysPar.SimCtrl.negTV.pduFieldValue = copy(cellarray([6, 1]))
    if caseNum == 3840 or caseNum == 6996:
        SysPar.SimCtrl.negTV.enable = copy(1)
        SysPar.SimCtrl.negTV.channel = copy(
            concat([SysPar.SimCtrl.negTV.channel, cellarray(["PRACH"])])
        )
        SysPar.SimCtrl.negTV.roConfigFieldName = copy(cellarray(["prachZeroCorrConf"]))
        SysPar.SimCtrl.negTV.roConfigFieldValue = copy(cellarray([16]))


def _configure_ulmix_subslot_algorithm(algSel, SysPar) -> None:
    """Apply the existing PUSCH subslot receiver algorithm controls."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:334-338
    if isfield(algSel, "pusch"):
        if isfield(algSel.pusch, "enable_sub_slot_proc"):
            if algSel.pusch.enable_sub_slot_proc == 1:
                SysPar.SimCtrl.subslot_proc_option = copy(2)
                SysPar.SimCtrl.alg.enable_avg_nCov_prbs_fd = copy(1)
                SysPar.SimCtrl.alg.win_size_avg_nCov_prbs_fd = copy(3)
                SysPar.SimCtrl.alg.threshold_avg_nCov_prbs_fd_dB = copy(3)
                SysPar.SimCtrl.alg.enable_instant_equ_coef_cfo_corr = copy(1)


def _configure_ulmix_carrier_identity(
    SysPar, CFG_Cell, idxCfg, caseNum, MIMO_64TR_TC, CellIdxInPatternMap, negative_TC
) -> None:
    """Apply ordered carrier identity offsets and overrides after the base carrier fields."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:348-488
    SysPar.carrier.N_ID_CELL = copy(CFG_Cell[idxCfg, 3])
    _apply_ulmix_carrier_cell_id_offset(
        SysPar=SysPar, caseNum=caseNum, CFG_Cell=CFG_Cell, idxCfg=idxCfg
    )
    if caseNum == 520:
        SysPar.carrier.N_ID_CELL = copy(41)
    elif caseNum == 521:
        SysPar.carrier.N_ID_CELL = copy(42)
    elif caseNum == 522:
        SysPar.carrier.N_ID_CELL = copy(43)
    elif ismember(caseNum, concat([530, 531, 532, 533, 534, 535])):
        SysPar.carrier.N_ID_CELL = copy(41)
    if ismember(caseNum, concat([arange(550, 589), MIMO_64TR_TC])) and logical_not(
        CellIdxInPatternMap.isKey(caseNum)
    ):
        SysPar.carrier.N_ID_CELL = copy(41)
    if ismember(caseNum, concat([arange(21003, 21195)])):
        SysPar.carrier.N_ID_CELL = copy(41 + floor((caseNum - 21000) / 40))
    if ismember(caseNum, concat([arange(21203, 21415)])):
        SysPar.carrier.N_ID_CELL = copy(41 + floor((caseNum - 21200) / 20))
    if ismember(caseNum, concat([arange(21423, 21475)])):
        SysPar.carrier.N_ID_CELL = copy(41 + floor((caseNum - 21420) / 20))
    if ismember(caseNum, negative_TC):
        SysPar.carrier.N_ID_CELL = copy(CFG_Cell[idxCfg, 3])
    if CellIdxInPatternMap.isKey(caseNum):
        SysPar.carrier.N_ID_CELL = copy(
            CFG_Cell[idxCfg, 3] + CellIdxInPatternMap(caseNum)
        )


def _configure_ulmix_carrier_ports(
    SysPar, CFG_Cell, idxCfg, DuplexModeMap, caseNum
) -> None:
    """Configure authored carrier antennas, duplex and static/dynamic beamforming ports."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:491-507
    SysPar.carrier.Nant_gNB = copy(CFG_Cell[idxCfg, 4])
    SysPar.carrier.Nant_UE = copy(CFG_Cell[idxCfg, 5])
    if DuplexModeMap.isKey(caseNum):
        SysPar.carrier.duplex = copy(DuplexModeMap(caseNum))
        SysPar.prach[1].configurationIndex = copy(19)
    if idxCfg == 8:
        SysPar.SimCtrl.enable_dynamic_BF = copy(1)
        SysPar.carrier.N_FhPort_DL = copy(8)
        SysPar.carrier.N_FhPort_UL = copy(4)
        SysPar.carrier.Nant_gNB_srs = copy(32)
    if ismember(caseNum, 3925):
        SysPar.carrier.SFN_start = copy(964)
    if ismember(idxCfg, concat([11, 12, 13, 14, 15])):
        SysPar.SimCtrl.enable_static_dynamic_beamforming = copy(1)
        SysPar.carrier.N_FhPort_UL = copy(4)
        SysPar.carrier.Nant_gNB_srs = copy(64)


def _configure_ulmix_prach_allocations(VARY_PRB_NUM, cfg, CFG_PRACH, SysPar, caseNum):
    """Populate PRACH allocations from their own selected rows."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:513-540
    for idx in arange(1, length(cfg)).reshape(-1):
        idxCfg = find(
            cellfun(lambda x=None: isequal(x, cfg[idx]), CFG_PRACH(arange(), 1))
        )
        SysPar.prach[idx] = cfgPrach()
        SysPar.carrier.duplex = copy(CFG_PRACH[idxCfg, 2])
        SysPar.carrier.mu = copy(CFG_PRACH[idxCfg, 3])
        SysPar.prach[idx].configurationIndex = copy(CFG_PRACH[idxCfg, 4])
        SysPar.prach[idx].restrictedSet = copy(CFG_PRACH[idxCfg, 5])
        SysPar.prach[idx].rootSequenceIndex = copy(CFG_PRACH[idxCfg, 6])
        SysPar.prach[idx].zeroCorrelationZone = copy(CFG_PRACH[idxCfg, 7])
        SysPar.prach[idx].prmbIdx = copy(CFG_PRACH[idxCfg, 8])
        SysPar.prach[idx].n_RA_start = copy(CFG_PRACH[idxCfg, 9])
        if VARY_PRB_NUM > 0:
            if ismember(
                caseNum,
                concat(
                    [
                        arange(1856, 1871),
                        arange(2032, 2047),
                        arange(2256, 2271),
                        arange(3104, 3119),
                    ]
                ),
            ):
                PRB_num_w_prach = min(VARY_PRB_NUM, floor((273 - 48 - 1) / 6))
                prach_start_PRB_idx = 1 + dot(PRB_num_w_prach, 6)
                SysPar.prach[idx].n_RA_start = copy(
                    dot(idx - 1, 12) + prach_start_PRB_idx
                )
            elif ismember(
                caseNum,
                concat([arange(2064, 2079), arange(2288, 2303), arange(3136, 3151)]),
            ):
                PRB_num_w_prach = min(VARY_PRB_NUM, floor((273 - 36 - 1) / 6))
                prach_start_PRB_idx = 1 + dot(PRB_num_w_prach, 6)
                SysPar.prach[idx].n_RA_start = copy(
                    dot(idx - 1, 12) + prach_start_PRB_idx
                )
        SysPar.prach[idx].allSubframes = copy(1)
        SysPar.prach[idx].idxUE = copy(idx - 1)
        SysPar.prach[1].msg1_FDM = copy(length(cfg))
        SysPar.SimCtrl.timeDomainSim = copy(1)


def _configure_ulmix_prach_ue_dependencies(caseNum, SysPar) -> None:
    """Apply authored PRACH-to-UE dependencies for HARQ and 64TR cases."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:545-564
    if caseNum == 555:
        SysPar.prach[1].idxUE = copy(concat([0, 1]))
        SysPar.prach[2].idxUE = copy(concat([2, 3]))
        SysPar.prach[3].idxUE = copy(concat([4]))
        SysPar.prach[4].idxUE = copy(concat([5]))
    elif caseNum == 575:
        SysPar.prach[1].idxUE = copy(concat([0, 1]))
        SysPar.prach[2].idxUE = copy(concat([2, 3]))
        SysPar.prach[3].idxUE = copy(concat([4, 5]))
    elif ismember(caseNum, concat([590])):
        SysPar.prach[1].idxUE = copy(concat([0, 1]))
        SysPar.prach[2].idxUE = copy(concat([2, 3]))
        SysPar.prach[3].idxUE = copy(concat([4]))
        SysPar.prach[4].idxUE = copy(concat([5]))
    elif ismember(caseNum, concat([705, 725, 745, 785])):
        SysPar.prach[1].idxUE = copy(concat([0]))
        SysPar.prach[2].idxUE = copy(concat([1]))
        SysPar.prach[3].idxUE = copy(concat([2]))
        SysPar.prach[4].idxUE = copy(concat([3]))
    elif ismember(caseNum, concat([825, 835, 845, 855])):
        SysPar.prach[1].idxUE = copy(concat([0]))


def _configure_ulmix_prach_static_beams(
    PrachBeamIdxMap, caseNum, SysPar, MIMO_64TR_TC, beamIdx_prach_static, CFG, idxSet
) -> None:
    """Apply default, mapped and special PRACH static beam assignments in order."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:572-603
    if logical_not(PrachBeamIdxMap.isKey(caseNum)):
        for idxUe in arange(1, length(SysPar.prach)).reshape(-1):
            digBFInterfaces = SysPar.carrier.N_FhPort_UL
            SysPar.prach[idxUe].digBFInterfaces = copy(digBFInterfaces)
            SysPar.prach[idxUe].beamIdx = copy(concat([arange(1, digBFInterfaces)]))
    if ismember(caseNum, concat([MIMO_64TR_TC])) or PrachBeamIdxMap.isKey(caseNum):
        beamIdx_static_offset = beamIdx_prach_static(1)
        for idxUe in arange(1, length(SysPar.prach)).reshape(-1):
            if PrachBeamIdxMap.isKey(caseNum):
                digBFInterfaces = length(PrachBeamIdxMap(caseNum))
                SysPar.prach[idxUe].digBFInterfaces = copy(digBFInterfaces)
                SysPar.prach[idxUe].beamIdx = copy(
                    beamIdx_static_offset
                    + PrachBeamIdxMap(caseNum)
                    + dot(idxUe, digBFInterfaces)
                )
            else:
                if ismember(caseNum, concat([arange(820, 879), arange(21480, 21925)])):
                    digBFInterfaces = 2
                else:
                    digBFInterfaces = 4
                SysPar.prach[idxUe].digBFInterfaces = copy(digBFInterfaces)
                SysPar.prach[idxUe].beamIdx = copy(
                    beamIdx_static_offset + concat([arange(1, digBFInterfaces)])
                )
                beamIdx_static_offset = beamIdx_static_offset + digBFInterfaces
    prach_cfg_idx = CFG[idxSet, 4]
    if all(ismember(cell2mat(prach_cfg_idx), concat([65, 66, 67, 68]))):
        for idxUe in arange(1, length(SysPar.prach)).reshape(-1):
            digBFInterfaces = 4
            SysPar.prach[idxUe].digBFInterfaces = copy(digBFInterfaces)
            SysPar.prach[idxUe].beamIdx = copy(
                beamIdx_prach_static(1)
                + dot(PrachBeamIdxMap(caseNum) + idxUe - 1, digBFInterfaces)
                + concat([arange(1, digBFInterfaces)])
            )


def _configure_ulmix_negative_channel_snr(caseNum, SysPar) -> None:
    """Retain negative-TV channel SNR and enable-mode overrides."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1806-1812
    if ismember(caseNum, concat([605, 606, 607, 608, 610])):
        SysPar.SimCtrl.negTV.enable = copy(4)
        for idx in arange(1, SysPar.SimCtrl.N_UE).reshape(-1):
            SysPar.Chan[idx].SNR = copy(10)
        if caseNum == 605:
            SysPar.SimCtrl.negTV.enable = copy(6)


def _write_ulmix_system_yaml(SysPar, caseNum) -> None:
    """Write the enabled final ULMIX system configuration using the authored filename."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1819-1826
    if SysPar.SimCtrl.genTV.genYamlCfg:
        if caseNum < 1000:
            fileName = sprintf("Cfg_%04d.yaml", caseNum)
        else:
            fileName = sprintf("Cfg_ULMIX_%04d.yaml", caseNum)
        WriteYaml(fileName, SysPar)


def _print_ulmix_negative_tv_fields(SimCtrl) -> None:
    """Print the enabled negative-TV control fields in their existing order."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1844-1845
    if SimCtrl.negTV.enable:
        fprintf("  Negative TV enabled")
        if SimCtrl.negTV.enable == 1 and isfield(SimCtrl.negTV, "pduFieldName"):
            pduFieldName = SimCtrl.negTV.pduFieldName
            pduFieldValue = SimCtrl.negTV.pduFieldValue
            fprintf("  Invalid params: ")
            for pduFieldIdx in arange(1, length(pduFieldName)).reshape(-1):
                fprintf(
                    " %s:%4d\t", pduFieldName[pduFieldIdx], pduFieldValue[pduFieldIdx]
                )


def _configure_ulmix_pusch_resource_blocks(
    VARY_PRB_NUM, SysPar, idx, CFG_PUSCH, idxCfg, caseNum
) -> None:
    """Configure PUSCH PRB placement and PRG widths with the authored variable-bandwidth limits."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:925-947
    SysPar.pusch[idx].rbStart = copy(CFG_PUSCH[idxCfg, 5])
    SysPar.pusch[idx].rbSize = copy(CFG_PUSCH[idxCfg, 6])
    if SysPar.SimCtrl.enable_static_dynamic_beamforming == 1:
        SysPar.pusch[idx].prgSize = copy(2)
        SysPar.pusch[idx].numPRGs = copy(
            ceil(SysPar.pusch[idx].rbSize / SysPar.pusch[idx].prgSize)
        )
    if ismember(CFG_PUSCH[idxCfg, 1], concat([arange(2257, 2344)])):
        SysPar.pusch[idx].prgSize = copy(16)
        SysPar.pusch[idx].numPRGs = copy(
            ceil(SysPar.pusch[idx].rbSize / SysPar.pusch[idx].prgSize)
        )
    if VARY_PRB_NUM > 0:
        if ismember(
            caseNum,
            concat(
                [
                    arange(1840, 1855),
                    arange(1872, 1903),
                    arange(2016, 2031),
                    arange(2048, 2063),
                    arange(2240, 2255),
                    arange(2272, 2287),
                    arange(3088, 3103),
                    arange(3600, 3639),
                    arange(3680, 3719),
                ]
            ),
        ):
            PRB_num_noPrach = min(VARY_PRB_NUM, floor((273 - 1) / 6))
            SysPar.pusch[idx].rbStart = copy(1 + dot(idx - 1, PRB_num_noPrach))
            SysPar.pusch[idx].rbSize = copy(PRB_num_noPrach)
        elif ismember(
            caseNum,
            concat(
                [
                    arange(1856, 1871),
                    arange(2032, 2047),
                    arange(2256, 2271),
                    arange(3104, 3119),
                ]
            ),
        ):
            PRB_num_w_prach = min(VARY_PRB_NUM, floor((273 - 48 - 1) / 6))
            SysPar.pusch[idx].rbStart = copy(1 + dot(idx - 1, PRB_num_w_prach))
            SysPar.pusch[idx].rbSize = copy(PRB_num_w_prach)
        elif ismember(
            caseNum,
            concat([arange(2064, 2079), arange(2288, 2303), arange(3136, 3151)]),
        ):
            PRB_num_w_prach = min(VARY_PRB_NUM, floor((273 - 36 - 1) / 6))
            SysPar.pusch[idx].rbStart = copy(1 + dot(idx - 1, PRB_num_w_prach))
            SysPar.pusch[idx].rbSize = copy(PRB_num_w_prach)


def _configure_ulmix_pusch_rnti(
    SysPar, idx, CFG_PUSCH, idxCfg, caseNum, CellIdxInPatternMap, puschDynamicBfMap
) -> None:
    """Apply the base PUSCH RNTI and ordered range or cell-map overrides."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:955-1076
    SysPar.pusch[idx].RNTI = copy(CFG_PUSCH[idxCfg, 12])
    if ismember(caseNum, concat([arange(508, 519)])):
        SysPar.pusch[idx].RNTI = copy(CFG_PUSCH[idxCfg, 12] + dot(1, caseNum - 508))
    if ismember(caseNum, concat([arange(536, 547)])):
        SysPar.pusch[idx].RNTI = copy(CFG_PUSCH[idxCfg, 12] + dot(4, caseNum - 536))
    _apply_ulmix_pusch_rnti_offset(
        SysPar=SysPar, idx=idx, caseNum=caseNum, CFG_PUSCH=CFG_PUSCH, idxCfg=idxCfg
    )
    if ismember(caseNum, concat([arange(619, 630)])):
        SysPar.pusch[idx].RNTI = copy(CFG_PUSCH[idxCfg, 12] + dot(2, caseNum - 619))
    if CellIdxInPatternMap.isKey(caseNum):
        if puschDynamicBfMap.isKey(caseNum) and puschDynamicBfMap(caseNum) == 1:
            SysPar.pusch[idx].RNTI = copy(CFG_PUSCH[idxCfg, 12])
        else:
            SysPar.pusch[idx].RNTI = copy(
                CFG_PUSCH[idxCfg, 12] + dot(16, CellIdxInPatternMap(caseNum))
            )


def _configure_ulmix_pusch_dmrs(SysPar, idx, CFG_PUSCH, idxCfg, caseNum) -> None:
    """Configure PUSCH DMRS symbols, scrambling, ports and dependent estimator controls."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1089-1111
    sym0 = SysPar.pusch[idx].StartSymbolIndex
    nSym = SysPar.pusch[idx].NrOfSymbols
    dmrs0 = CFG_PUSCH[idxCfg, 15]
    SysPar.carrier.dmrsTypeAPos = copy(dmrs0)
    maxLen = CFG_PUSCH[idxCfg, 16]
    addPos = CFG_PUSCH[idxCfg, 17]
    if addPos == 0 or SysPar.pusch[idx].nrOfLayers > 4:
        SysPar.SimCtrl.alg.TdiMode = copy(0)
        SysPar.SimCtrl.alg.enableCfoEstimation = copy(0)
        SysPar.SimCtrl.alg.enableCfoCorrection = copy(0)
        SysPar.SimCtrl.alg.enableToEstimation = copy(0)
    if ismember(
        caseNum, concat([553, 563, 573, 583, arange(4040, 4079), arange(5391, 5430)])
    ):
        DmrsSymbPos = findDmrsSymbPos(
            sym0=sym0,
            nSym=nSym,
            dmrs0=dmrs0,
            maxLen=maxLen,
            addPos=addPos,
            dlul="UL",
            mappingType="typeB",
        )
        SysPar.pusch[idx].DmrsMappingType = copy(1)
    else:
        DmrsSymbPos = findDmrsSymbPos(
            sym0=sym0,
            nSym=nSym,
            dmrs0=dmrs0,
            maxLen=maxLen,
            addPos=addPos,
            dlul="UL",
            mappingType="typeA",
        )
    SysPar.pusch[idx].DmrsSymbPos = copy(DmrsSymbPos)
    SysPar.pusch[idx].DmrsScramblingId = copy(CFG_PUSCH[idxCfg, 18])
    SysPar.pusch[idx].numDmrsCdmGrpsNoData = copy(CFG_PUSCH[idxCfg, 19])
    SysPar.pusch[idx].portIdx = copy(
        CFG_PUSCH[idxCfg, 20] + concat([arange(0, SysPar.pusch[idx].nrOfLayers - 1)])
    )


def _configure_ulmix_pusch_harq_coding_override(idxCfg, SysPar, idx) -> None:
    """Apply the authored HARQ process and coding overrides for selected PUSCH configuration indices."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1417-1507
    # Config index, QAM order, TB size, optional HARQ process.
    overrides = (
        (320, None, None, 1),
        (321, 8, 14347, None),
        (322, 8, 14347, None),
        (323, 8, 14347, None),
        (324, 8, 7172, None),
        (325, 8, 3329, None),
        (327, 8, 14347, None),
        (328, 6, 14347, None),
        (329, 6, 14347, None),
        (330, 6, 14347, None),
        (331, 6, 7172, None),
        (332, 6, 3329, None),
        (336, 8, 14347, 1),
        (337, 6, 14347, None),
        (338, 6, 14347, None),
        (339, 6, 14347, None),
        (340, 6, 7172, None),
        (341, 6, 3329, None),
    )
    for config_index, qam, tb_size, harq_process in overrides:
        if config_index == idxCfg:
            if harq_process is not None:
                SysPar.pusch[idx].harqProcessID = copy(harq_process)
            if qam is not None:
                SysPar.pusch[idx].targetCodeRate = copy(9480)
                SysPar.pusch[idx].qamModOrder = copy(qam)
                SysPar.pusch[idx].TBSize = copy(tb_size)
                SysPar.pusch[idx].newDataIndicator = copy(0)
            return


@dataclass(frozen=True, slots=True)
class _UlmixCsi2Report:
    """Unpadded first-report parameters in the legacy CSI2 table layout."""

    map_index: int
    parameter_count: int
    offset: int
    size: int
    value: int


@dataclass(frozen=True, slots=True)
class _UlmixUciPatch:
    fields: tuple[tuple[str, int], ...]
    report: _UlmixCsi2Report | None = None
    enable_multi_csi2: bool = False


def _ulmix_uci_patch(
    harq,
    csi1,
    *,
    scaling=(3, 11, 13, 13),
    rank=None,
    report=None,
    multi=False,
    bitmap=35,
    extra=(),
):
    """Share the bitmap/scaling fields while retaining optional-field presence."""
    fields = (
        ("pduBitmap", bitmap),
        ("harqAckBitLength", harq),
        ("csiPart1BitLength", csi1),
    )
    if scaling is not None:
        fields += tuple(
            zip(
                (
                    "alphaScaling",
                    "betaOffsetHarqAck",
                    "betaOffsetCsi1",
                    "betaOffsetCsi2",
                ),
                scaling,
                strict=True,
            )
        )
    if rank is not None:
        fields += tuple(
            zip(("rank", "rankBitOffset", "rankBitSize"), rank, strict=True)
        )
    if report is not None:
        fields += (("nCsi2Reports", 1), ("flagCsiPart2", 65535))
    return _UlmixUciPatch(fields + extra, report, multi)


# Each row is an independent patch in MATLAB source order. Matching later rows
# overwrite only the fields they author; they do not clear earlier CSI2 reports.
# Columns: inclusive ranges, scalar cases, mapped profile, UE group, patch.
# UE group 1 is pattern-103 UEs 1–4; group 2 is its remaining UEs.
_ULMIX_UCI_PATCHES = (
    ((), (609, 611), None, 0, _ulmix_uci_patch(4, 13, rank=(3, 0, 2))),
    (((668, 763), (828, 891)), (), None, 0, _ulmix_uci_patch(4, 6, rank=(1, 0, 2))),
    (
        (
            (1064, 1127),
            (1128, 1159),
            (1160, 1223),
            (1224, 1287),
            (1288, 1351),
            (1352, 1383),
            (1384, 1415),
            (1416, 1511),
            (1512, 1575),
            (1584, 1631),
            (1632, 1695),
            (1696, 1743),
            (1744, 1791),
            (1792, 1839),
            (1840, 1903),
            (1904, 1967),
            (2304, 2351),
            (2352, 2415),
            (2640, 2735),
            (2736, 2863),
            (2864, 2895),
        ),
        (),
        None,
        0,
        _ulmix_uci_patch(4, 33, rank=(1, 0, 2)),
    ),
    (
        (
            (1968, 2015),
            (2016, 2079),
            (2080, 2143),
            (2144, 2223),
            (2224, 2287),
            (2416, 2495),
            (2496, 2559),
            (2560, 2639),
            (2896, 2959),
            (2960, 3039),
            (3040, 3119),
            (3200, 3279),
            (3280, 3359),
            (3360, 3439),
            (3760, 3839),
            (4220, 4299),
        ),
        (),
        "7beams_4_37_5",
        0,
        _ulmix_uci_patch(4, 37, rank=(1, 0, 2)),
    ),
    (
        (),
        (),
        "4TR_4_21or8_0or11",
        1,
        _ulmix_uci_patch(4, 21, scaling=None, multi=True, extra=(("flagCsiPart2", 0),)),
    ),
    (
        (),
        (),
        "4TR_4_21or8_0or11",
        2,
        _ulmix_uci_patch(4, 8, report=_UlmixCsi2Report(1, 1, 0, 6, 5), multi=True),
    ),
    (((3520, 3599),), (), "7beams_0_37_5", 0, _ulmix_uci_patch(0, 37, rank=(1, 0, 2))),
    (
        ((4040, 4079),),
        (),
        "7beams_0_10_0",
        0,
        _ulmix_uci_patch(
            0,
            10,
            scaling=(2, 10, 13, 11),
            rank=(2, 0, 1),
            extra=(("csiPart2BitLength", 0),),
        ),
    ),
    (
        (),
        (583,),
        None,
        0,
        _ulmix_uci_patch(4, 37, scaling=(1, 9, 6, 6), rank=(2, 5, 2), bitmap=34),
    ),
    (
        (),
        (554, 564, 565, 574, 584, 585),
        None,
        0,
        _ulmix_uci_patch(4, 37, scaling=(1, 9, 6, 6), rank=(2, 5, 2)),
    ),
    (
        (),
        (824, 825, 834, 835, 844, 845, 854, 855),
        None,
        0,
        _ulmix_uci_patch(4, 6, scaling=(1, 9, 6, 6), rank=(2, 1, 2)),
    ),
    (
        ((4791, 4910), (5431, 5970), (21480, 21519)),
        (6996,),
        None,
        0,
        _ulmix_uci_patch(4, 6, rank=(1, 0, 2)),
    ),
    (
        ((21520, 21559), (21580, 21619)),
        (),
        "64TR_4_6_11",
        0,
        _ulmix_uci_patch(4, 6, report=_UlmixCsi2Report(1, 1, 0, 6, 5), multi=True),
    ),
    (
        (),
        (),
        "64TR_0_6_11",
        0,
        _ulmix_uci_patch(0, 6, report=_UlmixCsi2Report(1, 1, 0, 6, 5), multi=True),
    ),
    (
        ((21560, 21579),),
        (),
        "64TR_4_31_11",
        0,
        _ulmix_uci_patch(4, 31, report=_UlmixCsi2Report(1, 1, 0, 6, 5), multi=True),
    ),
    (
        ((21620, 21639),),
        (),
        "64TR_4_18_5",
        0,
        _ulmix_uci_patch(4, 18, rank=(1, 0, 2), multi=True),
    ),
    (
        ((21640, 21659), (21770, 21909)),
        (),
        "64TR_4_18_7",
        0,
        _ulmix_uci_patch(4, 18, report=_UlmixCsi2Report(3, 1, 0, 6, 1), multi=True),
    ),
    (
        ((21670, 21765), (21914, 21915), (21924, 21925)),
        (),
        "64TR_4_13_10",
        0,
        _ulmix_uci_patch(4, 13, report=_UlmixCsi2Report(1, 1, 0, 6, 2), multi=True),
    ),
)


def _ulmix_ordered_uci_patches(case_num, profile, ue_index):
    for ranges, cases, mapped_profile, ue_group, patch in _ULMIX_UCI_PATCHES:
        case_matches = case_num in cases or builtins.any(
            first <= case_num <= last for first, last in ranges
        )
        if not (
            case_matches or (mapped_profile is not None and profile == mapped_profile)
        ):
            continue
        if ue_group == 1 and ue_index > 4:
            continue
        if ue_group == 2 and ue_index <= 4:
            continue
        yield patch


def _materialize_ulmix_csi2_report(pdu, sim_ctrl, report):
    """Pad report tables once and preserve MATLAB column-major ravel order."""
    report_shape = (sim_ctrl.MAX_NUM_CSI2_REPORTS, 1)
    parameter_shape = (sim_ctrl.MAX_NUM_CSI1_PRM, sim_ctrl.MAX_NUM_CSI2_REPORTS)
    tables = (
        ("csi2MapIdx", report_shape, None if report is None else report.map_index),
        (
            "nPart1Prms",
            report_shape,
            None if report is None else report.parameter_count,
        ),
        ("prmOffsets", parameter_shape, None if report is None else report.offset),
        ("prmSizes", parameter_shape, None if report is None else report.size),
        ("prmValues", parameter_shape, None if report is None else report.value),
    )
    for name, shape, value in tables:
        table = zeros(*shape)
        if value is not None:
            table[1] = value
        setattr(pdu, "calcCsi2Size_" + name, copy(ravel(table)))


def _configure_ulmix_pusch_uci(SysPar, caseNum, idx, UciOnPuschMap):
    """Apply ordered UCI patches, then materialize the owned CSI2 report once."""
    profile = UciOnPuschMap(caseNum) if UciOnPuschMap.isKey(caseNum) else None
    report = None
    pdu = SysPar.pusch[idx]
    for patch in _ulmix_ordered_uci_patches(caseNum, profile, idx):
        for name, value in patch.fields:
            setattr(pdu, name, copy(value))
        if patch.enable_multi_csi2:
            SysPar.SimCtrl.enable_multi_csiP2_fapiv3 = copy(1)
        if patch.report is not None:
            report = patch.report
    _materialize_ulmix_csi2_report(pdu, SysPar.SimCtrl, report)


def _ulmix_pucch_ue_field_value(CFG_PUCCH, idxCfg, column, idxUe):
    """Copy the shared scalar or the selected per-UE PUCCH table value."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:620-695
    if length(CFG_PUCCH[idxCfg, column]) == 1:
        return copy(CFG_PUCCH[idxCfg, column])
    return copy(CFG_PUCCH[idxCfg, column](idxUe))


def _configure_ulmix_pucch_ue(
    CFG_PUCCH,
    idxCfg,
    idxUe,
    cfg,
    idx,
    caseNum,
    CellIdxInPatternMap,
    nUe,
    totNumUe,
    SysPar,
) -> None:
    """Populate one UE PUCCH allocation, identity, channel and per-case coding controls."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:616-839
    pucchTemp = cfgPucch()
    pucchTemp.BitLenHarq = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=3, idxUe=idxUe
    )
    pucchTemp.FormatType = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=4, idxUe=idxUe
    )
    pucchTemp.prbStart = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=5, idxUe=idxUe
    )
    pucchTemp.secondHopPRB = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=6, idxUe=idxUe
    )
    pucchTemp.prbSize = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=7, idxUe=idxUe
    )
    pucchTemp.startSym = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=8, idxUe=idxUe
    )
    pucchTemp.nSym = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=9, idxUe=idxUe
    )
    pucchTemp.cs0 = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=10, idxUe=idxUe
    )
    pucchTemp.tOCCidx = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=11, idxUe=idxUe
    )
    pucchTemp.freqHopFlag = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=12, idxUe=idxUe
    )
    pucchTemp.groupHopFlag = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=13, idxUe=idxUe
    )
    pucchTemp.SRFlag = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=14, idxUe=idxUe
    )
    pucchTemp.positiveSR = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=15, idxUe=idxUe
    )
    pucchTemp.DTX = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=16, idxUe=idxUe
    )
    pucchTemp.DTXthreshold = _ulmix_pucch_ue_field_value(
        CFG_PUCCH=CFG_PUCCH, idxCfg=idxCfg, column=17, idxUe=idxUe
    )
    if cfg[idx] == 110:
        pucchTemp.BitLenCsiPart1 = copy(pucchTemp.BitLenHarq)
        pucchTemp.BitLenHarq = copy(0)
    pucchTemp.RNTI = copy(idxUe - 1)
    _apply_ulmix_pucch_rnti_offset(pucchTemp, idxUe, caseNum)
    if CellIdxInPatternMap.isKey(caseNum):
        pucchTemp.RNTI = copy(idxUe - 1 + dot(nUe, CellIdxInPatternMap(caseNum)))
    if ismember(caseNum, concat([3925])):
        pucchTemp.hoppingId = copy(1)
        pucchTemp.sequenceHopFlag = copy(1)
        pucchTemp.secondHopPRB = copy(0)
    pucchTemp.idxUE = copy(totNumUe + idxUe - 1)
    SysPar.pucch[totNumUe + idxUe] = pucchTemp
    SysPar.Chan[totNumUe + idxUe] = cfgChan()
    if ismember(idxCfg, concat([5])):
        SysPar.pucch[totNumUe + idxUe].maxCodeRate = copy(2)
        SysPar.pucch[totNumUe + idxUe].pi2Bpsk = copy(0)
        SysPar.pucch[totNumUe + idxUe].AddDmrsFlag = copy(0)
    elif ismember(idxCfg, concat([6])):
        SysPar.pucch[totNumUe + idxUe].maxCodeRate = copy(2)
        SysPar.pucch[totNumUe + idxUe].pi2Bpsk = copy(0)
        SysPar.pucch[totNumUe + idxUe].AddDmrsFlag = copy(1)


def _configure_ulmix_srs_ue(
    SysPar,
    idxUe,
    CFG_SRS,
    idxCfg,
    USAGE_CODEBOOK,
    totNumUe,
    nUe,
    caseNum,
    MIMO_64TR_TC,
    USAGE_BEAM_MGMT,
) -> None:
    """Populate one UE SRS allocation, identity, beam ports and multiplexed comb/code/symbol controls."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1573-1638
    SysPar.srs[idxUe] = copy(SysPar.srs[1])
    SysPar.srs[idxUe].RNTI = copy(CFG_SRS[idxCfg, 2])
    SysPar.srs[idxUe].numAntPorts = copy(CFG_SRS[idxCfg, 3])
    SysPar.srs[idxUe].numSymbols = copy(CFG_SRS[idxCfg, 4])
    SysPar.srs[idxUe].numRepetitions = copy(CFG_SRS[idxCfg, 5])
    SysPar.srs[idxUe].timeStartPosition = copy(CFG_SRS[idxCfg, 6])
    SysPar.srs[idxUe].configIndex = copy(CFG_SRS[idxCfg, 7])
    SysPar.srs[idxUe].sequenceId = copy(CFG_SRS[idxCfg, 8])
    SysPar.srs[idxUe].bandwidthIndex = copy(CFG_SRS[idxCfg, 9])
    SysPar.srs[idxUe].combSize = copy(CFG_SRS[idxCfg, 10])
    SysPar.srs[idxUe].combOffset = copy(CFG_SRS[idxCfg, 11])
    SysPar.srs[idxUe].cyclicShift = copy(CFG_SRS[idxCfg, 12])
    SysPar.srs[idxUe].frequencyPosition = copy(CFG_SRS[idxCfg, 13])
    SysPar.srs[idxUe].frequencyShift = copy(CFG_SRS[idxCfg, 14])
    SysPar.srs[idxUe].frequencyHopping = copy(CFG_SRS[idxCfg, 15])
    SysPar.srs[idxUe].groupOrSequenceHopping = copy(CFG_SRS[idxCfg, 16])
    SysPar.srs[idxUe].resourceType = copy(CFG_SRS[idxCfg, 17])
    SysPar.srs[idxUe].Tsrs = copy(CFG_SRS[idxCfg, 18])
    SysPar.srs[idxUe].Toffset = copy(CFG_SRS[idxCfg, 19])
    SysPar.srs[idxUe].usage = copy(USAGE_CODEBOOK)
    digBFInterfaces = SysPar.carrier.Nant_gNB
    SysPar.srs[idxUe].idxUE = copy(idxUe - 1)
    SysPar.srs[idxUe].digBFInterfaces = copy(digBFInterfaces)
    SysPar.srs[idxUe].beamIdx = copy(concat([arange(1, digBFInterfaces)]))
    if SysPar.srs[idxUe].RNTI == SysPar.srs[1].RNTI:
        SysPar.srs[idxUe].RNTI = copy(SysPar.srs[1].RNTI + idxUe - 1)
    if ismember(idxCfg, concat([3, 4])):
        SysPar.srs[idxUe].combOffset = copy(idxUe - 1 - totNumUe)
    elif ismember(idxCfg, concat([5, 14, 15])):
        SysPar.srs[idxUe].timeStartPosition = copy(
            floor((idxUe - 1 - totNumUe) / 4) + 12
        )
        SysPar.srs[idxUe].combOffset = copy(
            mod(idxUe - 1 - totNumUe, SysPar.srs[idxUe].combSize)
        )
    if ismember(idxCfg, concat([38])):
        SysPar.srs[idxUe].prgSize = copy(4)
    if SysPar.SimCtrl.enable_static_dynamic_beamforming:
        start_sym = SysPar.srs[1].timeStartPosition
        comb_size = SysPar.srs[1].combSize
        n_srs_codeshift = ceil(nUe / dot(14 - start_sym, comb_size))
        srs_per_symbol = dot(comb_size, n_srs_codeshift)
        SysPar.srs[idxUe].combOffset = copy(mod(idxUe - 1, comb_size))
        unique_codesets_per_comb = 12 / dot(
            n_srs_codeshift, SysPar.srs[idxUe].numAntPorts
        )
        if unique_codesets_per_comb < 1:
            error(
                "SRS cyclic shift is not enough for the UE / ports allocations in the SRS config"
            )
        elif unique_codesets_per_comb == 1:
            warning(
                "all 12 SRS cyclic shifts will be used, noise/SINR estimation will be inaccurate"
            )
        SysPar.srs[idxUe].cyclicShift = copy(
            dot(
                mod(floor((idxUe - 1) / comb_size), n_srs_codeshift),
                floor(unique_codesets_per_comb),
            )
        )
        SysPar.srs[idxUe].timeStartPosition = copy(
            floor((idxUe - 1) / srs_per_symbol) + start_sym
        )
    SysPar.srs[idxUe].srsChestBufferIndex = copy(SysPar.srs[idxUe].RNTI - 1)
    if ismember(caseNum, MIMO_64TR_TC):
        SysPar.srs[idxUe].usage = copy(USAGE_CODEBOOK + USAGE_BEAM_MGMT)


def _configure_ulmix_pucch_allocations(
    cfg, CFG_PUCCH, caseNum, CellIdxInPatternMap, SysPar, totNumUe
):
    """Populate PUCCH allocations and return their cumulative UE count."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:611-842
    for idx in arange(1, length(cfg)).reshape(-1):
        idxCfg = find(
            cellfun(lambda x=None: isequal(x, cfg[idx]), CFG_PUCCH(arange(), 1))
        )
        nUe = CFG_PUCCH[idxCfg, 2]
        for idxUe in arange(1, nUe).reshape(-1):
            _configure_ulmix_pucch_ue(
                CFG_PUCCH=CFG_PUCCH,
                idxCfg=idxCfg,
                idxUe=idxUe,
                cfg=cfg,
                idx=idx,
                caseNum=caseNum,
                CellIdxInPatternMap=CellIdxInPatternMap,
                nUe=nUe,
                totNumUe=totNumUe,
                SysPar=SysPar,
            )
        totNumUe = totNumUe + nUe
    return totNumUe


def _finalize_ulmix_pucch_allocations(
    caseNum,
    SysPar,
    testAlloc,
    totNumUe,
    CFG,
    idxSet,
    MIMO_64TR_TC,
    beamIdx_pucch_static,
) -> None:
    """Apply negative-case RNTI collisions, allocation counts and default or static PUCCH beams."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:848-873
    if ismember(caseNum, 608):
        SysPar.pucch[3].RNTI = copy(SysPar.pucch[1].RNTI)
        SysPar.pucch[8].RNTI = copy(SysPar.pucch[1].RNTI)
        SysPar.pucch[10].RNTI = copy(SysPar.pucch[1].RNTI)
        SysPar.pucch[20].RNTI = copy(SysPar.pucch[1].RNTI)
    testAlloc.pucch = copy(totNumUe)
    for idxUe in arange(1, length(SysPar.pucch)).reshape(-1):
        digBFInterfaces = SysPar.carrier.N_FhPort_UL
        SysPar.pucch[idxUe].digBFInterfaces = copy(digBFInterfaces)
        SysPar.pucch[idxUe].beamIdx = copy(concat([arange(1, digBFInterfaces)]))
    pucch_cfg_idx = cell2mat(CFG[idxSet, 5])
    if ismember(caseNum, concat([MIMO_64TR_TC])) or any(
        ismember(pucch_cfg_idx, concat([54]))
    ):
        beamIdx_static_offset = beamIdx_pucch_static(1)
        for idxUe in arange(1, length(SysPar.pucch)).reshape(-1):
            digBFInterfaces = 4
            SysPar.pucch[idxUe].digBFInterfaces = copy(digBFInterfaces)
            SysPar.pucch[idxUe].beamIdx = copy(
                beamIdx_static_offset + concat([arange(1, digBFInterfaces)])
            )
            beamIdx_static_offset = beamIdx_static_offset + digBFInterfaces


def _configure_ulmix_pusch_receiver_controls(
    caseNum, SysPar, enableOtaMap, MIMO_64TR_TC, earlyHarqDisableMap
) -> None:
    """Apply authored PUSCH receiver algorithm, early-HARQ and RSSI controls."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:880-915
    if ismember(caseNum, concat([arange(668, 955), arange(1000, 1743)])):
        SysPar.SimCtrl.alg.enableIrc = copy(1)
        SysPar.SimCtrl.alg.enableRssiMeas = copy(0)
    elif ismember(caseNum, concat([arange(4631, 4790), arange(4220, 4299)])):
        SysPar.SimCtrl.alg.enableCfoEstimation = copy(0)
        SysPar.SimCtrl.alg.enableCfoCorrection = copy(0)
        SysPar.SimCtrl.alg.enableToEstimation = copy(0)
        SysPar.SimCtrl.alg.enableToCorrection = copy(0)
        SysPar.SimCtrl.alg.TdiMode = copy(0)
        SysPar.SimCtrl.alg.listLength = copy(8)
        SysPar.SimCtrl.alg.enableIrc = copy(1)
        SysPar.SimCtrl.alg.enableRssiMeas = copy(1)
    elif (
        ismember(
            caseNum,
            concat(
                [
                    arange(1744, 1967),
                    arange(1968, 2079),
                    arange(2080, 2143),
                    arange(2144, 2223),
                    arange(2224, 2287),
                    arange(2416, 2495),
                    arange(2304, 2351),
                    arange(2352, 2415),
                    arange(2496, 2559),
                    arange(2560, 2639),
                    arange(2896, 2959),
                    arange(2960, 3039),
                    arange(2640, 2735),
                    arange(2736, 2863),
                    arange(2864, 2895),
                    arange(3040, 3119),
                    arange(3200, 3279),
                    arange(3280, 3359),
                    arange(3360, 3439),
                    arange(3520, 3599),
                    arange(3760, 3839),
                ]
            ),
        )
        or (enableOtaMap.isKey(caseNum) and enableOtaMap(caseNum) == 1)
        or ismember(caseNum, MIMO_64TR_TC)
    ):
        SysPar.SimCtrl.alg.enableCfoEstimation = copy(1)
        SysPar.SimCtrl.alg.enableCfoCorrection = copy(1)
        SysPar.SimCtrl.alg.enableToEstimation = copy(1)
        SysPar.SimCtrl.alg.enableToCorrection = copy(0)
        SysPar.SimCtrl.alg.TdiMode = copy(1)
        SysPar.SimCtrl.alg.listLength = copy(8)
        SysPar.SimCtrl.alg.enableIrc = copy(1)
    if earlyHarqDisableMap.isKey(caseNum) and earlyHarqDisableMap(caseNum) == 1:
        SysPar.SimCtrl.alg.enableEarlyHarq = copy(0)
    if SysPar.SimCtrl.enable_static_dynamic_beamforming == 1:
        SysPar.SimCtrl.alg.enableRssiMeas = copy(1)


def _ulmix_final_pusch_fronthaul_port(
    case_num, cfg, case_row, pusch_rows, pucch_rows, prach_rows, carrier_row
):
    """Resolve the final port fact, including MATLAB's empty-PUSCH fallback.

    The dynamic-beam family reads column 21 of the last PUSCH row. With no
    PUSCH selections MATLAB retains the last PUCCH, PRACH or carrier row
    index instead. Resolve that compatibility rule explicitly without passing
    a loop variable between channel allocation phases.
    """
    if not 21423 <= case_num <= 21475:
        return None
    for column, table in ((6, pusch_rows), (5, pucch_rows), (4, prach_rows)):
        selected = cfg[case_row, column]
        if length(selected):
            final_selection = selected[length(selected)]
            row = find(
                cellfun(
                    lambda value=None: isequal(value, final_selection),
                    table(arange(), 1),
                )
            )
            return copy(pusch_rows[row, 21])
    return copy(pusch_rows[carrier_row, 21])


def _configure_ulmix_pusch_allocations(
    VARY_PRB_NUM,
    cfg,
    CFG_PUSCH,
    caseNum,
    CellIdxInPatternMap,
    puschDynamicBfMap,
    puschIdentityMap,
    harqProcessIdMap,
    ldpcFixMaxIterMap,
    UciOnPuschMap,
    Chan0,
    SysPar,
):
    """Populate PUSCH allocations, preserving CSI2 conversion replacements."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:919-1510
    for idx in arange(1, length(cfg)).reshape(-1):
        idxCfg = find(
            cellfun(lambda x=None: isequal(x, cfg[idx]), CFG_PUSCH(arange(), 1))
        )
        SysPar.pusch[idx] = cfgPusch(SysPar.SimCtrl)
        SysPar.pusch[idx].mcsTable = copy(CFG_PUSCH[idxCfg, 2])
        SysPar.pusch[idx].mcsIndex = copy(CFG_PUSCH[idxCfg, 3])
        SysPar.pusch[idx].nrOfLayers = copy(CFG_PUSCH[idxCfg, 4])
        _configure_ulmix_pusch_resource_blocks(
            VARY_PRB_NUM=VARY_PRB_NUM,
            SysPar=SysPar,
            idx=idx,
            CFG_PUSCH=CFG_PUSCH,
            idxCfg=idxCfg,
            caseNum=caseNum,
        )
        SysPar.pusch[idx].StartSymbolIndex = copy(CFG_PUSCH[idxCfg, 7])
        SysPar.pusch[idx].NrOfSymbols = copy(CFG_PUSCH[idxCfg, 8])
        SysPar.pusch[idx].SCID = copy(CFG_PUSCH[idxCfg, 9])
        SysPar.pusch[idx].BWPStart = copy(CFG_PUSCH[idxCfg, 10])
        SysPar.pusch[idx].BWPSize = copy(CFG_PUSCH[idxCfg, 11])
        _configure_ulmix_pusch_rnti(
            SysPar=SysPar,
            idx=idx,
            CFG_PUSCH=CFG_PUSCH,
            idxCfg=idxCfg,
            caseNum=caseNum,
            CellIdxInPatternMap=CellIdxInPatternMap,
            puschDynamicBfMap=puschDynamicBfMap,
        )
        if puschIdentityMap.isKey(caseNum):
            SysPar.SimCtrl.alg.enableDftSOfdm = copy(1)
            SysPar.pusch[idx].TransformPrecoding = copy(0)
            SysPar.pusch[idx].puschIdentity = copy(puschIdentityMap(caseNum) + idx)
            SysPar.pusch[idx].nrOfLayers = copy(1)
        SysPar.pusch[idx].rvIndex = copy(CFG_PUSCH[idxCfg, 13])
        SysPar.pusch[idx].dataScramblingId = copy(CFG_PUSCH[idxCfg, 14])
        _configure_ulmix_pusch_dmrs(
            SysPar=SysPar, idx=idx, CFG_PUSCH=CFG_PUSCH, idxCfg=idxCfg, caseNum=caseNum
        )
        if ismember(
            caseNum,
            concat(
                [
                    2429,
                    2431,
                    2432,
                    2433,
                    2439,
                    4098,
                    4133,
                    4254,
                    4242,
                    4053,
                    4058,
                    4073,
                    5417,
                    5530,
                    5534,
                    5756,
                    5756,
                    5760,
                    5997,
                    6213,
                    6247,
                ]
            ),
        ):
            SysPar.pusch[idx].seed = copy(caseNum + 100)
        else:
            SysPar.pusch[idx].seed = copy(caseNum)
        SysPar.pusch[idx].idxUE = copy(idx - 1)
        SysPar.pusch[idx].idxUeg = copy(CFG_PUSCH[idxCfg, 21])
        if harqProcessIdMap.isKey(caseNum) and harqProcessIdMap(caseNum) != 0:
            SysPar.pusch[idx].harqProcessID = copy(harqProcessIdMap(caseNum))
        if ldpcFixMaxIterMap.isKey(caseNum) and ldpcFixMaxIterMap(caseNum) != 0:
            SysPar.SimCtrl.alg.LDPC_maxItr = copy(ldpcFixMaxIterMap(caseNum))
            SysPar.SimCtrl.alg.LDPC_DMI_method = copy("fixed")
        _configure_ulmix_pusch_uci(
            SysPar=SysPar, caseNum=caseNum, idx=idx, UciOnPuschMap=UciOnPuschMap
        )
        _configure_ulmix_pusch_harq_coding_override(idxCfg, SysPar, idx)
        SysPar.Chan[idx] = Chan0
        SysPar = convert_CSI2_prms_from_FAPI_02_to_04(SysPar)
    return SysPar


def _finalize_ulmix_pusch_allocations(
    caseNum,
    SysPar,
    MIMO_64TR_TC,
    beamIdx_pusch_dynamic,
    beamIdx_pusch_static,
    final_fronthaul_port,
    puschDynamicBfMap,
) -> None:
    """Apply negative-case RNTI collisions and ordered default, static or dynamic PUSCH beams."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1517-1559
    if ismember(caseNum, 607):
        SysPar.pusch[3].RNTI = copy(SysPar.pusch[1].RNTI)
        SysPar.pusch[5].RNTI = copy(SysPar.pusch[1].RNTI)
    for idxUe in arange(1, length(SysPar.pusch)).reshape(-1):
        digBFInterfaces = SysPar.carrier.N_FhPort_UL
        SysPar.pusch[idxUe].digBFInterfaces = copy(digBFInterfaces)
        SysPar.pusch[idxUe].beamIdx = copy(concat([arange(1, digBFInterfaces)]))
    if ismember(caseNum, concat([arange(534, 535), MIMO_64TR_TC])):
        beamIdx_dynamic_offset = beamIdx_pusch_dynamic(1)
        beamIdx_static_offset = beamIdx_pusch_static(1)
        for idxUe in arange(1, length(SysPar.pusch)).reshape(-1):
            if (
                ismember(caseNum, concat([590, arange(740, 799), arange(21203, 21415)]))
                and idxUe < length(SysPar.pusch)
                or ismember(
                    caseNum,
                    concat([arange(534, 535), arange(800, 819), arange(21520, 21925)]),
                )
            ):
                SysPar.pusch[idxUe].digBFInterfaces = copy(0)
                SysPar.pusch[idxUe].beamIdx = copy(
                    beamIdx_dynamic_offset + concat([arange(1, digBFInterfaces)])
                )
                beamIdx_dynamic_offset = beamIdx_dynamic_offset + digBFInterfaces
            elif ismember(caseNum, concat([arange(21423, 21475)])):
                SysPar.pusch[idxUe].digBFInterfaces = copy(0)
                SysPar.pusch[idxUe].seed = copy(0)
                SysPar.SimCtrl.enable_dynamic_BF = copy(1)
                SysPar.SimCtrl.enable_static_dynamic_beamforming = copy(1)
                SysPar.carrier.Nant_gNB_srs = copy(64)
                SysPar.carrier.N_FhPort_DL = copy(final_fronthaul_port)
                SysPar.carrier.N_FhPort_UL = copy(SysPar.carrier.Nant_gNB)
                SysPar.pusch[idxUe].prgSize = copy(2)
            else:
                SysPar.pusch[idxUe].digBFInterfaces = copy(digBFInterfaces)
                SysPar.pusch[idxUe].beamIdx = copy(
                    beamIdx_static_offset + concat([arange(1, digBFInterfaces)])
                )
                beamIdx_static_offset = beamIdx_static_offset + digBFInterfaces
    if puschDynamicBfMap.isKey(caseNum) and puschDynamicBfMap(caseNum) == 1:
        beamIdx_dynamic_offset = beamIdx_pusch_dynamic(1)
        for idxUe in arange(1, length(SysPar.pusch)).reshape(-1):
            SysPar.pusch[idxUe].digBFInterfaces = copy(0)
            SysPar.pusch[idxUe].beamIdx = copy(
                beamIdx_dynamic_offset + concat([arange(1, digBFInterfaces)])
            )
            beamIdx_dynamic_offset = beamIdx_dynamic_offset + digBFInterfaces


def _configure_ulmix_srs_allocations(
    cfg,
    CFG_SRS,
    SysPar,
    USAGE_CODEBOOK,
    caseNum,
    MIMO_64TR_TC,
    USAGE_BEAM_MGMT,
    totNumUe,
):
    """Populate SRS allocations, adapt carrier ports and return the cumulative UE count."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1568-1647
    for idx in arange(1, length(cfg)).reshape(-1):
        idxCfg = find(
            cellfun(lambda x=None: isequal(x, cfg[idx]), CFG_SRS(arange(), 1))
        )
        nUe = CFG_SRS[idxCfg, 21]
        for idxUe in (arange(1, nUe) + totNumUe).reshape(-1):
            _configure_ulmix_srs_ue(
                SysPar=SysPar,
                idxUe=idxUe,
                CFG_SRS=CFG_SRS,
                idxCfg=idxCfg,
                USAGE_CODEBOOK=USAGE_CODEBOOK,
                totNumUe=totNumUe,
                nUe=nUe,
                caseNum=caseNum,
                MIMO_64TR_TC=MIMO_64TR_TC,
                USAGE_BEAM_MGMT=USAGE_BEAM_MGMT,
            )
        if SysPar.SimCtrl.enable_static_dynamic_beamforming:
            SysPar.SimCtrl.CellConfigPorts = copy(SysPar.carrier.Nant_gNB)
            SysPar.carrier.Nant_gNB = copy(SysPar.carrier.Nant_gNB_srs)
        totNumUe = totNumUe + nUe
    return totNumUe


def _finalize_ulmix_system_allocations(testAlloc, caseNum, MIMO_64TR_TC, SysPar):
    """Finalize allocation counts, channel models, PUCCH thresholds, compression and algorithm controls."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1660-1690
    SysPar.testAlloc = copy(testAlloc)
    SysPar.SimCtrl.N_UE = copy(
        max(concat([testAlloc.pusch, testAlloc.pucch, testAlloc.prach, testAlloc.srs]))
    )
    if ismember(
        caseNum,
        concat(
            [
                arange(1288, 1631),
                arange(1744, 1791),
                arange(1840, 1903),
                arange(2304, 2351),
                arange(2352, 2415),
                arange(2640, 2735),
                arange(2736, 2863),
            ]
        ),
    ):
        for idx in arange(1, SysPar.SimCtrl.N_UE).reshape(-1):
            SysPar.Chan[idx].type = copy("P2P")
    for idxUe in arange(1, testAlloc.pucch).reshape(-1):
        if strcmp(SysPar.Chan[idxUe].type, "P2P"):
            SysPar.pucch[idxUe].DTXthreshold = copy(
                SysPar.carrier.Nant_UE / SysPar.carrier.Nant_gNB
            )
        else:
            SysPar.pucch[idxUe].DTXthreshold = copy(1)
    if ismember(caseNum, MIMO_64TR_TC):
        SysPar.SimCtrl.BFPforCuphy = copy(9)
    SysPar.SimCtrl.oranComp.Nre_max = copy(dot(SysPar.carrier.N_grid_size_mu, 12))
    SysPar = updateAlgFlag(SysPar)
    return SysPar


def _configure_ulmix_uplink_receive_beamforming(
    caseNum, enableUlRxBfMap, SysPar
) -> None:
    """Apply the authored uplink receive-beamforming port overrides."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1800-1802
    if ismember(caseNum, concat([arange(21523, 29999)])) or (
        enableUlRxBfMap.isKey(caseNum) and enableUlRxBfMap(caseNum) == 1
    ):
        SysPar.SimCtrl.enableUlRxBf = copy(1)
        SysPar.SimCtrl.CellConfigPorts = copy(SysPar.carrier.Nant_gNB)
        SysPar.carrier.Nant_gNB = copy(SysPar.carrier.Nant_gNB_srs)


def _ulmix_effective_arguments(
    nargin, caseSet, compTvMode, subSetMod, relNum, algSel, VARY_PRB_NUM
):
    """Apply the translated ULMIX defaults according to the original call arity."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:20-45
    if nargin == 0:
        caseSet = "full"
        compTvMode = "both"
        subSetMod = concat([0, 1])
        relNum = 10000
        algSel = struct()
        VARY_PRB_NUM = -1
    elif nargin == 1:
        compTvMode = "both"
        subSetMod = concat([0, 1])
        relNum = 10000
        algSel = struct()
        VARY_PRB_NUM = -1
    elif nargin == 2:
        subSetMod = concat([0, 1])
        relNum = 10000
        algSel = struct()
        VARY_PRB_NUM = -1
    elif nargin == 3:
        relNum = 10000
        algSel = struct()
        VARY_PRB_NUM = -1
    elif nargin == 4:
        algSel = struct()
        VARY_PRB_NUM = -1
    elif nargin == 5:
        VARY_PRB_NUM = -1
    return (caseSet, compTvMode, subSetMod, relNum, algSel, VARY_PRB_NUM)


def _ulmix_tv_generation_mode(compTvMode):
    """Resolve TV generation and compliance flags while retaining existing diagnostics."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:50-58
    if "both" == compTvMode:
        genTV = 1
        testCompliance = 0
        fprintf("only support genTV \n")
    elif "genTV" == compTvMode:
        genTV = 1
        testCompliance = 0
    elif "testCompliance" == compTvMode:
        genTV = 0
        testCompliance = 1
        error("only support genTV \n")
    else:
        error("compTvMode is not supported...\n")
    return (genTV, testCompliance)


def _configure_ulmix_harq_radio_channels(SysPar, caseNum) -> None:
    """Configure the authored HARQ channel count, noise, delays and CFO."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1695-1709
    SysPar.SimCtrl.N_UE = copy(24)
    SysPar.SimCtrl.genTV.forceSlotIdxFlag = copy(1)
    SysPar.SimCtrl.timeDomainSim = copy(1)
    for idxUE in arange(1, 24).reshape(-1):
        SysPar.Chan[idxUE] = cfgChan()
        SysPar.Chan[idxUE].SNR = copy(40)
    if ismember(caseNum, concat([555, 575])):
        T_sample = 8.138e-09
        delay_vec = dot(dot(concat([0, 0, 1, 1, 3, 3]), 32), T_sample)
        for idxUE in arange(1, 6).reshape(-1):
            SysPar.Chan[idxUE].delay = copy(delay_vec(idxUE))
    SysPar.Chan[4].CFO = copy(450)


def _configure_and_write_ulmix_harq_yaml(caseNum, SysPar) -> None:
    """Set multi-slot HARQ channel gains and frame controls, then capture the authored slot YAML."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1714-1752
    if ismember(caseNum, concat([554, 565, 574, 585])):
        for idxUE in arange(1, 6).reshape(-1):
            SysPar.Chan[idxUE].SNR = copy(20)
    if caseNum == 554:
        chan_dB = 15
        SysPar.Chan[1].gain = copy(10 ** ((chan_dB - 20) / 20))
        for idxUE in arange(2, 6).reshape(-1):
            chan_dB = 10
            SysPar.Chan[idxUE].gain = copy(10 ** ((chan_dB - 20) / 20))
    if caseNum == 565:
        chan_dB = 15
        SysPar.Chan[1].gain = copy(10 ** ((chan_dB - 20) / 20))
        for idxUE in arange(2, 6).reshape(-1):
            chan_dB = 5
            SysPar.Chan[idxUE].gain = copy(10 ** ((chan_dB - 20) / 20))
    if caseNum == 574:
        chan_dB = 25
        SysPar.Chan[1].gain = copy(10 ** ((chan_dB - 20) / 20))
        for idxUE in arange(2, 6).reshape(-1):
            chan_dB = 5
            SysPar.Chan[idxUE].gain = copy(10 ** ((chan_dB - 20) / 20))
    if caseNum == 585:
        chan_dB = 25
        SysPar.Chan[1].gain = copy(10 ** ((chan_dB - 20) / 20))
        for idxUE in arange(2, 6).reshape(-1):
            chan_dB = 20
            SysPar.Chan[idxUE].gain = copy(10 ** ((chan_dB - 20) / 20))
    SysPar.SimCtrl.N_frame = copy(2)
    SysPar.SimCtrl.N_slot_run = copy(0)
    fileName = sprintf("cfg_HARQ_ULMIX_s%d.yaml", caseNum - 550)
    WriteYaml(fileName, SysPar)


def _reset_ulmix_single_slot_harq_state(SysPar) -> None:
    """Map reserved MCS values and reset RV, NDI and HARQ process state for single-slot generation."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1758-1775
    nPusch = SysPar.testAlloc.pusch
    for idxPusch in arange(1, nPusch).reshape(-1):
        mcsIndex = SysPar.pusch[idxPusch].mcsIndex
        if ismember(mcsIndex, concat([31])):
            SysPar.pusch[idxPusch].mcsIndex = copy(27)
        elif ismember(mcsIndex, concat([30])):
            SysPar.pusch[idxPusch].mcsIndex = copy(19)
        elif mcsIndex == 29:
            SysPar.pusch[idxPusch].mcsIndex = copy(10)
        elif mcsIndex == 28:
            SysPar.pusch[idxPusch].mcsIndex = copy(1)
        SysPar.pusch[idxPusch].rvIndex = copy(0)
        SysPar.pusch[idxPusch].newDataIndicator = copy(1)
        SysPar.pusch[idxPusch].harqProcessID = copy(0)
    SysPar.SimCtrl.N_frame = copy(1)
    SysPar.SimCtrl.N_slot_run = copy(1)


def _configure_ulmix_srs_rnti_start(srsRntiStartMap, caseNum, SysPar) -> None:
    """Apply the authored mapped SRS RNTI sequence after allocating all SRS UEs."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1652-1652
    if srsRntiStartMap.isKey(int32(caseNum)) and srsRntiStartMap(int32(caseNum)) > 0:
        for idxUe in arange(1, length(SysPar.srs)).reshape(-1):
            SysPar.srs[idxUe].RNTI = copy(srsRntiStartMap(int32(caseNum)) + idxUe - 1)


def _report_ulmix_case_diagnostics(errFlag, CFG, idxSet, SimCtrl, SysPar, gNB) -> None:
    """Print detection and negative-TV diagnostics and display the requested receive grid."""
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1832-1860
    if errFlag:
        fprintf("DetError caseNum: %2d \n", CFG[idxSet, 1])
    fprintf(
        "%2d    %2d     %2d    %2d     %2d     %2d     %2d",
        CFG[idxSet, 1],
        CFG[idxSet, 2],
        CFG[idxSet, 3],
        length(CFG[idxSet, 4]),
        length(CFG[idxSet, 5]),
        length(CFG[idxSet, 6]),
        length(CFG[idxSet, 7]),
    )
    _print_ulmix_negative_tv_fields(SimCtrl)
    fprintf("\n")
    if SysPar.SimCtrl.plotFigure.tfGrid:
        _plot_mixed_time_frequency_grid(
            gNB.Phy.rx.Xtf, title="Uplink time-frequency grid"
        )


@function
def _translated_testCompGenTV_ulmix(
    caseSet=None,
    compTvMode=None,
    subSetMod=None,
    relNum=None,
    algSel=None,
    VARY_PRB_NUM=None,
    *args,
    **kwargs,
):
    nargin = _translated_testCompGenTV_ulmix.nargin

    tic
    caseSet, compTvMode, subSetMod, relNum, algSel, VARY_PRB_NUM = (
        _ulmix_effective_arguments(
            nargin=nargin,
            caseSet=caseSet,
            compTvMode=compTvMode,
            subSetMod=subSetMod,
            relNum=relNum,
            algSel=algSel,
            VARY_PRB_NUM=VARY_PRB_NUM,
        )
    )
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:45

    genTV, testCompliance = _ulmix_tv_generation_mode(compTvMode)

    # Numeric configuration-only entry: equivalent MATLAB selection state.
    disabled_TC = matlabarray([])
    HARQ_TC = arange(550, 589)
    MIMO_64TR_TC = concat(
        [
            590,
            arange(700, 879),
            arange(3920, 3941),
            arange(4300, 4336),
            arange(4791, 4910),
            arange(5431, 5970),
            arange(6371, 6996),
            6996,
            arange(7050, 7952),
            arange(8163, 8267),
            arange(8652, 8711),
            arange(9016, 9075),
            arange(21000, 29999),
        ]
    )
    negative_TC = matlabarray([605, 606, 607, 608, 609, 610, 611, 3840, 6996])
    TcToTest = copy(HARQ_TC) if caseSet == "harq" else matlabarray([caseSet])
    TcFapiOnly = copy(negative_TC)

    # 64TR beamIdx range
    DL_OFFSET = 0
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:186

    beamIdx_prach_static = DL_OFFSET + concat([arange(1024, 1100)])
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:187
    beamIdx_pucch_static = DL_OFFSET + concat([arange(101, 200)])
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:188
    _unused_beamIdx_srs_static = DL_OFFSET + concat([arange(201, 250)])
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:189

    beamIdx_pusch_static = DL_OFFSET + concat([arange(251, 370)])
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:190
    beamIdx_pusch_dynamic = DL_OFFSET + concat([arange(371, 500)])
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:191
    USAGE_BEAM_MGMT = 1
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:193
    USAGE_CODEBOOK = 2
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:194
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:195
    PrachBeamIdxMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:197
    CellIdxInPatternMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:198
    puschDynamicBfMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:199
    UciOnPuschMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:200
    enableOtaMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:201

    puschIdentityMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:202

    enableUlRxBfMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:203

    earlyHarqDisableMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:204

    harqProcessIdMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:205

    srsRntiStartMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:206

    ldpcFixMaxIterMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:207

    CFG = ulmixTable("CFG")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:209
    CFG_Cell = ulmixTable("CFG_Cell")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:210
    CFG_PRACH = ulmixTable("CFG_PRACH")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:211
    CFG_PUCCH = ulmixTable("CFG_PUCCH")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:212
    CFG_PUSCH = ulmixTable("CFG_PUSCH")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:213
    CFG_SRS = ulmixTable("CFG_SRS")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:214
    PrachBeamIdxMap = ulmixTable("PrachBeamIdxMap")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:215
    CellIdxInPatternMap = ulmixTable("CellIdxInPatternMap")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:216
    puschDynamicBfMap = ulmixTable("puschDynamicBfMap")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:217
    UciOnPuschMap = ulmixTable("UciOnPuschMap")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:218
    enableOtaMap = ulmixTable("enableOtaMap")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:219
    puschIdentityMap = ulmixTable("puschIdentityMap")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:220
    enableUlRxBfMap = ulmixTable("enableUlRxBfMap")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:221
    earlyHarqDisableMap = ulmixTable("earlyHarqDisableMap")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:222
    harqProcessIdMap = ulmixTable("harqProcessIdMap")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:223
    srsRntiStartMap = ulmixTable("srsRntiStartMap")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:224
    ldpcFixMaxIterMap = ulmixTable("ldpcFixMaxIterMap")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:225
    DuplexModeMap = ulmixTable("DuplexModeMap")
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:226
    NallTest, __ = size(CFG, nargout=2)
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:227
    errCnt = 0
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:228
    detErr = 0
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:229
    nCuphyTV = 0
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:230
    nFapiTV = 0
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:231
    nComp = 0
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:232
    if isnumeric(caseSet):
        caseSetStr = num2str(caseSet)
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:235
    else:
        caseSetStr = copy(caseSet)
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:237

    fprintf(
        "ULMIX: genTV = %d, testCompliance = %d, caseSet = %s",
        genTV,
        testCompliance,
        caseSetStr,
    )
    fprintf("\nTC#  slotIdx cell  prach  pucch  pusch   srs\n")
    fprintf("--------------------------------------------\n")
    for n in arange(1, NallTest).reshape(-1):
        testAlloc = struct()
        # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:244
        testAlloc.dl = copy(0)
        # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:245
        testAlloc.ul = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:246
        idxSet = copy(n)
        # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:247
        caseNum = CFG[idxSet, 1]
        # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:248
        slotIdx = CFG[idxSet, 2]
        # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:249
        if ismember(caseNum, TcToTest) and (mod(caseNum, subSetMod(2)) == subSetMod(1)):
            _seed_ulmix_case_rng(caseNum)
            SysPar = initSysPar(testAlloc)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:275
            SysPar.SimCtrl.relNum = copy(relNum)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:276
            SysPar.SimCtrl.N_frame = copy(1)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:277
            nCuphyTV, nFapiTV = _configure_ulmix_tv_output(
                genTV=genTV,
                caseNum=caseNum,
                TcFapiOnly=TcFapiOnly,
                SysPar=SysPar,
                slotIdx=slotIdx,
                disabled_TC=disabled_TC,
                nCuphyTV=nCuphyTV,
                nFapiTV=nFapiTV,
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:300
            # FAPI override for negative test cases
            _configure_ulmix_negative_pdu_fields(caseNum, SysPar)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:327
            # config algSel
            _configure_ulmix_subslot_algorithm(algSel, SysPar)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:338
            # config Carrier
            # mu N_grid_size_mu N_ID_CELL Nant_gNB Nant_UE
            idxCfg = CFG[n, 3]
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:345
            SysPar.carrier.mu = copy(CFG_Cell[idxCfg, 1])
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:346
            SysPar.carrier.N_grid_size_mu = copy(CFG_Cell[idxCfg, 2])
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:347
            _configure_ulmix_carrier_identity(
                SysPar=SysPar,
                CFG_Cell=CFG_Cell,
                idxCfg=idxCfg,
                caseNum=caseNum,
                MIMO_64TR_TC=MIMO_64TR_TC,
                CellIdxInPatternMap=CellIdxInPatternMap,
                negative_TC=negative_TC,
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:488
            _configure_ulmix_carrier_ports(
                SysPar=SysPar,
                CFG_Cell=CFG_Cell,
                idxCfg=idxCfg,
                DuplexModeMap=DuplexModeMap,
                caseNum=caseNum,
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:507
            # PRACH
            cfg = CFG[idxSet, 4]
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:511
            _configure_ulmix_prach_allocations(
                VARY_PRB_NUM, cfg, CFG_PRACH, SysPar, caseNum
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:540
            # HARQ TC
            _configure_ulmix_prach_ue_dependencies(caseNum, SysPar)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:564
            testAlloc.prach = copy(length(cfg))
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:567
            _configure_ulmix_prach_static_beams(
                PrachBeamIdxMap=PrachBeamIdxMap,
                caseNum=caseNum,
                SysPar=SysPar,
                MIMO_64TR_TC=MIMO_64TR_TC,
                beamIdx_prach_static=beamIdx_prach_static,
                CFG=CFG,
                idxSet=idxSet,
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:603
            cfg = CFG[idxSet, 5]
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:607
            testAlloc.pucch = copy(0)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:608
            totNumUe = 0
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:609
            totNumUe = _configure_ulmix_pucch_allocations(
                cfg, CFG_PUCCH, caseNum, CellIdxInPatternMap, SysPar, totNumUe
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:842
            # negative test case - adding duplicate RNTI values
            _finalize_ulmix_pucch_allocations(
                caseNum=caseNum,
                SysPar=SysPar,
                testAlloc=testAlloc,
                totNumUe=totNumUe,
                CFG=CFG,
                idxSet=idxSet,
                MIMO_64TR_TC=MIMO_64TR_TC,
                beamIdx_pucch_static=beamIdx_pucch_static,
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:873
            cfg = CFG[idxSet, 6]
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:877
            Chan0 = SysPar.Chan[1]
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:878
            _configure_ulmix_pusch_receiver_controls(
                caseNum=caseNum,
                SysPar=SysPar,
                enableOtaMap=enableOtaMap,
                MIMO_64TR_TC=MIMO_64TR_TC,
                earlyHarqDisableMap=earlyHarqDisableMap,
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:915
            SysPar = _configure_ulmix_pusch_allocations(
                VARY_PRB_NUM,
                cfg,
                CFG_PUSCH,
                caseNum,
                CellIdxInPatternMap,
                puschDynamicBfMap,
                puschIdentityMap,
                harqProcessIdMap,
                ldpcFixMaxIterMap,
                UciOnPuschMap,
                Chan0,
                SysPar,
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1510
            testAlloc.pusch = copy(length(cfg))
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1513
            final_fronthaul_port = _ulmix_final_pusch_fronthaul_port(
                caseNum, CFG, idxSet, CFG_PUSCH, CFG_PUCCH, CFG_PRACH, idxCfg
            )
            _finalize_ulmix_pusch_allocations(
                caseNum,
                SysPar,
                MIMO_64TR_TC,
                beamIdx_pusch_dynamic,
                beamIdx_pusch_static,
                final_fronthaul_port,
                puschDynamicBfMap,
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1559
            # --------- START unpack SRS config
            totNumUe = 0
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1564
            # currenly only one SRS config per TV
            cfg = CFG[idxSet, 7]
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1566
            totNumUe = _configure_ulmix_srs_allocations(
                cfg=cfg,
                CFG_SRS=CFG_SRS,
                SysPar=SysPar,
                USAGE_CODEBOOK=USAGE_CODEBOOK,
                caseNum=caseNum,
                MIMO_64TR_TC=MIMO_64TR_TC,
                USAGE_BEAM_MGMT=USAGE_BEAM_MGMT,
                totNumUe=totNumUe,
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1647
            _configure_ulmix_srs_rnti_start(srsRntiStartMap, caseNum, SysPar)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1652
            testAlloc.srs = copy(totNumUe)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1656
            # update testAlloc from all channels
            SysPar = _finalize_ulmix_system_allocations(
                testAlloc=testAlloc,
                caseNum=caseNum,
                MIMO_64TR_TC=MIMO_64TR_TC,
                SysPar=SysPar,
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1690
            if ismember(caseNum, concat([arange(550, 589)])):
                _configure_ulmix_harq_radio_channels(SysPar, caseNum)
                # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1709
                if strcmp(caseSet, "harq"):
                    _configure_and_write_ulmix_harq_yaml(caseNum, SysPar)
                    continue
                else:
                    _reset_ulmix_single_slot_harq_state(SysPar)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1775
            elif ismember(caseNum, concat([arange(2864, 2895)])):
                for idx in arange(1, SysPar.SimCtrl.N_UE).reshape(-1):
                    SysPar.Chan[idx].SNR = copy(6 + dot(3, (idx - 1)))
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1779
            # enable UL Rx BF for selected MIMO 64TR TCs
            # column G patterns: nrSim 90624 and perf pattern 69, 69a, 69b, 69c, 69d
            # column H patterns: nrSim 90626 and perf pattern 71
            # column G patterns: nrSim 90627 and perf pattern 73, 40 MHz
            # column G patterns: nrSim 90629 and perf pattern 75, 100 MHz, 64 UEs per TTI
            # column I patterns: nrSim 90638 and perf pattern 77, 100 MHz
            # Ph4 column B patterns: nrSim 90640 and perf pattern 79, 100 MHz
            # 25-3 column B patterns: nrSim 90644~90647 and perf pattern 81a, 81b, 81c, 81d, 100 MHz
            # 25-3 column D pattern: nrSim 90662, 100 MHz
            # 25-3 column E pattern: nrSim 90648/90657, 100 MHz
            # 25-3 column G patterns: nrSim 90649~90652 and perf pattern 83a, 83b, 83c, 83d, 100 MHz
            # Ph4 column B patterns nrSim 90653, srsPrgSize = 4 and bfwPrgSize = 16, 100 MHz
            # Ph4 column B patterns nrSim 90654, srsPrgSize = 2 and bfwPrgSize = 16, 100 MHz
            # 64TR MU-MIMO realistic traffic with Center/Middle/Edge, 100 MHz heavy
            # 64TR MU-MIMO realistic traffic with Center/Middle/Edge, 100 MHz light
            _configure_ulmix_uplink_receive_beamforming(
                caseNum, enableUlRxBfMap, SysPar
            )
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1802
            _configure_ulmix_negative_channel_snr(caseNum, SysPar)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1812
            # save final SysPar passed to nrSimulator into Cfg_<TC#>.yaml
            _write_ulmix_system_yaml(SysPar, caseNum)
            SysPar, UE, gNB = nrSimulator(SysPar, nargout=3)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1826
            SimCtrl = SysPar.SimCtrl
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1827
            printFlag = 0
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1829
            errFlag = checkDetError(testAlloc, SimCtrl, printFlag)
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1830
            detErr = detErr + errFlag
            # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1831
            _report_ulmix_case_diagnostics(
                errFlag=errFlag,
                CFG=CFG,
                idxSet=idxSet,
                SimCtrl=SimCtrl,
                SysPar=SysPar,
                gNB=gNB,
            )
        # explicitly clear SysPar, UE, gNB to release memory
        SysPar = []
        # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1861
        # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1861
        gNB = []
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1861

    fprintf("--------------------------------------------\n")
    fprintf(
        "Total cuPHY TV generated = %d, total FAPI TV generated = %d, det-FAIL = %d, \n\n",
        nCuphyTV,
        nFapiTV,
        detErr,
    )
    toc
    fprintf("\n")
    return nComp, errCnt, nCuphyTV, nFapiTV, detErr


if __name__ == "__main__":
    pass


@function
def getLargestTvNum(CFG=None, threshold=None, *args, **kwargs):

    allTvNums = cell2mat(CFG(arange(), 1))
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1872
    largestTvNum = concat(
        [max(allTvNums(allTvNums < threshold)), max(allTvNums(allTvNums >= threshold))]
    )
    # 5GModel/nr_matlab/test/testCompGenTV_ulmix.m:1873
    fprintf(
        "The largest TV number in the current ULMIX CFG < %d is: %d \n",
        threshold,
        largestTvNum(1),
    )
    fprintf(
        "The largest TV number in the current ULMIX CFG >= %d is: %d \n",
        threshold,
        largestTvNum(2),
    )
    return largestTvNum


if __name__ == "__main__":
    pass


def buildSysParForUlmixCaseLive(
    case_num, *, relNum=10000, algSel=None, VARY_PRB_NUM=-1
):
    """Execute MATLAB's configuration branches and return at nrSimulator."""
    take_captured_syspar_if_any()
    token = select_cfg_case(int(case_num))
    try:
        _translated_testCompGenTV_ulmix(
            int(case_num),
            "genTV",
            matlabarray([0, 1]),
            int(relNum),
            struct() if algSel is None else smop_value(algSel),
            int(VARY_PRB_NUM),
        )
    except ConfigurationCaptured:
        pass
    finally:
        reset_cfg_case(token)
    return normalize_ulmix_syspar(take_captured_syspar())


def buildHarqSysParForUlmixCaseLive(
    case_num, *, relNum=10000, algSel=None, VARY_PRB_NUM=-1
):
    """Execute MATLAB's HARQ branch and capture its emitted configuration."""
    take_captured_syspar_if_any()
    token = select_cfg_case(int(case_num))
    try:
        _translated_testCompGenTV_ulmix(
            "harq",
            "genTV",
            matlabarray([0, 1]),
            int(relNum),
            struct() if algSel is None else smop_value(algSel),
            int(VARY_PRB_NUM),
        )
    finally:
        reset_cfg_case(token)
    return normalize_ulmix_syspar(take_captured_syspar())


def take_captured_syspar_if_any() -> None:
    try:
        take_captured_syspar()
    except RuntimeError:
        pass


__all__ = ["buildHarqSysParForUlmixCaseLive", "buildSysParForUlmixCaseLive"]
