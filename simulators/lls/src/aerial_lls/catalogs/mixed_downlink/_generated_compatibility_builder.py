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

"""Private MATLAB-compatible DLMIX pre-simulation builder.

Originally translated with SMOP; the historical live-builder generator was not
retained in this source tree. Maintain this Python compatibility engine as
described in ``docs/lls_complexity.md``, preserving MATLAB source mappings.
Declarative ``CFG_*`` tables are loaded separately; final ``SysPar`` snapshots
are validation oracles only.
"""

# Generated with SMOP  0.41
from aerial_lls.catalogs._diagnostics import _plot_mixed_time_frequency_grid
from aerial_lls.catalogs.mixed_downlink.live_support import (
    MAPS as MAPS,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    NA as NA,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    TABLES as TABLES,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    Any as Any,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    ConfigurationCaptured as ConfigurationCaptured,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    ContextVar as ContextVar,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    Mapping as Mapping,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    MatlabMap as MatlabMap,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    MatlabRngStream as MatlabRngStream,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    MatlabStruct as MatlabStruct,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    Path as Path,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    WriteYaml as WriteYaml,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    abs as abs,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    all as all,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    annotations as annotations,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    any as any,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    arange as arange,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    assert_ as assert_,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    bin2dec as bin2dec,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    builtins as builtins,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    ceil as ceil,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    cell as cell,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    cell2mat as cell2mat,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    cellarray as cellarray,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    cellfun as cellfun,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    cellstr as cellstr,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    cfgCsirs as cfgCsirs,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    cfgCsirsType as cfgCsirsType,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    cfgPdcch as cfgPdcch,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    cfgPdsch as cfgPdsch,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    cfgPrach as cfgPrach,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    cfgSsb as cfgSsb,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    char as char,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    clc as clc,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    concat as concat,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    containers as containers,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    contains as contains,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    copy as copy,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    copyfile as copyfile,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    deal as deal,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    deepcopy as deepcopy,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    disp as disp,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    dlmixTable as dlmixTable,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    dot as dot,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    eig as eig,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    end as end,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    eps as eps,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    error as error,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    exist as exist,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    exp as exp,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    false as false,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    fflush as fflush,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    fft2 as fft2,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    filesep as filesep,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    find as find,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    findDmrsSymbPos as findDmrsSymbPos,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    fix as fix,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    flatten_cell as flatten_cell,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    floor as floor,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    fopen as fopen,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    fprintf as fprintf,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    fullfile as fullfile,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    function as function,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    gamma as gamma,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    getCsirsConfig as getCsirsConfig,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    inf as inf,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    initSysPar as initSysPar,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    intersect as intersect,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    inv as inv,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    isa as isa,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    iscell as iscell,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    iscellstr as iscellstr,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    ischar as ischar,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    isempty as isempty,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    isequal as isequal,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    isfield as isfield,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    ismatrix as ismatrix,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    ismember as ismember,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    isnumeric as isnumeric,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    isreal as isreal,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    isscalar as isscalar,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    isvector as isvector,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    isvector_or_scalar as isvector_or_scalar,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    length as length,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    load as load,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    log as log,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    log10 as log10,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    logical_and as logical_and,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    logical_not as logical_not,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    logical_or as logical_or,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    lru_cache as lru_cache,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    matlabarray as matlabarray,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    max as max,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    min as min,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    mkdir as mkdir,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    mod as mod,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    multiply as multiply,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    ndims as ndims,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    np as np,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    nrSimulator as nrSimulator,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    num2str as num2str,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    numel as numel,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    numpy as numpy,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    ones as ones,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    os as os,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    perf_pattern_tv_table as perf_pattern_tv_table,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    perfPatternTvYaml as perfPatternTvYaml,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    print_usage as print_usage,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    prod as prod,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    qr as qr,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    rand as rand,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    randn as randn,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    ravel as ravel,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    rbgIdx2rbMap as rbgIdx2rbMap,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    repelem as repelem,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    repmat as repmat,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    reset_cfg_case as reset_cfg_case,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    reshape as reshape,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    rng as rng,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    roots as roots,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    round as round,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    rows as rows,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    schur as schur,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    select_cfg_case as select_cfg_case,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    set_launch_output_dir as set_launch_output_dir,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    setdiff as setdiff,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    setfield as setfield,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    shared as shared,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    shutil as shutil,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    size as size,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    size_equal as size_equal,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    sort as sort,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    sprintf as sprintf,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    sqrt as sqrt,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    stderr as stderr,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    stdin as stdin,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    stdout as stdout,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    strcat as strcat,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    strcmp as strcmp,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    string as string,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    strread as strread,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    strrep as strrep,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    struct as struct,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    sum as sum,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    sys as sys,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    take_captured_syspar as take_captured_syspar,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    tic as tic,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    time as time,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    toc as toc,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    toupper as toupper,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    true as true,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    unique as unique,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    unittest as unittest,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    version as version,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    warning as warning,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
    warnings as warnings,
)
from aerial_lls.catalogs.mixed_downlink.live_support import (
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


_DLMIX_SSB_CELL_ID_OFFSETS = (
    (130, 137, 4),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:301
    (140, 147, 4),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:303
    (148, 171, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:305
    (172, 195, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:307
    (196, 219, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:309
    (220, 243, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:311
    (244, 291, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:313
    (292, 387, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:315
    (388, 483, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:317
    (1000, 1015, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:319
    (1016, 1111, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:321
    (1112, 1207, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:323
    (1208, 1303, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:325
    (1304, 1351, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:327
    (1352, 1383, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:329
    (1384, 1415, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:331
    (1416, 1479, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:333
    (1480, 1527, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:335
    (1528, 1559, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:337
    (1560, 1583, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:339
    (1584, 1615, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:341
    (1616, 1639, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:343
    (1640, 1687, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:345
    (1688, 1711, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:347
    (1712, 1743, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:349
    (1744, 1807, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:351
    (1808, 1855, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:353
    (1856, 1903, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:355
    (1904, 1927, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:357
    (1928, 1975, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:359
    (1976, 1999, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:361
    (2000, 2063, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:363
    (2064, 2111, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:365
    (2144, 2167, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:367
    (2168, 2215, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:369
    (2216, 2263, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:371
    (2264, 2287, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:373
    (2288, 2335, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:375
    (2336, 2359, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:377
    (2360, 2407, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:379
    (2512, 2591, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:381
    (2592, 2671, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:383
    (2672, 2719, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:385
    (2720, 2767, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:387
    (2768, 2803, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:389
    (2804, 2827, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:391
    (2828, 2875, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:393
    (2876, 2911, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:395
    (2912, 2935, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:397
    (2936, 3079, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:399
    (3080, 3159, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:401
    (3160, 3399, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:403
    (3400, 3719, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:405
    (3720, 4039, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:407
    (4040, 4439, 20),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:409
    (4440, 4759, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:411
    (4760, 5159, 20),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:413
    (5160, 5479, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:415
    (5480, 5879, 20),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:417
    (6032, 6351, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:419
    (6352, 6751, 20),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:421
    (5960, 6031, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:423
    (6752, 7071, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:425
    (7072, 7471, 20),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:427
    (7872, 8271, 20),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:429
)


def _apply_dlmix_ssb_cell_id_offset(sys_par, case_number, base_cell_id) -> None:
    """Apply the first matching authored SSB case-range cell-identity offset."""

    for first_case, last_case, period in _DLMIX_SSB_CELL_ID_OFFSETS:
        if ismember(case_number, concat([arange(first_case, last_case)])):
            sys_par.carrier.N_ID_CELL = copy(
                base_cell_id + mod(case_number - first_case, period)
            )
            return


def _apply_dlmix_ssb_cell_id_overrides(
    SysPar, caseNum, CFG_SSB, idxCfg, MIMO_64TR_TC, CellIdxInPatternMap
) -> None:
    """Apply fixed, high-case and mapped cell identities in authored order."""

    if ismember(caseNum, concat([arange(130, 135)])):
        SysPar.carrier.N_ID_CELL = copy(41)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:433
    elif caseNum == 140:
        SysPar.carrier.N_ID_CELL = copy(40)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:435
    elif caseNum == 141:
        SysPar.carrier.N_ID_CELL = copy(41)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:437
    elif caseNum == 142:
        SysPar.carrier.N_ID_CELL = copy(42)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:439
    elif caseNum == 143:
        SysPar.carrier.N_ID_CELL = copy(43)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:441
    elif caseNum == 144:
        SysPar.carrier.N_ID_CELL = copy(44)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:443
    if ismember(caseNum, concat([arange(150, 189), MIMO_64TR_TC])) and logical_not(
        CellIdxInPatternMap.isKey(caseNum)
    ):
        SysPar.carrier.N_ID_CELL = copy(41)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:447
    if ismember(caseNum, concat([arange(20200, 20399)])):
        SysPar.carrier.N_ID_CELL = copy(41 + floor((caseNum - 20200) / 20))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:451
    if ismember(caseNum, concat([arange(20000, 20199)])):
        SysPar.carrier.N_ID_CELL = copy(41 + floor((caseNum - 20000) / 40))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:455
    if ismember(caseNum, concat([arange(20400, 20459)])):
        SysPar.carrier.N_ID_CELL = copy(41 + floor((caseNum - 20400) / 20))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:459
    if ismember(caseNum, concat([arange(20460, 20519)])):
        SysPar.carrier.N_ID_CELL = copy(41 + floor((caseNum - 20460) / 20))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:463
    if CellIdxInPatternMap.isKey(caseNum):
        SysPar.carrier.N_ID_CELL = copy(
            CFG_SSB[idxCfg, 2] + CellIdxInPatternMap(caseNum)
        )


# 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:467


def _apply_dlmix_ssb_resource_layout(SysPar, CFG_SSB, idxCfg) -> None:
    """Apply authored SSB timing, frequency and active-block layout."""

    SysPar.ssb.n_hf = copy(CFG_SSB[idxCfg, 3])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:471
    SysPar.ssb.L_max = copy(CFG_SSB[idxCfg, 4])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:472
    SysPar.ssb.ssbSubcarrierOffset = copy(CFG_SSB[idxCfg, 5])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:473
    SysPar.ssb.SsbOffsetPointA = copy(CFG_SSB[idxCfg, 6])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:474
    SysPar.carrier.SFN_start = copy(CFG_SSB[idxCfg, 7])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:475
    if SysPar.ssb.L_max == 8:
        SysPar.ssb.symIdxInFrame = copy(concat([2, 8, 16, 22, 30, 36, 44, 50]))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:477
    elif SysPar.ssb.L_max == 4:
        SysPar.ssb.symIdxInFrame = copy(concat([2, 8, 16, 22]))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:479
    if iscell(CFG_SSB[idxCfg, 8]):
        blockIdx = cell2mat(CFG_SSB[idxCfg, 8])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:482
    else:
        blockIdx = CFG_SSB[idxCfg, 8]
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:484
    SysPar.ssb.ssbBitMap = copy(zeros(1, 8))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:486
    SysPar.ssb.ssbBitMap[blockIdx + 1] = 1


# 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:487


def _apply_dlmix_ssb_beamforming(
    SysPar, caseNum, SsbBeamIdxMap, beamIdx_ssb_static
) -> None:
    """Apply mapped or precoder-derived SSB beam interfaces and indices."""

    if SsbBeamIdxMap.isKey(caseNum):
        beam_idx = SsbBeamIdxMap(caseNum) + beamIdx_ssb_static(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:491
        SysPar.ssb.prcdBf_vec = copy(zeros(1, length(beam_idx)))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:492
        for i in arange(1, length(beam_idx)).reshape(-1):
            SysPar.ssb = copy(
                setfield(SysPar.ssb, "digBFInterfaces_" + string(i - 1), 1)
            )
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:494
            SysPar.ssb = copy(
                setfield(SysPar.ssb, "beamIdx_" + string(i - 1), beam_idx(i))
            )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:495
    else:
        start_beam_idx = beamIdx_ssb_static(1) - 1
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:498
        for idxSsb in arange(1, length(SysPar.ssb.prcdBf_vec)).reshape(-1):
            digBFInterfaces = 1
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:500
            if 0 == SysPar.ssb.prcdBf_vec(idxSsb):
                digBFInterfaces = 1
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:503
            elif ismember(SysPar.ssb.prcdBf_vec(idxSsb), [1, 2, 5, 6]):
                digBFInterfaces = 2
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:505
            elif ismember(SysPar.ssb.prcdBf_vec(idxSsb), [3, 4, 7, 8, 9, 10, 11, 12]):
                digBFInterfaces = 4
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:507
            else:
                error("prcdBf is not supported ... \n")
            SysPar.ssb = copy(
                setfield(
                    SysPar.ssb, "digBFInterfaces_" + string(idxSsb - 1), digBFInterfaces
                )
            )
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:511
            SysPar.ssb = copy(
                setfield(
                    SysPar.ssb,
                    "beamIdx_" + string(idxSsb - 1),
                    start_beam_idx + concat([arange(1, digBFInterfaces)]),
                )
            )
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:512
            start_beam_idx = start_beam_idx + digBFInterfaces


# 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:513


def _apply_dlmix_sequential_dci_fields(
    SysPar, CFG_PDCCH, idxCfg, idxDLUL, idxPdcch, idx_dci, cceIdx
):
    """Set DCI fields using the case-wide DCI counter; return aggregation."""
    if length(CFG_PDCCH[idxCfg, 13]) == 1:
        SysPar.pdcch[idxDLUL].DCI[idxPdcch].RNTI = copy(
            CFG_PDCCH[idxCfg, 13][1] + idx_dci
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:575
    else:
        SysPar.pdcch[idxDLUL].DCI[idxPdcch].RNTI = copy(CFG_PDCCH[idxCfg, 13][idxPdcch])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:577
    if length(CFG_PDCCH[idxCfg, 14]) == 1:
        SysPar.pdcch[idxDLUL].DCI[idxPdcch].ScramblingId = copy(
            CFG_PDCCH[idxCfg, 14][1]
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:580
    else:
        SysPar.pdcch[idxDLUL].DCI[idxPdcch].ScramblingId = copy(
            CFG_PDCCH[idxCfg, 14][idxPdcch]
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:582
    if length(CFG_PDCCH[idxCfg, 15]) == 1:
        SysPar.pdcch[idxDLUL].DCI[idxPdcch].ScramblingRNTI = copy(
            CFG_PDCCH[idxCfg, 15][1] + idx_dci
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:585
    else:
        SysPar.pdcch[idxDLUL].DCI[idxPdcch].ScramblingRNTI = copy(
            CFG_PDCCH[idxCfg, 15][idx_dci]
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:587
    if length(CFG_PDCCH[idxCfg, 16]) == 1:
        aggrLVal = CFG_PDCCH[idxCfg, 16][1]
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:590
        SysPar.pdcch[idxDLUL].DCI[idxPdcch].AggregationLevel = copy(aggrLVal)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:591
    else:
        aggrLVal = CFG_PDCCH[idxCfg, 16][idxPdcch]
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:593
        SysPar.pdcch[idxDLUL].DCI[idxPdcch].AggregationLevel = copy(aggrLVal)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:594
    if length(CFG_PDCCH[idxCfg, 17]) == 1:
        SysPar.pdcch[idxDLUL].DCI[idxPdcch].PayloadSizeBits = copy(
            CFG_PDCCH[idxCfg, 17][1]
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:597
    else:
        SysPar.pdcch[idxDLUL].DCI[idxPdcch].PayloadSizeBits = copy(
            CFG_PDCCH[idxCfg, 17][idxPdcch]
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:599
    if length(CFG_PDCCH[idxCfg, 17]) == 1:
        SysPar.pdcch[idxDLUL].DCI[idxPdcch].Payload = copy(
            round(rand(1, CFG_PDCCH[idxCfg, 17][1]))
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:602
    else:
        SysPar.pdcch[idxDLUL].DCI[idxPdcch].Payload = copy(
            round(rand(1, CFG_PDCCH[idxCfg, 17][idxPdcch]))
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:604
    SysPar.pdcch[idxDLUL].DCI[idxPdcch].cceIndex = copy(cceIdx)
    return aggrLVal


def _apply_dlmix_indexed_dci_fields(SysPar, CFG_PDCCH, idxCfg, idx, idxDCI) -> None:
    """Set DCI fields and CCE placement using the index within its CORESET."""
    if length(CFG_PDCCH[idxCfg, 13]) == 1:
        SysPar.pdcch[idx].DCI[idxDCI].RNTI = copy(CFG_PDCCH[idxCfg, 13][1] + idxDCI - 1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:639
    else:
        SysPar.pdcch[idx].DCI[idxDCI].RNTI = copy(CFG_PDCCH[idxCfg, 13][idxDCI])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:641
    if length(CFG_PDCCH[idxCfg, 14]) == 1:
        SysPar.pdcch[idx].DCI[idxDCI].ScramblingId = copy(
            CFG_PDCCH[idxCfg, 14][1] + idxDCI - 1
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:645
    else:
        SysPar.pdcch[idx].DCI[idxDCI].ScramblingId = copy(CFG_PDCCH[idxCfg, 14][idxDCI])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:647
    if length(CFG_PDCCH[idxCfg, 15]) == 1:
        SysPar.pdcch[idx].DCI[idxDCI].ScramblingRNTI = copy(
            CFG_PDCCH[idxCfg, 15][1] + idxDCI - 1
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:651
    else:
        SysPar.pdcch[idx].DCI[idxDCI].ScramblingRNTI = copy(
            CFG_PDCCH[idxCfg, 15][idxDCI]
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:653
    if length(CFG_PDCCH[idxCfg, 16]) == 1:
        SysPar.pdcch[idx].DCI[idxDCI].AggregationLevel = copy(CFG_PDCCH[idxCfg, 16][1])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:657
    else:
        SysPar.pdcch[idx].DCI[idxDCI].AggregationLevel = copy(
            CFG_PDCCH[idxCfg, 16][idxDCI]
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:659
    if length(CFG_PDCCH[idxCfg, 17]) == 1:
        SysPar.pdcch[idx].DCI[idxDCI].PayloadSizeBits = copy(CFG_PDCCH[idxCfg, 17][1])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:663
    else:
        SysPar.pdcch[idx].DCI[idxDCI].PayloadSizeBits = copy(
            CFG_PDCCH[idxCfg, 17][idxDCI]
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:665
    if length(CFG_PDCCH[idxCfg, 17]) == 1:
        SysPar.pdcch[idx].DCI[idxDCI].Payload = copy(
            round(rand(1, CFG_PDCCH[idxCfg, 17][1]))
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:669
    else:
        SysPar.pdcch[idx].DCI[idxDCI].Payload = copy(
            round(rand(1, CFG_PDCCH[idxCfg, 17][idxDCI]))
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:671
    if ismember(
        idxCfg,
        concat(
            [
                3,
                4,
                6,
                7,
                8,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
                59,
                60,
            ]
        ),
    ):
        SysPar.pdcch[idx].DCI[idxDCI].cceIndex = copy(idxDCI - 1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:675
        SysPar.pdcch[idx].forceCceIndex = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:676
    # HARQ TC
    if ismember(idxCfg, concat([arange(25, 52)])):
        aggL = cell2mat(CFG_PDCCH[idxCfg, 16])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:681
        SysPar.pdcch[idx].DCI[idxDCI].cceIndex = copy(sum(aggL(arange(1, idxDCI - 1))))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:682
        SysPar.pdcch[idx].forceCceIndex = copy(1)


def _populate_dlmix_aggregated_pdcch(
    SysPar, caseNum, cfg, CFG_PDCCH, testAlloc
) -> None:
    """Populate merged CORESETs and maintain the case-wide DCI count."""
    mapZeros = zeros(1, 14)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:531
    idx_dci = 0
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:532
    idx_ue_cur = 0
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:533
    for idxDLUL in arange(1, length(cfg)).reshape(-1):
        idxCfg = find(
            cellfun(lambda x=None: isequal(x, cfg[idxDLUL]), CFG_PDCCH(arange(), 1))
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:535
        aggL = cell2mat(CFG_PDCCH[idxCfg, 16])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:536
        nPdcch = length(aggL)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:537
        SysPar.pdcch[idxDLUL] = cfgPdcch()
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:538
        SysPar.pdcch[idxDLUL].BWPSize = copy(CFG_PDCCH[idxCfg, 2])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:539
        SysPar.pdcch[idxDLUL].BWPStart = copy(CFG_PDCCH[idxCfg, 3])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:540
        SysPar.pdcch[idxDLUL].StartSymbolIndex = copy(CFG_PDCCH[idxCfg, 4])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:541
        SysPar.pdcch[idxDLUL].DurationSymbols = copy(CFG_PDCCH[idxCfg, 5])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:542
        SysPar.pdcch[idxDLUL].coresetIdx = copy(CFG_PDCCH[idxCfg, 6] + idxDLUL - 1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:543
        SysPar.pdcch[idxDLUL].CceRegMappingType = copy(CFG_PDCCH[idxCfg, 7])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:544
        SysPar.pdcch[idxDLUL].RegBundleSize = copy(CFG_PDCCH[idxCfg, 8])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:545
        SysPar.pdcch[idxDLUL].InterleaverSize = copy(CFG_PDCCH[idxCfg, 9])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:546
        SysPar.pdcch[idxDLUL].ShiftIndex = copy(CFG_PDCCH[idxCfg, 10])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:547
        SysPar.pdcch[idxDLUL].numDlDci = copy(nPdcch)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:548
        SysPar.pdcch[idxDLUL].isCSS = copy(CFG_PDCCH[idxCfg, 12])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:549
        SysPar.pdcch[idxDLUL].forceCceIndex = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:550
        if ismember(
            idxCfg,
            concat(
                [
                    arange(25, 38),
                    53,
                    55,
                    57,
                    61,
                    63,
                    64,
                    66,
                    67,
                    69,
                    70,
                    72,
                    73,
                    75,
                    80,
                    81,
                    83,
                    84,
                    86,
                    89,
                    90,
                    92,
                    94,
                    95,
                ]
            ),
        ):
            SysPar.pdcch[idxDLUL].dciUL = copy(0)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:552
        elif ismember(
            idxCfg,
            concat(
                [arange(39, 52), 54, 56, 58, 62, 65, 68, 71, 74, 82, 85, 88, 91, 93]
            ),
        ):
            SysPar.pdcch[idxDLUL].dciUL = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:554
        ofdmSymbolIdx = SysPar.pdcch[idxDLUL].StartSymbolIndex + (
            arange(0, SysPar.pdcch[idxDLUL].DurationSymbols - 1)
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:556
        if ismember(caseNum, arange(7640, 7711)):
            coresetMapMerged = cell2mat(CFG_PDCCH[idxCfg, 18])
        else:
            coresetMapMerged = zeros(1, max(mapZeros(ofdmSymbolIdx + 1)))
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:558
            for idxPdcch in arange(1, nPdcch).reshape(-1):
                coresetMapMerged = concat([coresetMapMerged, ones(1, aggL(idxPdcch))])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:560
            if nPdcch > 0:
                mapZeros[ofdmSymbolIdx + 1] = max(mapZeros(ofdmSymbolIdx + 1)) + sum(
                    aggL
                )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:563
        SysPar.pdcch[idxDLUL].coresetMap = copy(coresetMapMerged)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:565
        SysPar.pdcch[idxDLUL].idxUE = copy(idx_ue_cur + (arange(0, nPdcch - 1)))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:566
        idx_ue_cur = idx_ue_cur + nPdcch
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:567
        DCI = SysPar.pdcch[idxDLUL].DCI[1]
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:568
        SysPar.pdcch[idxDLUL].DCI = cellarray()
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:569
        cceIdx = 0
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:570
        for idxPdcch in arange(1, nPdcch).reshape(-1):
            idx_dci = idx_dci + 1
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:572
            SysPar.pdcch[idxDLUL].DCI[idxPdcch] = copy(DCI)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:573
            aggrLVal = _apply_dlmix_sequential_dci_fields(
                SysPar=SysPar,
                CFG_PDCCH=CFG_PDCCH,
                idxCfg=idxCfg,
                idxDLUL=idxDLUL,
                idxPdcch=idxPdcch,
                idx_dci=idx_dci,
                cceIdx=cceIdx,
            )
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:606
            cceIdx = cceIdx + aggrLVal
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:607
    testAlloc.pdcch = copy(length(cfg))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:610
    testAlloc.pdcchTotalDci = copy(idx_dci)


def _populate_dlmix_indexed_pdcch(SysPar, caseNum, cfg, CFG_PDCCH, testAlloc) -> None:
    """Populate independently indexed CORESETs and their local DCI sequences."""
    for idx in arange(1, length(cfg)).reshape(-1):
        idxCfg = find(
            cellfun(lambda x=None: isequal(x, cfg[idx]), CFG_PDCCH(arange(), 1))
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:614
        SysPar.pdcch[idx] = cfgPdcch()
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:615
        SysPar.pdcch[idx].BWPSize = copy(CFG_PDCCH[idxCfg, 2])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:617
        SysPar.pdcch[idx].BWPStart = copy(CFG_PDCCH[idxCfg, 3])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:618
        SysPar.pdcch[idx].StartSymbolIndex = copy(CFG_PDCCH[idxCfg, 4])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:619
        SysPar.pdcch[idx].DurationSymbols = copy(CFG_PDCCH[idxCfg, 5])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:620
        SysPar.pdcch[idx].coresetIdx = copy(CFG_PDCCH[idxCfg, 6])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:621
        SysPar.pdcch[idx].CceRegMappingType = copy(CFG_PDCCH[idxCfg, 7])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:622
        SysPar.pdcch[idx].RegBundleSize = copy(CFG_PDCCH[idxCfg, 8])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:623
        SysPar.pdcch[idx].InterleaverSize = copy(CFG_PDCCH[idxCfg, 9])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:624
        SysPar.pdcch[idx].ShiftIndex = copy(CFG_PDCCH[idxCfg, 10])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:625
        SysPar.pdcch[idx].numDlDci = copy(CFG_PDCCH[idxCfg, 11])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:626
        SysPar.pdcch[idx].isCSS = copy(CFG_PDCCH[idxCfg, 12])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:627
        SysPar.pdcch[idx].coresetMap = copy(cell2mat(CFG_PDCCH[idxCfg, 18]))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:628
        SysPar.pdcch[idx].idxUE = copy(idx - 1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:629
        numDlDci = SysPar.pdcch[idx].numDlDci
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:630
        if ismember(caseNum, concat([arange(120, 128)])):
            SysPar.pdcch[idx].testModel = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:632
        DCI = SysPar.pdcch[idx].DCI[1]
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:634
        SysPar.pdcch[idx].DCI = cellarray()
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:635
        for idxDCI in arange(1, numDlDci).reshape(-1):
            SysPar.pdcch[idx].DCI[idxDCI] = copy(DCI)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:637
            _apply_dlmix_indexed_dci_fields(
                SysPar=SysPar,
                CFG_PDCCH=CFG_PDCCH,
                idxCfg=idxCfg,
                idx=idx,
                idxDCI=idxDCI,
            )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:683
        SysPar.pdcch[idx].dciUL = copy(mod(idx - 1, 2))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:687
        if ismember(idxCfg, concat([7, 11, 13, 15, 17, 19, 21, 23, 59])):
            SysPar.pdcch[idx].dciUL = copy(0)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:689
        if ismember(idxCfg, concat([8, 12, 14, 16, 18, 20, 22, 24, 60])):
            SysPar.pdcch[idx].dciUL = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:692
    testAlloc.pdcch = copy(length(cfg))


def _apply_dlmix_pdcch_beamforming(
    SysPar, caseNum, CFG, idxSet, MIMO_64TR_TC, beamIdx_pdcch_static
) -> None:
    """Assign PDCCH interfaces and sequential beams, then static-beam overrides."""
    pdcch_beam_idx = 1
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:700
    for idxUe in arange(1, length(SysPar.pdcch)).reshape(-1):
        for idxDCI in arange(1, SysPar.pdcch[idxUe].numDlDci).reshape(-1):
            digBFInterfaces = 1
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:703
            if 0 == SysPar.pdcch[idxUe].DCI[idxDCI].prcdBf:
                digBFInterfaces = SysPar.carrier.N_FhPort_DL
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:706
            elif ismember(SysPar.pdcch[idxUe].DCI[idxDCI].prcdBf, [1, 2, 5, 6]):
                digBFInterfaces = 2
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:708
            elif ismember(
                SysPar.pdcch[idxUe].DCI[idxDCI].prcdBf, [3, 4, 7, 8, 9, 10, 11, 12]
            ):
                digBFInterfaces = 4
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:710
            else:
                error("prcdBf is not supported ... \n")
            SysPar.pdcch[idxUe].DCI[idxDCI].digBFInterfaces = copy(digBFInterfaces)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:714
            SysPar.pdcch[idxUe].DCI[idxDCI].beamIdx = copy(
                repelem(pdcch_beam_idx, digBFInterfaces)
            )
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:715
            pdcch_beam_idx = pdcch_beam_idx + 1
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:716
    pdcch_cfg_idx = cell2mat(CFG[idxSet, 5])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:721
    if ismember(caseNum, concat([MIMO_64TR_TC])) or any(
        ismember(pdcch_cfg_idx, concat([59, 60]))
    ):
        beamIdx_static_offset = beamIdx_pdcch_static(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:724
        for idxUe in arange(1, length(SysPar.pdcch)).reshape(-1):
            for idxDCI in arange(1, SysPar.pdcch[idxUe].numDlDci).reshape(-1):
                digBFInterfaces = 1
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:727
                SysPar.pdcch[idxUe].DCI[idxDCI].digBFInterfaces = copy(digBFInterfaces)
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:728
                pdcch_beam_idx = beamIdx_static_offset + concat(
                    [arange(1, digBFInterfaces)]
                )
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:729
                SysPar.pdcch[idxUe].DCI[idxDCI].beamIdx = copy(
                    repelem(pdcch_beam_idx, digBFInterfaces)
                )
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:730
                beamIdx_static_offset = beamIdx_static_offset + digBFInterfaces


_DLMIX_PDSCH_CODING_OVERRIDES = (
    (321, 1930, 2, 1569),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:791
    (326, 1930, 2, 1793),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:795
    (327, 6580, 4, 8448),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:799
    (328, 8730, 6, 22547),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:803
    (335, 1930, 2, 1122),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:807
    (336, 6580, 4, 4227),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:811
    (337, 8730, 6, 15372),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:815
    (338, 9480, 8, 12297),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:819
    (339, 6580, 4, 7685),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:823
    (340, 8730, 6, 1953),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:827
    (347, 9480, 8, 22026),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:831
    (348, 9480, 8, 22026),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:835
    (349, 9480, 8, 22026),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:839
    (350, 9480, 8, 22026),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:843
    (351, 9480, 8, 22026),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:847
    (352, 9480, 8, 10247),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:851
    (353, 9480, 8, 33822),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:855
    (355, 1930, 2, 1697),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:859
    (359, 1930, 2, 2242),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:863
    (360, 6580, 4, 8448),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:867
    (361, 8730, 6, 22547),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:871
    (368, 9480, 8, 6661),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:875
    (369, 9480, 8, 6661),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:879
    (370, 9480, 8, 6661),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:883
    (371, 9480, 8, 6661),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:887
    (372, 9480, 8, 6661),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:891
    (373, 9480, 8, 3072),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:895
)


_DLMIX_PDSCH_SCRAMBLING_OFFSETS = (
    (130, 137, 4),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:973
    (140, 147, 4),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:975
    (148, 171, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:977
    (172, 195, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:979
    (196, 219, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:981
    (220, 243, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:983
    (244, 291, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:985
    (292, 387, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:987
    (388, 483, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:989
    (1000, 1015, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:991
    (1016, 1111, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:993
    (1112, 1207, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:995
    (1208, 1303, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:997
    (1304, 1351, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:999
    (1352, 1383, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1001
    (1384, 1415, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1003
    (1416, 1479, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1005
    (1480, 1527, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1007
    (1528, 1559, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1009
    (1560, 1583, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1011
    (1584, 1615, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1013
    (1616, 1639, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1015
    (1416, 1479, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1017
    (1688, 1711, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1019
    (1712, 1743, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1021
    (1744, 1807, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1023
    (1808, 1855, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1025
    (1856, 1903, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1027
    (1904, 1927, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1029
    (1928, 1975, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1031
    (1976, 1999, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1033
    (2000, 2063, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1035
    (2064, 2111, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1037
    (2144, 2167, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1039
    (2168, 2215, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1041
    (2216, 2263, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1043
    (2264, 2287, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1045
    (2288, 2335, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1047
    (2336, 2359, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1049
    (2360, 2407, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1051
    (2512, 2591, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1053
    (2592, 2671, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1055
    (2672, 2719, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1057
    (2720, 2767, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1059
    (2768, 2803, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1061
    (2804, 2827, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1063
    (2828, 2875, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1065
    (2876, 2911, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1067
    (2936, 3079, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1069
    (3080, 3159, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1071
    (3160, 3399, 12),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1073
    (3400, 3719, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1075
    (3720, 4039, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1077
    (4040, 4439, 20),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1079
    (4440, 4759, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1081
    (4760, 5159, 20),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1083
    (5160, 5479, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1085
    (5480, 5879, 20),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1087
    (6032, 6351, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1089
    (6352, 6751, 20),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1091
    (5960, 6031, 8),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1093
    (6752, 7071, 16),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1095
    (7072, 7471, 20),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1097
    (7872, 8271, 20),  # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1099
)


def _apply_dlmix_pdsch_coding_override(SysPar, idx, idxCfg) -> None:
    """Apply an authored code-rate, modulation and transport-block-size override."""
    for (
        config_index,
        code_rate,
        modulation_order,
        transport_block_size,
    ) in _DLMIX_PDSCH_CODING_OVERRIDES:
        if idxCfg == config_index:
            SysPar.pdsch[idx].targetCodeRate = copy(code_rate)
            SysPar.pdsch[idx].qamModOrder = copy(modulation_order)
            SysPar.pdsch[idx].TBSize = copy(transport_block_size)
            return


def _apply_dlmix_pdsch_scrambling_offset(
    SysPar, idx, caseNum, CFG_PDSCH, idxCfg
) -> None:
    """Apply the first matching authored PDSCH case-range scrambling offset."""
    for first_case, last_case, period in _DLMIX_PDSCH_SCRAMBLING_OFFSETS:
        if ismember(caseNum, concat([arange(first_case, last_case)])):
            SysPar.pdsch[idx].dataScramblingId = copy(
                CFG_PDSCH[idxCfg, 14] + mod(caseNum - first_case, period)
            )
            return


def _apply_dlmix_pdsch_primary_rbg_allocation(SysPar, idx, caseNum) -> None:
    """Build the primary RBG bitmap and apply its test-model power and MCS."""
    SysPar.pdsch[idx].resourceAlloc = copy(0)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:901
    P = 16
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:902
    N_RB = 273
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:903
    x = 0
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:904
    if 121 == caseNum:
        x = 0.4
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:907
        SysPar.pdsch[idx].powerControlOffset = copy(8 + 3)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:908
    elif 126 == caseNum:
        x = 0.6
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:910
        SysPar.pdsch[idx].powerControlOffset = copy(8 - 3)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:911
        SysPar.pdsch[idx].mcsIndex = copy(6)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:912
    elif 127 == caseNum:
        x = 0.5
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:914
        SysPar.pdsch[idx].powerControlOffset = copy(8 - 6)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:915
    else:
        error("caseNum is not supported for idxCfg = 15...\n")
    N_RBG = min(
        floor(dot(x, (N_RB - 3)) / P),
        dot(
            0.5,
            (
                floor((N_RB - 3 + mod(3, P) - P) / P)
                - mod(floor((N_RB - 3 + mod(3, P) - P) / P), 2)
            ),
        )
        + 1,
    )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:919
    idxRBG = concat(
        [floor((N_RB - 3 + mod(3, P)) / P) - 1, arange(1, dot(2, (N_RBG - 2)) + 1, 2)]
    )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:920
    BWPSize = SysPar.pdsch[idx].BWPSize
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:921
    BWPStart = SysPar.pdsch[idx].BWPStart
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:922
    bitMap = rbgIdx2rbMap(indices=idxRBG, size=P, bwp_start=BWPStart, bwp_size=BWPSize)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:923
    rbBitMap = zeros(1, 36)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:924
    for idxWord in arange(1, 36).reshape(-1):
        rbBitMap[idxWord] = bin2dec(
            num2str(bitMap(arange(dot(idxWord, 8), dot((idxWord - 1), 8) + 1, -1)))
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:926
    SysPar.pdsch[idx].rbBitmap = copy(rbBitMap)


def _apply_dlmix_pdsch_complement_rbg_allocation(SysPar, idx, caseNum) -> None:
    """Build the complementary RBG bitmap and its test-model power offset."""
    SysPar.pdsch[idx].resourceAlloc = copy(0)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:931
    P = 16
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:932
    N_RB = 273
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:933
    x = 0
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:934
    if 121 == caseNum:
        x = 0.4
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:937
    elif 126 == caseNum:
        x = 0.6
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:939
    elif 127 == caseNum:
        x = 0.5
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:941
    else:
        error("caseNum is not supported for PDSCH idxCfg = 16...\n")
    N_RBG = min(
        floor(dot(x, (N_RB - 3)) / P),
        dot(
            0.5,
            (
                floor((N_RB - 3 + mod(3, P) - P) / P)
                - mod(floor((N_RB - 3 + mod(3, P) - P) / P), 2)
            ),
        )
        + 1,
    )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:945
    idxRBG = concat(
        [floor((N_RB - 3 + mod(3, P)) / P) - 1, arange(1, dot(2, (N_RBG - 2)) + 1, 2)]
    )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:946
    BWPSize = SysPar.pdsch[idx].BWPSize
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:947
    BWPStart = SysPar.pdsch[idx].BWPStart
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:948
    bitMap = rbgIdx2rbMap(indices=idxRBG, size=P, bwp_start=BWPStart, bwp_size=BWPSize)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:949
    bitMap[arange(1, BWPSize)] = 1 - bitMap(arange(1, BWPSize))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:950
    rbBitMap = zeros(1, 36)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:951
    for idxWord in arange(1, 36).reshape(-1):
        rbBitMap[idxWord] = bin2dec(
            num2str(bitMap(arange(dot(idxWord, 8), dot((idxWord - 1), 8) + 1, -1)))
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:953
    SysPar.pdsch[idx].rbBitmap = copy(rbBitMap)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:955
    if 121 == caseNum:
        deboosting = dot(
            10,
            log10(
                (N_RB - 3 - dot(dot(10 ** (3 / 10), P), N_RBG))
                / (N_RB - 3 - dot(P, N_RBG))
            ),
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:959
        SysPar.pdsch[idx].powerControlOffset = copy(8 + round(deboosting))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:960
    elif 126 == caseNum:
        boosting = dot(
            10,
            log10(
                (N_RB - 3 - dot(dot(10 ** (-3 / 10), P), N_RBG))
                / (N_RB - 3 - dot(P, N_RBG))
            ),
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:962
        SysPar.pdsch[idx].powerControlOffset = copy(8 + round(boosting))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:963
    elif 127 == caseNum:
        boosting = dot(
            10,
            log10(
                (N_RB - 3 - dot(dot(10 ** (-6 / 10), P), N_RBG))
                / (N_RB - 3 - dot(P, N_RBG))
            ),
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:965
        SysPar.pdsch[idx].powerControlOffset = copy(8 + round(boosting))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:966
    else:
        error("caseNum is not supported for PDSCH idxCfg = 16...\n")


def _apply_dlmix_pdsch_resource_grid(SysPar, idx, CFG_PDSCH, idxCfg, caseNum) -> None:
    """Set resource-block placement and PRG sizing in authored override order."""
    SysPar.pdsch[idx].rbStart = copy(CFG_PDSCH[idxCfg, 5])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:745
    SysPar.pdsch[idx].rbSize = copy(CFG_PDSCH[idxCfg, 6])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:746
    if SysPar.SimCtrl.enable_static_dynamic_beamforming == 1:
        SysPar.pdsch[idx].prgSize = copy(2)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:748
        SysPar.pdsch[idx].numPRGs = copy(
            ceil(SysPar.pdsch[idx].rbSize / SysPar.pdsch[idx].prgSize)
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:749
    if ismember(caseNum, 296):
        SysPar.pdsch[idx].prgSize = copy(SysPar.pdsch[idx].rbSize)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:752
        SysPar.pdsch[idx].numPRGs = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:753
    if ismember(CFG_PDSCH[idxCfg, 1], concat([arange(2721, 3080)])):
        SysPar.pdsch[idx].prgSize = copy(16)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:756
        SysPar.pdsch[idx].numPRGs = copy(
            ceil(SysPar.pdsch[idx].rbSize / SysPar.pdsch[idx].prgSize)
        )


def _apply_dlmix_pdsch_dmrs(SysPar, idx, CFG_PDSCH, idxCfg) -> None:
    """Set DMRS positions, identities, CDM groups and layer-dependent ports."""
    sym0 = SysPar.pdsch[idx].StartSymbolIndex
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1110
    nSym = SysPar.pdsch[idx].NrOfSymbols
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1111
    dmrs0 = CFG_PDSCH[idxCfg, 15]
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1112
    SysPar.carrier.dmrsTypeAPos = copy(dmrs0)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1113
    maxLen = CFG_PDSCH[idxCfg, 16]
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1114
    addPos = CFG_PDSCH[idxCfg, 17]
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1115
    DmrsSymbPos = findDmrsSymbPos(
        sym0=sym0,
        nSym=nSym,
        dmrs0=dmrs0,
        maxLen=maxLen,
        addPos=addPos,
        dlul="DL",
        mappingType="typeA",
    )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1116
    if ismember(idxCfg, concat([88])):
        SysPar.pdsch[idx].DmrsMappingType = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1118
        DmrsSymbPos = findDmrsSymbPos(
            sym0=sym0,
            nSym=nSym,
            dmrs0=dmrs0,
            maxLen=maxLen,
            addPos=addPos,
            dlul="DL",
            mappingType="typeB",
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1119
    SysPar.pdsch[idx].DmrsSymbPos = copy(DmrsSymbPos)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1121
    SysPar.pdsch[idx].DmrsScramblingId = copy(CFG_PDSCH[idxCfg, 18])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1122
    SysPar.pdsch[idx].numDmrsCdmGrpsNoData = copy(CFG_PDSCH[idxCfg, 19])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1123
    SysPar.pdsch[idx].portIdx = copy(
        CFG_PDSCH[idxCfg, 20] + concat([arange(0, SysPar.pdsch[idx].nrOfLayers - 1)])
    )


def _apply_dlmix_pdsch_identity_precoding(
    SysPar, idx, caseNum, enableIdentityPrecoderMap
) -> None:
    """Apply the authored identity-precoder overrides, retaining their order."""
    if ismember(caseNum, concat([arange(1208, 7519), arange(7872, 8271)])) or (
        enableIdentityPrecoderMap.isKey(caseNum)
        and enableIdentityPrecoderMap(caseNum) == 1
    ):
        if 4 == SysPar.pdsch[idx].nrOfLayers:
            SysPar.pdsch[idx].prcdBf = copy(12)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1139
        elif 2 == SysPar.pdsch[idx].nrOfLayers:
            SysPar.pdsch[idx].prcdBf = copy(8)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1141
        elif 1 == SysPar.pdsch[idx].nrOfLayers:
            SysPar.pdsch[idx].prcdBf = copy(4)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1143
        else:
            SysPar.pdsch[idx].prcdBf = copy(0)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1145
        # precoding hack, using identity matrix
        if SysPar.pdsch[idx].nrOfLayers == 4:
            SysPar.pdsch[idx].prcdBf = copy(14)


def _apply_dlmix_pdsch_payload_fields(
    SysPar,
    idx,
    caseNum,
    CFG_PDSCH,
    idxCfg,
    cfg,
    CellIdxInPatternMap,
    enableIdentityPrecoderMap,
) -> None:
    """Set PDSCH payload, scrambling, DMRS and precoder fields after allocation."""
    SysPar.pdsch[idx].StartSymbolIndex = copy(CFG_PDSCH[idxCfg, 7])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:776
    SysPar.pdsch[idx].NrOfSymbols = copy(CFG_PDSCH[idxCfg, 8])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:777
    SysPar.pdsch[idx].SCID = copy(CFG_PDSCH[idxCfg, 9])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:778
    SysPar.pdsch[idx].BWPStart = copy(CFG_PDSCH[idxCfg, 10])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:779
    SysPar.pdsch[idx].BWPSize = copy(CFG_PDSCH[idxCfg, 11])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:780
    SysPar.pdsch[idx].RNTI = copy(CFG_PDSCH[idxCfg, 12])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:781
    SysPar.pdsch[idx].rvIndex = copy(CFG_PDSCH[idxCfg, 13])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:782
    SysPar.pdsch[idx].dataScramblingId = copy(CFG_PDSCH[idxCfg, 14])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:783
    if ismember(caseNum, concat([arange(120, 128)])):
        SysPar.pdsch[idx].testModel = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:786
    # HARQ TC
    _apply_dlmix_pdsch_coding_override(SysPar, idx, idxCfg)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:897
    if idxCfg == 15:
        _apply_dlmix_pdsch_primary_rbg_allocation(SysPar, idx, caseNum)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:928
    elif idxCfg == 16:
        _apply_dlmix_pdsch_complement_rbg_allocation(SysPar, idx, caseNum)
    _apply_dlmix_pdsch_scrambling_offset(
        SysPar=SysPar, idx=idx, caseNum=caseNum, CFG_PDSCH=CFG_PDSCH, idxCfg=idxCfg
    )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1099
    if ismember(
        cfg[idx],
        concat(
            [
                arange(879, 886),
                arange(2737, 2752),
                arange(2769, 2784),
                arange(2801, 2816),
                arange(2833, 2848),
                arange(2865, 2880),
                arange(2977, 2984),
                arange(3001, 3008),
                arange(3025, 3032),
                arange(3049, 3056),
                arange(3073, 3080),
            ]
        ),
    ):
        SysPar.pdsch[idx].nlAbove16 = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1103
    if CellIdxInPatternMap.isKey(caseNum):
        SysPar.pdsch[idx].dataScramblingId = copy(
            CFG_PDSCH[idxCfg, 14] + CellIdxInPatternMap(caseNum)
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1107
    _apply_dlmix_pdsch_dmrs(SysPar=SysPar, idx=idx, CFG_PDSCH=CFG_PDSCH, idxCfg=idxCfg)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1124
    SysPar.pdsch[idx].seed = copy(caseNum)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1125
    SysPar.pdsch[idx].idxUE = copy(idx - 1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1127
    SysPar.pdsch[idx].idxUeg = copy(CFG_PDSCH[idxCfg, 21])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1128
    if caseNum == 481:
        SysPar.pdsch[idx].idxUeg = copy(idx - 1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1132
    # enable precoding
    _apply_dlmix_pdsch_identity_precoding(
        SysPar=SysPar,
        idx=idx,
        caseNum=caseNum,
        enableIdentityPrecoderMap=enableIdentityPrecoderMap,
    )


def _apply_dlmix_pdsch_default_beams(SysPar) -> None:
    """Assign PDSCH digital interfaces and initial beams from the precoder."""
    for idxUe in arange(1, length(SysPar.pdsch)).reshape(-1):
        digBFInterfaces = 1
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1170
        if 0 == SysPar.pdsch[idxUe].prcdBf:
            digBFInterfaces = SysPar.pdsch[idxUe].nrOfLayers
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1173
        elif ismember(SysPar.pdsch[idxUe].prcdBf, [1, 2, 5, 6]):
            digBFInterfaces = 2
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1175
        elif ismember(SysPar.pdsch[idxUe].prcdBf, [3, 4, 7, 8, 9, 10, 11, 12]):
            digBFInterfaces = 4
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1177
        elif 14 == SysPar.pdsch[idxUe].prcdBf:
            digBFInterfaces = 4
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1179
        else:
            error("prcdBf is not supported ... \n")
        SysPar.pdsch[idxUe].digBFInterfaces = copy(digBFInterfaces)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1183
        SysPar.pdsch[idxUe].beamIdx = copy(concat([arange(1, digBFInterfaces)]))


def _apply_dlmix_pdsch_beam_overrides(
    SysPar,
    caseNum,
    MIMO_64TR_TC,
    beamIdx_pdsch_dynamic,
    beamIdx_pdsch_static,
    pdschDynamicBfMap,
    cfg,
    CFG_PDSCH,
) -> None:
    """Apply MIMO, mapped dynamic and control-channel PDSCH beam overrides."""
    beamIdx_dynamic_offset = beamIdx_pdsch_dynamic(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1187
    beamIdx_static_offset = beamIdx_pdsch_static(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1188
    if ismember(caseNum, concat([MIMO_64TR_TC])):
        for idxUe in arange(1, length(SysPar.pdsch)).reshape(-1):
            digBFInterfaces = SysPar.pdsch[idxUe].nrOfLayers
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1191
            if (
                (
                    idxUe < length(SysPar.pdsch)
                    and ismember(
                        caseNum,
                        concat(
                            [190, arange(340, 399), arange(20200, 20399), 20736, 20737]
                        ),
                    )
                )
                or (ismember(caseNum, concat([arange(296, 299), arange(400, 419)])))
                or (
                    idxUe <= length(SysPar.pdsch) - 6
                    and ismember(
                        caseNum, concat([arange(421, 439), arange(441, 459), 461])
                    )
                )
                or (
                    idxUe <= length(SysPar.pdsch) - 5
                    and ismember(caseNum, concat([420, 440, 460]))
                )
                or (ismember(caseNum, arange(20400, 20519)))
                or (ismember(caseNum, arange(20520, 20559)))
                or (ismember(caseNum, arange(20560, 20599)))
                or (ismember(caseNum, arange(20600, 20639)))
                or (
                    ismember(
                        caseNum, concat([arange(20640, 20679), arange(20740, 20749)])
                    )
                )
                or (ismember(caseNum, arange(20690, 20729)))
                or (ismember(caseNum, arange(20750, 20789)))
                or (
                    ismember(
                        caseNum, concat([arange(20790, 20829), arange(20840, 20860)])
                    )
                )
                or (ismember(caseNum, 20830))
                or (ismember(caseNum, 20831))
                or (ismember(caseNum, arange(20870, 20909)))
                or (ismember(caseNum, arange(20910, 20949)))
                or (ismember(caseNum, arange(20950, 20989)))
                or (ismember(caseNum, arange(20990, 21029)))
                or (ismember(caseNum, arange(21030, 21069)))
                or (ismember(caseNum, arange(21070, 21109)))
                or (ismember(caseNum, arange(21110, 21149)))
                or (ismember(caseNum, arange(21150, 21189)))
                or (ismember(caseNum, arange(21190, 21229)))
                or (ismember(caseNum, arange(21230, 21269)))
                or (ismember(caseNum, arange(21270, 21309)))
            ):
                SysPar.pdsch[idxUe].digBFInterfaces = copy(0)
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1216
                SysPar.pdsch[idxUe].beamIdx = copy(
                    beamIdx_dynamic_offset + concat([arange(1, digBFInterfaces)])
                )
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1217
                beamIdx_dynamic_offset = beamIdx_dynamic_offset + digBFInterfaces
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1218
            else:
                SysPar.pdsch[idxUe].digBFInterfaces = copy(digBFInterfaces)
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1220
                SysPar.pdsch[idxUe].beamIdx = copy(
                    beamIdx_static_offset + concat([arange(1, digBFInterfaces)])
                )
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1221
                beamIdx_static_offset = beamIdx_static_offset + digBFInterfaces
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1222
    if pdschDynamicBfMap.isKey(caseNum) and pdschDynamicBfMap(caseNum) == 1:
        for idxUe in arange(1, length(SysPar.pdsch)).reshape(-1):
            digBFInterfaces = SysPar.pdsch[idxUe].nrOfLayers
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1229
            SysPar.pdsch[idxUe].digBFInterfaces = copy(0)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1230
            SysPar.pdsch[idxUe].beamIdx = copy(
                beamIdx_dynamic_offset + concat([arange(1, digBFInterfaces)])
            )
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1231
            beamIdx_dynamic_offset = beamIdx_dynamic_offset + digBFInterfaces
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1232
    # disable precoding for PDSCH CFG for CCH
    for idxUe in arange(1, length(cfg)).reshape(-1):
        idxCfg = find(
            cellfun(lambda x=None: isequal(x, cfg[idxUe]), CFG_PDSCH(arange(), 1))
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1238
        if ismember(
            CFG_PDSCH[idxCfg, 1], concat([847, 887, 957, 999, 1069, 1111, 1181, 1223])
        ):
            digBFInterfaces = SysPar.pdsch[idxUe].nrOfLayers
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1240
            SysPar.pdsch[idxUe].digBFInterfaces = copy(digBFInterfaces)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1241
            SysPar.pdsch[idxUe].beamIdx = copy(
                beamIdx_static_offset + concat([arange(1, digBFInterfaces)])
            )
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1242
            beamIdx_static_offset = beamIdx_static_offset + digBFInterfaces


def _apply_dlmix_csirs_default_beams(SysPar) -> None:
    """Assign CSI-RS digital interfaces and initial beams from the precoder."""
    for idxUe in arange(1, length(SysPar.csirs)).reshape(-1):
        digBFInterfaces = 1
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1278
        if 0 == SysPar.csirs[idxUe].prcdBf:
            digBFInterfaces = SysPar.carrier.N_FhPort_DL
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1281
        elif ismember(SysPar.csirs[idxUe].prcdBf, [1, 2, 5, 6]):
            digBFInterfaces = 2
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1283
        elif ismember(SysPar.csirs[idxUe].prcdBf, [3, 4, 7, 8, 9, 10, 11, 12]):
            digBFInterfaces = 4
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1285
        else:
            error("prcdBf is not supported ... \n")
        SysPar.csirs[idxUe].digBFInterfaces = copy(digBFInterfaces)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1289
        SysPar.csirs[idxUe].beamIdx = copy(concat([arange(1, digBFInterfaces)]))


def _apply_dlmix_csirs_beam_overrides(
    SysPar,
    caseNum,
    MIMO_64TR_TC,
    CsiBeamIdxMap,
    TrsBeamIdxMap,
    CsiZpBeamIdxMap,
    beamIdx_csirs_static,
    csirsType,
) -> None:
    """Apply CSI-RS beam maps and verify authored beam counts and interfaces."""
    if (
        ismember(caseNum, concat([MIMO_64TR_TC]))
        or CsiBeamIdxMap.isKey(caseNum)
        or TrsBeamIdxMap.isKey(caseNum)
    ):
        beamIdx_static_offset = beamIdx_csirs_static(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1294
        row2nPort, __ = getCsirsConfig(nargout=2)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1295
        fullCsiBeamIdx = []
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1297
        if CsiBeamIdxMap.isKey(caseNum):
            fullCsiBeamIdx = CsiBeamIdxMap(caseNum)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1299
        nzpReadOffset = 1
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1301
        for idxUe in arange(1, length(SysPar.csirs)).reshape(-1):
            digBFInterfaces = row2nPort(SysPar.csirs[idxUe].Row)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1303
            if SysPar.csirs[idxUe].CSIType == csirsType.TRS and TrsBeamIdxMap.isKey(
                caseNum
            ):
                _apply_dlmix_trs_beam_map(
                    SysPar=SysPar,
                    idxUe=idxUe,
                    caseNum=caseNum,
                    TrsBeamIdxMap=TrsBeamIdxMap,
                    digBFInterfaces=digBFInterfaces,
                    beamIdx_static_offset=beamIdx_static_offset,
                )
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1308
            elif SysPar.csirs[idxUe].CSIType == csirsType.NZP and CsiBeamIdxMap.isKey(
                caseNum
            ):
                _apply_dlmix_nzp_beam_slice(
                    SysPar=SysPar,
                    idxUe=idxUe,
                    caseNum=caseNum,
                    digBFInterfaces=digBFInterfaces,
                    nzpReadOffset=nzpReadOffset,
                    fullCsiBeamIdx=fullCsiBeamIdx,
                    beamIdx_static_offset=beamIdx_static_offset,
                )
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1314
                nzpReadOffset = nzpReadOffset + digBFInterfaces
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1315
            elif SysPar.csirs[idxUe].CSIType == csirsType.ZP and CsiZpBeamIdxMap.isKey(
                caseNum
            ):
                _apply_dlmix_zp_beam_map(
                    SysPar=SysPar,
                    idxUe=idxUe,
                    caseNum=caseNum,
                    CsiZpBeamIdxMap=CsiZpBeamIdxMap,
                    digBFInterfaces=digBFInterfaces,
                    beamIdx_static_offset=beamIdx_static_offset,
                )
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1320
            else:
                SysPar.csirs[idxUe].beamIdx = copy(
                    beamIdx_static_offset + concat([arange(1, digBFInterfaces)])
                )
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1322
                beamIdx_static_offset = beamIdx_static_offset + digBFInterfaces
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1323
            if SysPar.csirs[idxUe].CSIType == csirsType.ZP:
                SysPar.csirs[idxUe].digBFInterfaces = copy(0)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1326
            else:
                SysPar.csirs[idxUe].digBFInterfaces = copy(digBFInterfaces)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1328
        # Sanity: total NZP beams assigned should match CsiBeamIdxMap length
        _validate_dlmix_nzp_beam_consumption(
            CsiBeamIdxMap=CsiBeamIdxMap,
            caseNum=caseNum,
            nzpReadOffset=nzpReadOffset,
            fullCsiBeamIdx=fullCsiBeamIdx,
        )


def _populate_dlmix_prach(
    SysPar, caseNum, MIMO_64TR_TC, CFG_PRACH, testAlloc, DuplexModeMap
) -> None:
    """Populate HARQ/MIMO PRACH allocations, beams and high-case defaults."""
    if ismember(caseNum, concat([150, MIMO_64TR_TC])):
        cfg = cellarray([41, 42, 43, 44])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1339
        for idx in arange(1, length(cfg)).reshape(-1):
            idxCfg = find(
                cellfun(lambda x=None: isequal(x, cfg[idx]), CFG_PRACH(arange(), 1))
            )
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1341
            SysPar.prach[idx] = cfgPrach()
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1342
            SysPar.carrier.duplex = copy(CFG_PRACH[idxCfg, 2])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1344
            SysPar.carrier.mu = copy(CFG_PRACH[idxCfg, 3])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1345
            SysPar.prach[idx].configurationIndex = copy(CFG_PRACH[idxCfg, 4])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1346
            SysPar.prach[idx].restrictedSet = copy(CFG_PRACH[idxCfg, 5])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1347
            SysPar.prach[idx].rootSequenceIndex = copy(CFG_PRACH[idxCfg, 6])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1348
            SysPar.prach[idx].zeroCorrelationZone = copy(CFG_PRACH[idxCfg, 7])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1349
            SysPar.prach[idx].prmbIdx = copy(CFG_PRACH[idxCfg, 8])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1350
            SysPar.prach[idx].n_RA_start = copy(CFG_PRACH[idxCfg, 9])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1351
            SysPar.prach[idx].allSubframes = copy(1)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1352
            SysPar.prach[idx].idxUE = copy(idx - 1)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1354
            SysPar.prach[1].msg1_FDM = copy(length(cfg))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1355
        testAlloc.prach = copy(length(cfg))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1357
        if ismember(caseNum, concat([arange(1980, 1991), arange(2032, 2047)])):
            for idxUe in arange(1, length(SysPar.prach)).reshape(-1):
                SysPar.prach[idxUe].digBFInterfaces = copy(1)
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1362
                SysPar.prach[idxUe].beamIdx = copy(idxUe)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1363
        elif ismember(caseNum, concat([arange(2004, 2015), arange(2064, 2079)])):
            for idxUe in arange(1, length(SysPar.prach)).reshape(-1):
                SysPar.prach[idxUe].digBFInterfaces = copy(1)
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1367
                SysPar.prach[idxUe].beamIdx = copy(4 + idxUe)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1368
        else:
            for idxUe in arange(1, length(SysPar.prach)).reshape(-1):
                digBFInterfaces = SysPar.carrier.N_FhPort_DL
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1372
                SysPar.prach[idxUe].digBFInterfaces = copy(digBFInterfaces)
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1373
                SysPar.prach[idxUe].beamIdx = copy(concat([arange(1, digBFInterfaces)]))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1374
    elif caseNum >= 1304 and logical_not(DuplexModeMap.isKey(caseNum)):
        # TVs larger than 1304 all have a max of 4 PRACH in the pattern
        SysPar.prach[1].configurationIndex = copy(158)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1380
        SysPar.prach[1].restrictedSet = copy(0)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1381
        SysPar.prach[1].rootSequenceIndex = copy(0)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1382
        SysPar.prach[1].zeroCorrelationZone = copy(5)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1383
        SysPar.prach[2] = copy(SysPar.prach[1])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1385
        SysPar.prach[3] = copy(SysPar.prach[1])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1386
        SysPar.prach[4] = copy(SysPar.prach[1])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1387
        SysPar.prach[1].msg1_FDM = copy(4)


def _apply_dlmix_trs_beam_map(
    SysPar, idxUe, caseNum, TrsBeamIdxMap, digBFInterfaces, beamIdx_static_offset
) -> None:
    """Validate the TRS beam count and assign the authored beam map."""
    if digBFInterfaces != length(TrsBeamIdxMap(caseNum)):
        error(
            "trs beams mapping error: digBFInterfaces = %d but TrsBeamIdxMap(%d) = %s \n"
            % (
                digBFInterfaces,
                caseNum,
                np.array2string(np.asarray(TrsBeamIdxMap(caseNum)).reshape(-1)),
            )
        )
    SysPar.csirs[idxUe].beamIdx = copy(beamIdx_static_offset + TrsBeamIdxMap(caseNum))


def _apply_dlmix_nzp_beam_slice(
    SysPar,
    idxUe,
    caseNum,
    digBFInterfaces,
    nzpReadOffset,
    fullCsiBeamIdx,
    beamIdx_static_offset,
) -> None:
    """Validate and assign one PDU slice of the NZP beam map."""
    if nzpReadOffset + digBFInterfaces - 1 > length(fullCsiBeamIdx):
        error(
            "csi rs NZP beams mapping error: need %d beams for PDU but CsiBeamIdxMap(%d) has %d (used %d so far). \n"
            % (
                digBFInterfaces,
                caseNum,
                length(fullCsiBeamIdx),
                nzpReadOffset - 1,
            )
        )
    SysPar.csirs[idxUe].beamIdx = copy(
        beamIdx_static_offset
        + fullCsiBeamIdx(arange(nzpReadOffset, nzpReadOffset + digBFInterfaces - 1))
    )


def _apply_dlmix_zp_beam_map(
    SysPar, idxUe, caseNum, CsiZpBeamIdxMap, digBFInterfaces, beamIdx_static_offset
) -> None:
    """Validate the ZP beam count and assign the authored beam map."""
    if digBFInterfaces != length(CsiZpBeamIdxMap(caseNum)):
        error(
            "csi rs ZP beams mapping error: digBFInterfaces = %d but CsiZpBeamIdxMap(%d) = %s \n"
            % (
                digBFInterfaces,
                caseNum,
                np.array2string(np.asarray(CsiZpBeamIdxMap(caseNum)).reshape(-1)),
            )
        )
    SysPar.csirs[idxUe].beamIdx = copy(beamIdx_static_offset + CsiZpBeamIdxMap(caseNum))


def _validate_dlmix_nzp_beam_consumption(
    CsiBeamIdxMap, caseNum, nzpReadOffset, fullCsiBeamIdx
) -> None:
    """Require the NZP PDUs to consume the complete authored CSI beam map."""
    if CsiBeamIdxMap.isKey(caseNum) and (nzpReadOffset - 1) != length(fullCsiBeamIdx):
        error(
            "csi rs NZP beams mapping error: CsiBeamIdxMap(%d) has %d entries but NZP PDUs use %d. \n"
            % (
                caseNum,
                length(fullCsiBeamIdx),
                nzpReadOffset - 1,
            )
        )


def _dlmix_default_arguments(
    nargin, caseSet, compTvMode, subSetMod, relNum, VARY_PRB_NUM
):
    """Resolve the translated positional-argument defaults by argument count."""
    if nargin == 0:
        caseSet = "full"
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:20
        compTvMode = "both"
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:21
        subSetMod = concat([0, 1])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:22
        relNum = 10000
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:23
        VARY_PRB_NUM = -1
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:24
    elif nargin == 1:
        compTvMode = "both"
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:26
        subSetMod = concat([0, 1])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:27
        relNum = 10000
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:28
        VARY_PRB_NUM = -1
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:29
    elif nargin == 2:
        subSetMod = concat([0, 1])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:31
        relNum = 10000
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:32
        VARY_PRB_NUM = -1
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:33
    elif nargin == 3:
        relNum = 10000
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:35
        VARY_PRB_NUM = -1
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:36
    elif nargin == 4:
        VARY_PRB_NUM = -1
    return caseSet, compTvMode, subSetMod, relNum, VARY_PRB_NUM


def _dlmix_generation_mode(compTvMode):
    """Resolve supported generation modes and retain unsupported-mode errors."""
    if "both" == compTvMode:
        genTV = 1
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:43
        testCompliance = 0
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:44
        fprintf("only support genTV \n")
    elif compTvMode in ("genTV", "genCfg"):
        genTV = 1
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:47
        testCompliance = 0
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:48
    elif "testCompliance" == compTvMode:
        genTV = 0
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:50
        testCompliance = 1
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:51
        error("only support genTV \n")
    else:
        error("compTvMode is not supported...\n")
    return genTV, testCompliance


def _configure_dlmix_tv_outputs(
    SysPar, caseNum, TcFapiOnly, slotIdx, disabled_TC, nCuphyTV, nFapiTV, genTV
):
    "Set TV naming and output flags; return the updated channel counters."
    if genTV:
        if ismember(caseNum, TcFapiOnly):
            SysPar.SimCtrl.genTV.cuPHY = copy(0)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:232
        else:
            SysPar.SimCtrl.genTV.cuPHY = copy(1)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:234
            nCuphyTV = nCuphyTV + 1
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:235
        SysPar.SimCtrl.genTV.FAPI = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:237
        nFapiTV = nFapiTV + 1
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:238
        SysPar.SimCtrl.genTV.slotIdx = copy(slotIdx)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:240
        SysPar.SimCtrl.genTV.forceSlotIdxFlag = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:241
        SysPar.SimCtrl.genTV.enable = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:242
        if caseNum < 1000:
            SysPar.SimCtrl.genTV.TVname = copy(sprintf("TVnr_%04d", caseNum))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:244
        else:
            SysPar.SimCtrl.genTV.TVname = copy(sprintf("TVnr_DLMIX_%04d", caseNum))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:246
        if ismember(caseNum, disabled_TC):
            if caseNum < 1000:
                SysPar.SimCtrl.genTV.TVname = copy(
                    sprintf("disabled_TVnr_%04d", caseNum)
                )
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:250
            else:
                SysPar.SimCtrl.genTV.TVname = copy(
                    sprintf("disabled_TVnr_DLMIX_%04d", caseNum)
                )
    return (nCuphyTV, nFapiTV)


def _apply_dlmix_carrier_fields(
    SysPar, CFG_Cell, idxCfg, CellIdxInPatternMap, caseNum, DuplexModeMap, MIMO_64TR_TC
) -> None:
    """Apply carrier grid, antenna, duplex and dynamic-beamforming settings."""
    SysPar.carrier.mu = copy(CFG_Cell[idxCfg, 1])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:260
    SysPar.carrier.N_grid_size_mu = copy(CFG_Cell[idxCfg, 2])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:261
    if CellIdxInPatternMap.isKey(caseNum):
        SysPar.carrier.N_ID_CELL = copy(
            CFG_Cell[idxCfg, 3] + CellIdxInPatternMap(caseNum)
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:263
    else:
        SysPar.carrier.N_ID_CELL = copy(CFG_Cell[idxCfg, 3])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:265
    SysPar.carrier.Nant_gNB = copy(CFG_Cell[idxCfg, 4])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:267
    SysPar.carrier.Nant_UE = copy(CFG_Cell[idxCfg, 5])
    if DuplexModeMap.isKey(caseNum):
        SysPar.carrier.duplex = copy(DuplexModeMap(caseNum))
        SysPar.prach[1].configurationIndex = copy(19)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:268
    if ismember(caseNum, MIMO_64TR_TC) and (SysPar.carrier.Nant_UE < 32):
        error(
            "Case %d: Nant_UE must be greater than or equal to 32 for MIMO 64TR TCs.  Please review the cell configuration."
            % (caseNum,)
        )
        # FAPI override for negative test cases
    if caseNum == 482:
        SysPar.SimCtrl.negTV.enable = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:276
        SysPar.SimCtrl.negTV.pduFieldName = copy(cellarray(["SsbOffsetPointA"]))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:277
        SysPar.SimCtrl.negTV.pduFieldValue = copy(
            cellarray([dot(2, SysPar.carrier.N_grid_size_mu) + 20])
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:278
    if idxCfg == 8:
        SysPar.SimCtrl.enable_dynamic_BF = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:282
        SysPar.carrier.N_FhPort_DL = copy(8)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:283
        SysPar.carrier.N_FhPort_UL = copy(4)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:284
        SysPar.carrier.Nant_gNB_srs = copy(32)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:285
    if SysPar.carrier.Nant_UE == 64:
        SysPar.SimCtrl.enable_static_dynamic_beamforming = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:289
        SysPar.carrier.Nant_gNB_srs = copy(64)


def _populate_dlmix_ssb(
    SysPar,
    cfg,
    CFG_SSB,
    caseNum,
    MIMO_64TR_TC,
    CellIdxInPatternMap,
    SsbBeamIdxMap,
    beamIdx_ssb_static,
    testAlloc,
) -> None:
    """Populate SSB allocations, retaining the final case-190 beam overrides."""
    for idx in arange(1, length(cfg)).reshape(-1):
        idxCfg = find(
            cellfun(lambda x=None: isequal(x, cfg[idx]), CFG_SSB(arange(), 1))
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:296
        SysPar.ssb = cfgSsb()
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:297
        SysPar.carrier.N_ID_CELL = copy(CFG_SSB[idxCfg, 2])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:299
        _apply_dlmix_ssb_cell_id_offset(
            SysPar,
            caseNum,
            CFG_SSB[idxCfg, 2],
        )
        _apply_dlmix_ssb_cell_id_overrides(
            SysPar=SysPar,
            caseNum=caseNum,
            CFG_SSB=CFG_SSB,
            idxCfg=idxCfg,
            MIMO_64TR_TC=MIMO_64TR_TC,
            CellIdxInPatternMap=CellIdxInPatternMap,
        )
        # end cell id config
        _apply_dlmix_ssb_resource_layout(
            SysPar,
            CFG_SSB,
            idxCfg,
        )
        _apply_dlmix_ssb_beamforming(
            SysPar=SysPar,
            caseNum=caseNum,
            SsbBeamIdxMap=SsbBeamIdxMap,
            beamIdx_ssb_static=beamIdx_ssb_static,
        )
    if ismember(caseNum, 190):
        SysPar.ssb.beamIdx_0 = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:519
        SysPar.ssb.beamIdx_1 = copy(2)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:520
        SysPar.ssb.beamIdx_2 = copy(3)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:521
        SysPar.ssb.beamIdx_3 = copy(4)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:522
    testAlloc.ssb = copy(length(cfg))


def _apply_dlmix_harq_fronthaul_fields(SysPar, caseNum, enableCsiRs32PortsMap) -> None:
    """Set HARQ/MIMO timing, fronthaul mode and dynamic-beamforming fields."""
    if ismember(caseNum, concat([arange(150, 189)])):
        SysPar.SimCtrl.N_UE = copy(24)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1424
    SysPar.SimCtrl.genTV.forceSlotIdxFlag = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1426
    SysPar.Chan[1].SNR = copy(100)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1427
    SysPar.SimCtrl.timeDomainSim = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1428
    if ismember(
        caseNum,
        concat(
            [
                190,
                arange(192, 194),
                280,
                281,
                296,
                arange(12232, 14011),
                arange(20560, 20831),
                arange(20840, 20861),
                arange(20870, 21309),
            ]
        ),
    ):
        SysPar.SimCtrl.genTV.fhMsgMode = copy(2)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1431
        if enableCsiRs32PortsMap.isKey(caseNum) and enableCsiRs32PortsMap(caseNum) == 1:
            SysPar.SimCtrl.nPort_enable_csirs_compression = copy(32)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1433
        if ismember(
            caseNum,
            concat(
                [
                    20831,
                    arange(20950, 20989),
                    arange(21270, 21309),
                    arange(13547, 13696),
                    arange(13802, 13951),
                ]
            ),
        ):
            SysPar.SimCtrl.enable_dynamic_BF = copy(1)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1437
            SysPar.carrier.Nant_gNB = copy(64)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1438
            SysPar.carrier.N_FhPort_DL = copy(32)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1439
            SysPar.carrier.N_FhPort_UL = copy(16)


def _write_dlmix_harq_configuration(SysPar, caseNum) -> None:
    """Set automatic HARQ controls and write the authored HARQ configuration."""
    SysPar.SimCtrl.puschHARQ.EnableAutoHARQ = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1446
    SysPar.SimCtrl.puschHARQ.MaxTransmissions = copy(4)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1447
    SysPar.SimCtrl.puschHARQ.MinTransmissions = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1448
    SysPar.SimCtrl.N_frame = copy(2)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1450
    SysPar.SimCtrl.N_slot_run = copy(0)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1451
    SysPar.SimCtrl.printCheckDet = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1453
    fileName = sprintf("cfg_HARQ_DLMIX_s%d.yaml", caseNum - 150)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1454
    WriteYaml(fileName, SysPar)


def _apply_dlmix_single_slot_pdsch(SysPar, caseNum) -> None:
    """Apply single-slot PDSCH MCS/RV overrides and simulation duration."""
    nPdsch = length(SysPar.pdsch)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1460
    for idxPdsch in arange(1, nPdsch).reshape(-1):
        if ismember(caseNum, concat([arange(150, 189)])):
            mcsIndex = SysPar.pdsch[idxPdsch].mcsIndex
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1463
            if ismember(mcsIndex, concat([27, 31])):
                SysPar.pdsch[idxPdsch].mcsIndex = copy(23)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1466
            elif ismember(mcsIndex, concat([19, 30])):
                SysPar.pdsch[idxPdsch].mcsIndex = copy(17)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1468
            elif mcsIndex == 29:
                SysPar.pdsch[idxPdsch].mcsIndex = copy(10)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1470
            elif mcsIndex == 28:
                SysPar.pdsch[idxPdsch].mcsIndex = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1472
        SysPar.pdsch[idxPdsch].rvIndex = copy(0)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1475
    SysPar.SimCtrl.N_frame = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1478
    SysPar.SimCtrl.N_slot_run = copy(1)


def _apply_dlmix_invalid_prg_configuration(SysPar, caseNum) -> None:
    """Apply the authored invalid-PRG negative case without correcting it."""
    if ismember(caseNum, concat([20584])):
        SysPar.SimCtrl.negTV.enable = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1492
        SysPar.SimCtrl.negTV.pduFieldName = copy(cellarray(["numPRGs", "prgSize"]))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1493
        SysPar.SimCtrl.negTV.pduFieldValue = copy(cellarray([1, 273]))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1494
    elif ismember(caseNum, concat([20585])):
        SysPar.SimCtrl.negTV.enable = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1496
        SysPar.SimCtrl.negTV.pduFieldName = copy(cellarray(["numPRGs", "prgSize"]))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1497
        SysPar.SimCtrl.negTV.pduFieldValue = copy(cellarray([273, 1]))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1498
    elif ismember(caseNum, concat([20594])):
        SysPar.SimCtrl.negTV.enable = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1500
        SysPar.SimCtrl.negTV.pduFieldName = copy(cellarray(["numPRGs", "prgSize"]))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1501
        SysPar.SimCtrl.negTV.pduFieldValue = copy(cellarray([69, 4]))
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1502
    elif ismember(caseNum, concat([20595])):
        SysPar.SimCtrl.negTV.enable = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1504
        SysPar.SimCtrl.negTV.pduFieldName = copy(cellarray(["numPRGs", "prgSize"]))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1505
        SysPar.SimCtrl.negTV.pduFieldValue = copy(cellarray([35, 8]))


def _write_dlmix_simulation_configuration(SysPar, caseNum) -> None:
    """Write the enabled simulation YAML with the authored case filename."""
    if SysPar.SimCtrl.genTV.genYamlCfg:
        if caseNum < 1000:
            fileName = sprintf("Cfg_%04d.yaml", caseNum)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1512
        else:
            fileName = sprintf("Cfg_DLMIX_%04d.yaml", caseNum)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1514
        WriteYaml(fileName, SysPar)


def _populate_dlmix_pdsch(
    SysPar,
    caseNum,
    cfg,
    CFG_PDSCH,
    VARY_PRB_NUM,
    CellIdxInPatternMap,
    enableIdentityPrecoderMap,
):
    """Populate PDSCH; return its shared CSI PRB width when that path computes it."""
    _csi_prb_limit = None
    for idx in arange(1, length(cfg)).reshape(-1):
        idxCfg = find(
            cellfun(lambda x=None: isequal(x, cfg[idx]), CFG_PDSCH(arange(), 1))
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:739
        SysPar.pdsch[idx] = cfgPdsch()
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:740
        SysPar.pdsch[idx].mcsTable = copy(CFG_PDSCH[idxCfg, 2])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:742
        SysPar.pdsch[idx].mcsIndex = copy(CFG_PDSCH[idxCfg, 3])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:743
        SysPar.pdsch[idx].nrOfLayers = copy(CFG_PDSCH[idxCfg, 4])
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:744
        _apply_dlmix_pdsch_resource_grid(
            SysPar=SysPar, idx=idx, CFG_PDSCH=CFG_PDSCH, idxCfg=idxCfg, caseNum=caseNum
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:757
        if VARY_PRB_NUM > 0:
            if ismember(
                caseNum,
                concat([arange(2936, 2983), arange(3400, 3463), arange(4520, 4583)]),
            ):
                PRB_num_w_SSB = min(VARY_PRB_NUM, floor((273 - 20) / 6))
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:761
                SysPar.pdsch[idx].rbStart = copy(20 + dot((idx - 1), PRB_num_w_SSB))
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:762
                SysPar.pdsch[idx].rbSize = copy(PRB_num_w_SSB)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:763
            elif ismember(
                caseNum,
                concat(
                    [
                        arange(2984, 2999),
                        arange(3112, 3127),
                        arange(3144, 3159),
                        arange(3576, 3591),
                        arange(4696, 4711),
                    ]
                ),
            ):
                PRB_num_noSSB_noCSI = copy(VARY_PRB_NUM)
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:766
                SysPar.pdsch[idx].rbStart = copy(dot((idx - 1), PRB_num_noSSB_noCSI))
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:767
                SysPar.pdsch[idx].rbSize = copy(PRB_num_noSSB_noCSI)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:768
            elif ismember(
                caseNum,
                concat(
                    [
                        arange(3080, 3111),
                        arange(3128, 3143),
                        arange(3464, 3575),
                        arange(3592, 3703),
                        arange(4584, 4695),
                        arange(4712, 4823),
                    ]
                ),
            ):
                PRB_num_w_csi = min(VARY_PRB_NUM, floor((273 - 52) / 6))
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:771
                SysPar.pdsch[idx].rbStart = copy(dot((idx - 1), PRB_num_w_csi))
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:772
                SysPar.pdsch[idx].rbSize = copy(PRB_num_w_csi)
                _csi_prb_limit = PRB_num_w_csi
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:773
        _apply_dlmix_pdsch_payload_fields(
            SysPar=SysPar,
            idx=idx,
            caseNum=caseNum,
            CFG_PDSCH=CFG_PDSCH,
            idxCfg=idxCfg,
            cfg=cfg,
            CellIdxInPatternMap=CellIdxInPatternMap,
            enableIdentityPrecoderMap=enableIdentityPrecoderMap,
        )
    return _csi_prb_limit


def _apply_dlmix_pdsch_case_fields(
    SysPar, caseNum, enableIdentityPrecoderMap, testAlloc, cfg
) -> None:
    """Apply cross-allocation RNTI, identity-precoder and PDSCH-count fields."""
    if ismember(caseNum, concat([126, 127])):
        SysPar.pdsch[2].RNTI = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1156
        SysPar.pdsch[3].RNTI = copy(0)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1157
    # enable BetaForce for all perf TVs with/without pdsch (cuphydriver and RU apply it across all slots)
    if ismember(caseNum, concat([arange(1208, 7519), arange(7872, 8271)])) or (
        enableIdentityPrecoderMap.isKey(caseNum)
        and enableIdentityPrecoderMap(caseNum) == 1
    ):
        SysPar.SimCtrl.oranCompressBetaForce = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1162
    testAlloc.pdsch = copy(length(cfg))


def _apply_dlmix_simulation_fields(
    SysPar, testAlloc, caseNum, caseSet, TcFapiOnly
) -> None:
    """Set UE count, allocation snapshot, receiver flags and compression size."""
    if isfield(testAlloc, "pdcchTotalDci"):
        nUeFromPdcch = testAlloc.pdcchTotalDci
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1393
    else:
        nUeFromPdcch = testAlloc.pdcch
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1395
    SysPar.SimCtrl.N_UE = copy(
        max(concat([2, testAlloc.pdsch, nUeFromPdcch, testAlloc.csirs]))
    )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1397
    SysPar.testAlloc = copy(testAlloc)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1398
    if caseNum == 103:
        SysPar.SimCtrl.enable_codebook_BF = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1401
    # disable for saving running time
    if strcmp(caseSet, "full") and logical_not(ismember(caseNum, TcFapiOnly)):
        SysPar.SimCtrl.enableUeRx = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1406
        SysPar.SimCtrl.printCheckDet = copy(1)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1407
    # update Nre_max which is used to calculate beta value in BFP
    SysPar.SimCtrl.oranComp.Nre_max = copy(dot(SysPar.carrier.N_grid_size_mu, 12))


def _populate_dlmix_pdcch(
    SysPar, caseNum, MIMO_64TR_TC, cfg, CFG_PDCCH, testAlloc
) -> None:
    """Select aggregated or locally indexed PDCCH allocation for this case."""
    if ismember(
        caseNum,
        concat(
            [arange(150, 189), arange(7520, 7711), arange(8872, 9111), MIMO_64TR_TC]
        ),
    ):
        _populate_dlmix_aggregated_pdcch(
            SysPar=SysPar,
            caseNum=caseNum,
            cfg=cfg,
            CFG_PDCCH=CFG_PDCCH,
            testAlloc=testAlloc,
        )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:611
    else:
        _populate_dlmix_indexed_pdcch(
            SysPar=SysPar,
            caseNum=caseNum,
            cfg=cfg,
            CFG_PDCCH=CFG_PDCCH,
            testAlloc=testAlloc,
        )


def _plot_dlmix_time_frequency_grid(SysPar, gNB) -> None:
    """Render the enabled downlink time-frequency grid after simulation."""
    if SysPar.SimCtrl.plotFigure.tfGrid:
        _plot_mixed_time_frequency_grid(
            gNB.Phy.tx.Xtf, title="Downlink time-frequency grid"
        )


def _configure_dlmix_harq_case(
    SysPar, caseNum, caseSet, MIMO_64TR_TC, enableCsiRs32PortsMap
) -> bool:
    """Apply HARQ/MIMO settings; report whether the HARQ YAML was written."""
    if ismember(caseNum, concat([arange(150, 189), 280, MIMO_64TR_TC])):
        _apply_dlmix_harq_fronthaul_fields(SysPar, caseNum, enableCsiRs32PortsMap)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1440
        if strcmp(caseSet, "harq"):
            _write_dlmix_harq_configuration(SysPar, caseNum)
            return True
        else:
            _apply_dlmix_single_slot_pdsch(SysPar, caseNum)
    return False


def _apply_dlmix_mimo_compression_width(SysPar, caseNum, MIMO_64TR_TC) -> None:
    """Apply the authored nine-bit cuPHY compression width for MIMO cases."""
    if ismember(caseNum, MIMO_64TR_TC):
        SysPar.SimCtrl.BFPforCuphy = copy(9)


@function
def _translated_testCompGenTV_dlmix(
    caseSet=None,
    compTvMode=None,
    subSetMod=None,
    relNum=None,
    VARY_PRB_NUM=None,
    *args,
    **kwargs,
):
    nargin = _translated_testCompGenTV_dlmix.nargin

    tic
    caseSet, compTvMode, subSetMod, relNum, VARY_PRB_NUM = _dlmix_default_arguments(
        nargin=nargin,
        caseSet=caseSet,
        compTvMode=compTvMode,
        subSetMod=subSetMod,
        relNum=relNum,
        VARY_PRB_NUM=VARY_PRB_NUM,
    )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:38

    genTV, testCompliance = _dlmix_generation_mode(compTvMode)

    # Numeric configuration-only entry: equivalent MATLAB selection state.
    disabled_TC = matlabarray([])
    HARQ_TC = arange(150, 189)
    MIMO_64TR_TC = concat(
        [
            190,
            arange(192, 195),
            281,
            arange(296, 461),
            arange(11252, 11431),
            arange(12232, 14011),
            arange(20000, 21309),
        ]
    )
    negative_TC = matlabarray([480, 481, 482])
    TcToTest = copy(HARQ_TC) if caseSet == "harq" else matlabarray([caseSet])
    TcFapiOnly = copy(negative_TC)

    # 64TR beamIdx range
    UL_OFFSET = 500
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:167

    beamIdx_ssb_static = UL_OFFSET + concat([arange(1, 50)])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:168
    beamIdx_pdcch_static = UL_OFFSET + concat([arange(51, 100)])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:169
    beamIdx_csirs_static = UL_OFFSET + concat([arange(101, 150)])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:170
    beamIdx_pdsch_static = UL_OFFSET + concat([arange(151, 300)])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:171
    beamIdx_pdsch_dynamic = UL_OFFSET + concat([arange(301, 500)])
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:172
    TrsBeamIdxMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:174
    CsiBeamIdxMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:175
    CsiZpBeamIdxMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:176
    SsbBeamIdxMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:177
    CellIdxInPatternMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:178
    pdschDynamicBfMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:179
    enableIdentityPrecoderMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:180
    enableCsiRs32PortsMap = containers.Map("KeyType", "int32", "ValueType", "any")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:181
    # Import CSI-RS type constants from centralized source
    csirsType = cfgCsirsType()
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:184
    CFG = dlmixTable("CFG")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:186
    CFG_Cell = dlmixTable("CFG_Cell")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:187
    CFG_SSB = dlmixTable("CFG_SSB")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:188
    CFG_PDCCH = dlmixTable("CFG_PDCCH")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:189
    CFG_PDSCH = dlmixTable("CFG_PDSCH")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:190
    CFG_CSIRS = dlmixTable("CFG_CSIRS")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:191
    CFG_PRACH = dlmixTable("CFG_PRACH")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:192
    TrsBeamIdxMap = dlmixTable("TrsBeamIdxMap")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:193
    CsiBeamIdxMap = dlmixTable("CsiBeamIdxMap")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:194
    CsiZpBeamIdxMap = dlmixTable("CsiZpBeamIdxMap")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:195
    SsbBeamIdxMap = dlmixTable("SsbBeamIdxMap")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:196
    CellIdxInPatternMap = dlmixTable("CellIdxInPatternMap")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:197
    pdschDynamicBfMap = dlmixTable("pdschDynamicBfMap")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:198
    enableIdentityPrecoderMap = dlmixTable("enableIdentityPrecoderMap")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:199
    enableCsiRs32PortsMap = dlmixTable("enableCsiRs32PortsMap")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:200
    DuplexModeMap = dlmixTable("DuplexModeMap")
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:201
    NallTest, __ = size(CFG, nargout=2)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:202
    errCnt = 0
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:203
    detErr = 0
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:204
    nCuphyTV = 0
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:205
    nFapiTV = 0
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:206
    nComp = 0
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:207
    if isnumeric(caseSet):
        caseSetStr = num2str(caseSet)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:210
    else:
        caseSetStr = copy(caseSet)
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:212

    fprintf(
        "DLMIX: genTV = %d, testCompliance = %d, caseSet = %s\n",
        genTV,
        testCompliance,
        caseSetStr,
    )
    fprintf("\nTC#   slotIdx   cell    ssb  pdcch  pdsch  csirs\n")
    fprintf("------------------------------------------------\n")
    for n in arange(1, NallTest).reshape(-1):
        testAlloc = struct()
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:219
        testAlloc.dl = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:220
        testAlloc.ul = copy(0)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:221
        idxSet = copy(n)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:222
        caseNum = CFG[idxSet, 1]
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:223
        slotIdx = CFG[idxSet, 2]
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:224
        if not (
            ismember(caseNum, TcToTest) and mod(caseNum, subSetMod(2)) == subSetMod(1)
        ):
            continue
        rng(caseNum, "threefry")
        SysPar = initSysPar(testAlloc)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:227
        SysPar.SimCtrl.relNum = copy(relNum)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:228
        SysPar.SimCtrl.N_frame = copy(1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:229
        (nCuphyTV, nFapiTV) = _configure_dlmix_tv_outputs(
            SysPar=SysPar,
            caseNum=caseNum,
            TcFapiOnly=TcFapiOnly,
            slotIdx=slotIdx,
            disabled_TC=disabled_TC,
            nCuphyTV=nCuphyTV,
            nFapiTV=nFapiTV,
            genTV=genTV,
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:252
        # config Carrier
        # mu N_grid_size_mu N_ID_CELL Nant_gNB Nant_UE
        idxCfg = CFG[idxSet, 3]
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:259
        _apply_dlmix_carrier_fields(
            SysPar=SysPar,
            CFG_Cell=CFG_Cell,
            idxCfg=idxCfg,
            CellIdxInPatternMap=CellIdxInPatternMap,
            caseNum=caseNum,
            DuplexModeMap=DuplexModeMap,
            MIMO_64TR_TC=MIMO_64TR_TC,
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:290
        # config SSB
        cfg = CFG[idxSet, 4]
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:294
        _populate_dlmix_ssb(
            SysPar=SysPar,
            cfg=cfg,
            CFG_SSB=CFG_SSB,
            caseNum=caseNum,
            MIMO_64TR_TC=MIMO_64TR_TC,
            CellIdxInPatternMap=CellIdxInPatternMap,
            SsbBeamIdxMap=SsbBeamIdxMap,
            beamIdx_ssb_static=beamIdx_ssb_static,
            testAlloc=testAlloc,
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:525
        cfg = CFG[idxSet, 5]
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:528
        _populate_dlmix_pdcch(
            SysPar=SysPar,
            caseNum=caseNum,
            MIMO_64TR_TC=MIMO_64TR_TC,
            cfg=cfg,
            CFG_PDCCH=CFG_PDCCH,
            testAlloc=testAlloc,
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:695
        # read beam id from TV
        _apply_dlmix_pdcch_beamforming(
            SysPar=SysPar,
            caseNum=caseNum,
            CFG=CFG,
            idxSet=idxSet,
            MIMO_64TR_TC=MIMO_64TR_TC,
            beamIdx_pdcch_static=beamIdx_pdcch_static,
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:731
        # config PDSCH
        cfg = CFG[idxSet, 6]
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:737
        _csi_prb_limit = _populate_dlmix_pdsch(
            SysPar=SysPar,
            caseNum=caseNum,
            cfg=cfg,
            CFG_PDSCH=CFG_PDSCH,
            VARY_PRB_NUM=VARY_PRB_NUM,
            CellIdxInPatternMap=CellIdxInPatternMap,
            enableIdentityPrecoderMap=enableIdentityPrecoderMap,
        )
        if _csi_prb_limit is not None:
            PRB_num_w_csi = _csi_prb_limit
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1150
        _apply_dlmix_pdsch_case_fields(
            SysPar=SysPar,
            caseNum=caseNum,
            enableIdentityPrecoderMap=enableIdentityPrecoderMap,
            testAlloc=testAlloc,
            cfg=cfg,
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1164
        _apply_dlmix_pdsch_default_beams(SysPar)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1184
        _apply_dlmix_pdsch_beam_overrides(
            SysPar=SysPar,
            caseNum=caseNum,
            MIMO_64TR_TC=MIMO_64TR_TC,
            beamIdx_pdsch_dynamic=beamIdx_pdsch_dynamic,
            beamIdx_pdsch_static=beamIdx_pdsch_static,
            pdschDynamicBfMap=pdschDynamicBfMap,
            cfg=cfg,
            CFG_PDSCH=CFG_PDSCH,
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1243
        # config CSI-RS
        cfg = CFG[idxSet, 7]
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1248
        for idx in arange(1, length(cfg)).reshape(-1):
            idxCfg = find(
                cellfun(lambda x=None: isequal(x, cfg[idx]), CFG_CSIRS(arange(), 1))
            )
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1250
            SysPar.csirs[idx] = cfgCsirs()
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1251
            SysPar.csirs[idx].CSIType = copy(CFG_CSIRS[idxCfg, 2])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1253
            SysPar.csirs[idx].Row = copy(CFG_CSIRS[idxCfg, 3])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1254
            SysPar.csirs[idx].CDMType = copy(CFG_CSIRS[idxCfg, 4])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1255
            SysPar.csirs[idx].FreqDensity = copy(CFG_CSIRS[idxCfg, 5])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1256
            SysPar.csirs[idx].StartRB = copy(CFG_CSIRS[idxCfg, 6])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1257
            SysPar.csirs[idx].NrOfRBs = copy(CFG_CSIRS[idxCfg, 7])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1258
            if (
                (VARY_PRB_NUM > 0)
                and (
                    ismember(
                        caseNum,
                        concat(
                            [
                                arange(3080, 3111),
                                arange(3128, 3143),
                                arange(3464, 3575),
                                arange(3592, 3703),
                                arange(4584, 4695),
                                arange(4712, 4823),
                            ]
                        ),
                    )
                )
                and (SysPar.csirs[idx].CSIType == csirsType.TRS)
            ):
                TRS_start_PRB_idx = dot(PRB_num_w_csi, 6)
                # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1262
                SysPar.csirs[idx].StartRB = copy(TRS_start_PRB_idx)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1263
            SysPar.csirs[idx].SymbL0 = copy(CFG_CSIRS[idxCfg, 8])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1267
            SysPar.csirs[idx].SymbL1 = copy(CFG_CSIRS[idxCfg, 9])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1268
            SysPar.csirs[idx].ScrambId = copy(CFG_CSIRS[idxCfg, 10])
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1269
            SysPar.csirs[idx].FreqDomain = copy(cell2mat(CFG_CSIRS[idxCfg, 11]))
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1270
            SysPar.csirs[idx].BWPSize = copy(SysPar.carrier.N_grid_size_mu)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1271
            SysPar.csirs[idx].idxUE = copy(idx - 1)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1272
        testAlloc.csirs = copy(length(cfg))
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1274
        _apply_dlmix_csirs_default_beams(SysPar)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1290
        _apply_dlmix_csirs_beam_overrides(
            SysPar=SysPar,
            caseNum=caseNum,
            MIMO_64TR_TC=MIMO_64TR_TC,
            CsiBeamIdxMap=CsiBeamIdxMap,
            TrsBeamIdxMap=TrsBeamIdxMap,
            CsiZpBeamIdxMap=CsiZpBeamIdxMap,
            beamIdx_csirs_static=beamIdx_csirs_static,
            csirsType=csirsType,
        )
        # HARQ TC, 64TR
        _populate_dlmix_prach(
            SysPar=SysPar,
            caseNum=caseNum,
            MIMO_64TR_TC=MIMO_64TR_TC,
            CFG_PRACH=CFG_PRACH,
            testAlloc=testAlloc,
            DuplexModeMap=DuplexModeMap,
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1389
        _apply_dlmix_simulation_fields(
            SysPar=SysPar,
            testAlloc=testAlloc,
            caseNum=caseNum,
            caseSet=caseSet,
            TcFapiOnly=TcFapiOnly,
        )
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1411
        if strcmp(compTvMode, "genCfg"):
            fileName = sprintf("cfg-%04d.yaml", caseNum)
            # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1416
            WriteYaml(fileName, SysPar)
            continue
            # HARQ TC, 64TR XGT
        if _configure_dlmix_harq_case(
            SysPar=SysPar,
            caseNum=caseNum,
            caseSet=caseSet,
            MIMO_64TR_TC=MIMO_64TR_TC,
            enableCsiRs32PortsMap=enableCsiRs32PortsMap,
        ):
            continue
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1479
        # overwrite default BFPforCuphy from the default value 14 to 9 for all MIMO 64TR TCs
        _apply_dlmix_mimo_compression_width(SysPar, caseNum, MIMO_64TR_TC)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1487
        # negative case, invalid prgSize
        _apply_dlmix_invalid_prg_configuration(SysPar, caseNum)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1506
        # save final SysPar passed to nrSimulator into Cfg_<TC#>.yaml
        _write_dlmix_simulation_configuration(SysPar, caseNum)
        SysPar, UE, gNB = nrSimulator(SysPar, nargout=3)
        # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1519
        fprintf(
            "%3d     %2d      %2d      %2d     %2d     %2d    %2d \n",
            CFG[idxSet, 1],
            CFG[idxSet, 2],
            CFG[idxSet, 3],
            length(CFG[idxSet, 4]),
            length(CFG[idxSet, 5]),
            length(CFG[idxSet, 6]),
            length(CFG[idxSet, 7]),
        )
        _plot_dlmix_time_frequency_grid(SysPar, gNB)

    fprintf("------------------------------------------------\n")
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
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1539
    largestTvNum = concat(
        [max(allTvNums(allTvNums < threshold)), max(allTvNums(allTvNums >= threshold))]
    )
    # 5GModel/nr_matlab/test/testCompGenTV_dlmix.m:1540
    fprintf(
        "The largest TV number in the current DLMIX CFG < %d is: %d \n",
        threshold,
        largestTvNum(1),
    )
    fprintf(
        "The largest TV number in the current DLMIX CFG >= %d is: %d \n",
        threshold,
        largestTvNum(2),
    )
    return largestTvNum


if __name__ == "__main__":
    pass


def buildSysParForDlmixCaseLive(case_num, *, relNum=10000, VARY_PRB_NUM=-1):
    """Execute MATLAB's configuration branches and return at nrSimulator."""
    take_captured_syspar_if_any()
    token = select_cfg_case(int(case_num))
    try:
        _translated_testCompGenTV_dlmix(
            int(case_num), "genTV", matlabarray([0, 1]), int(relNum), int(VARY_PRB_NUM)
        )
    except ConfigurationCaptured:
        pass
    finally:
        reset_cfg_case(token)
    return take_captured_syspar()


def buildHarqSysParForDlmixCaseLive(case_num, *, relNum=10000, VARY_PRB_NUM=-1):
    """Execute MATLAB's HARQ branch and capture its emitted configuration."""
    take_captured_syspar_if_any()
    token = select_cfg_case(int(case_num))
    try:
        _translated_testCompGenTV_dlmix(
            "harq", "genTV", matlabarray([0, 1]), int(relNum), int(VARY_PRB_NUM)
        )
    finally:
        reset_cfg_case(token)
    return take_captured_syspar()


def take_captured_syspar_if_any() -> None:
    try:
        take_captured_syspar()
    except RuntimeError:
        pass


__all__ = ["buildHarqSysParForDlmixCaseLive", "buildSysParForDlmixCaseLive"]
