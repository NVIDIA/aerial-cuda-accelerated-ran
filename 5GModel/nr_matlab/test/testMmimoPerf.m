% SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
% SPDX-License-Identifier: Apache-2.0
%
% Licensed under the Apache License, Version 2.0 (the "License");
% you may not use this file except in compliance with the License.
% You may obtain a copy of the License at
%
% http://www.apache.org/licenses/LICENSE-2.0
%
% Unless required by applicable law or agreed to in writing, software
% distributed under the License is distributed on an "AS IS" BASIS,
% WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
% See the License for the specific language governing permissions and
% limitations under the License.

delete(gcp('nocreate'));
p = parpool('Processes', 4);
spmd
    maxNumCompThreads(32);
end

try
    [~, nFailPusch] = testPerformance_pusch( ...
        [7702, 7704, 7718, 7720], 0, 1, 7);
    [~, nFailPdsch] = testPerformance_pdsch( ...
        [3702, 3704, 3718, 3720], 0, 1, 7);
    if nFailPusch > 0 || nFailPdsch > 0
        error('testMmimoPerf:PerformanceFailed', ...
            'mMIMO performance failed: PUSCH=%d, PDSCH=%d.', ...
            nFailPusch, nFailPdsch);
    end
catch ME
    delete(gcp('nocreate'));
    rethrow(ME);
end
delete(gcp('nocreate'));
