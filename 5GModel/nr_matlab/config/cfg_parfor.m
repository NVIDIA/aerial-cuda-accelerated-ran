% SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

function cfg_parfor(enable_parfor, numWorkers)
    if enable_parfor
        if isempty(gcp('nocreate'))
            if nargin < 2 || isempty(numWorkers)
                parpool("threads");            % auto-choose worker count
            else
                parpool("threads", numWorkers);
            end
        end
    else
        ps = parallel.Settings;
        ps.Pool.AutoCreate = false;
    end
end
