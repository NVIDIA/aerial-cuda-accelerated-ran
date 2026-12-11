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

function LLR = max_pam_LLR(y,N0,d,m)
 


%%
%SOFT BITS

y = reshape(y,1,[]);
N0 = reshape(N0,1,[]);
y_soft = zeros(m,numel(y),'like',y);

y_soft(1,:) = y;

for i = 1 : (m - 1)
    y_soft(i + 1,:) = d * 2^(m - i) - abs(y_soft(i,:));
end


%%
%MIN DIST

min1_dist = (d + abs(y_soft)).^2;
min2_dist = (abs(y_soft(end,:)) - d).^2;

%%
%LLR

LLR = (1 - 2*(y_soft < 0)) .* (min1_dist - min2_dist) ./ N0;






    
