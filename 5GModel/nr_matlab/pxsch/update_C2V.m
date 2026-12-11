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

function C2V = update_C2V(c,cC2V,C2V,V2C,TannerPar)

%function updates the C2V message for check node c

%inputs:
%c    --> index of check node to be updated
%cC2V --> compressed C2V message for check node c. Dim: Zc x 4 (min1,min2,sgnPrd,min1_idx)
%V2C  --> V2C message for check node c. Dim: Zc x nNeighors(c) x 2 (abs,sgn)
%Zc   --> lifting size


%%
%PARAMATERS

nNeighbors = TannerPar.numNeighbors(c);         % number of variable nodes connected to check node c
NeighborShift = TannerPar.NeighborShift{c};     % lists expansion cyclic shifts used by variable nodes connected to check node c. Dim: nNeighbors x 1

%%
%START

c2vAbs = repmat(cC2V(:,1),1,nNeighbors);
useSecondMinimum = cC2V(:,4) == (1:nNeighbors);
secondMinimum = repmat(cC2V(:,2),1,nNeighbors);
c2vAbs(useSecondMinimum) = secondMinimum(useSecondMinimum);
c2vSign = cC2V(:,3) .* V2C(:,1:nNeighbors,2);
messages = c2vAbs .* c2vSign;
C2V(:,c,1:nNeighbors) = reshape(messages(TannerPar.ReverseLinearIndices{c}),size(messages,1),1,nNeighbors);


    
    
