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

function APP = update_APP(c,APP,C2V,V2C,alpha,TannerPar)

%function updates APP using C2V messages from check node c

%inputs:
%c     --> index of check node to be updated
%cC2V  --> compressed C2V message for check node c. Dim: Zc x 4 (min1,min2,sgnPrd,min1_idx)
%V2C   --> V2C message for check node c. Dim: Zc x nNeighors(c) x 2 (abs,sgn)
%Zc    --> lifting size
%alpha --> normalization constant

%%
%PARAMATERS

numNeighbors = TannerPar.numNeighbors(c);       % number of variable nodes connected to check node c
NeighborIdx = TannerPar.NeighborIdx{c};         % indicies of variable nodes connected to check node c. Dim: nNeighbors x 1 
NeighborShift = TannerPar.NeighborShift{c};     % lists expansion cyclic shifts used by variable nodes connected to check node c. Dim: nNeighbors x 1

%%
%START

messages = V2C(:,1:numNeighbors,1) .* V2C(:,1:numNeighbors,2);
shiftedMessages = messages(TannerPar.ReverseLinearIndices{c});
APP(:,NeighborIdx) = shiftedMessages + alpha * reshape(C2V(:,c,1:numNeighbors),size(messages,1),numNeighbors);
