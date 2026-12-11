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

function [derateCbs,nV_parity,derateCbsIndices,derateCbsIndicesSizes] = derate_match(LLR_demap, BGN, C, qam, ...
    K, F, K_prime, Zc, nl, N_data, rvIdx, Nref,G)

%Function undos rate matching. Takes LLRs of recieved bits and organizes
%them into LLRs of codeblocks.

%follows TS 38.212 section 5.4.2

%inputs:
%LLR_demap    --> demaped and descrambled LLRs

%outputs:
%deRateCbs    --> derate matched codeblocks
%nV_parity    --> number of parity nodes

%%
%PARAMATERS

%coding paramaters:
% BGN = PuschCfg.coding.BGN;         % 1 or 2. Indicates which base graph used
% C  = PuschCfg.coding.C;            % number of codeblocks
% qam = PuschCfg.coding.qam;         % bits per qam
% K = PuschCfg.coding.K;             % number of systematic bits per codeblock
% F = PuschCfg.coding.F;             % number of filler bits per codeblock
% K_prime = PuschCfg.coding.K_prime; %number of CRC encoded bits per codeblock (no filler)
% Zc = PuschCfg.coding.Zc;           % lifting size
%
% %allocation paramaters:
% nl = PuschCfg.mimo.nl;             % number of layers transmited by user
% N_data = PuschCfg.alloc.N_data;    % number of TF data resources in allocation

%%
%SIZE

%number of bits to be transmitted:
% G = N_data * qam * nl;

%derive number of rate matched bits per codeblock:
bitsPerLayerSymbol = nl * qam;
nLargeBlocks = mod(G / bitsPerLayerSymbol,C);
E = repmat(bitsPerLayerSymbol * floor(G / (C * bitsPerLayerSymbol)),C,1);
if nLargeBlocks > 0
    E(C-nLargeBlocks+1:C) = E(C-nLargeBlocks+1:C) + bitsPerLayerSymbol;
end


% apply LBMR
if BGN == 1
    N = Zc*66;
else
    N = Zc*50;
end


if Nref > 0
    N_cb = min(N, Nref);
else
    N_cb = N;
end


%%
%START

derateCbs = zeros(N,C);
derateCbsIndices = zeros(N,C);
derateCbsIndicesSizes = zeros(C,1);
current_bit = 0;

if BGN == 1
    switch rvIdx
        case 0
            k0 = 0;
        case 1
            k0 = floor(17*N_cb/(66*Zc))*Zc;
        case 2
            k0 = floor(33*N_cb/(66*Zc))*Zc;
        case 3
            k0 = floor(56*N_cb/(66*Zc))*Zc;
        otherwise
            error('rv is not supported...\n');
    end
elseif BGN == 2
    switch rvIdx
        case 0
            k0 = 0;
        case 1
            k0 = floor(13*N_cb/(50*Zc))*Zc;
        case 2
            k0 = floor(25*N_cb/(50*Zc))*Zc;
        case 3
            k0 = floor(43*N_cb/(50*Zc))*Zc;
        otherwise
            error('rv is not supported...\n');
    end
else
    error('BGN is not supported...\n');
end

%number of variable nodes:
if(BGN == 1)
    maxLLRPerCb    = Zc * 66;
    maxParityNodes = 46;
else
    maxLLRPerCb    = Zc * 50;
    maxParityNodes = 42;
end
nLLRPerCb    = min(floor(G / C) + k0, maxLLRPerCb);
nSymLLRPerCb = K - F - 2*Zc;
nParLLRPerCb = nLLRPerCb - nSymLLRPerCb;
nV_parity    = max(4, min(ceil(nParLLRPerCb / Zc), maxParityNodes));


circle = mod(k0 + (0:N_cb-1),N_cb) + 1;
validPosition = (circle <= (K_prime - 2*Zc)) | (circle > (K - 2*Zc));
validCircle = circle(validPosition);

for c = 1 : C

    %recover llrs corresponding to this codeblock:
    LLR_c = LLR_demap(current_bit + 1 : sum(E(1 : c)));

    %de-interleave:
    LLR_c = reshape(LLR_c, qam, E(c) / qam);
    LLR_c = LLR_c';
    LLR_c = LLR_c(:);

    % Undo bit selection using the same circular index sequence as the
    % transmitter.  If no destination can reach the saturation threshold,
    % accumarray is exactly equivalent to the scalar update loop.  Retain an
    % exact sequential fallback for rare saturated, sign-changing sequences.
    selected = validCircle(mod(0:E(c)-1,numel(validCircle)) + 1).';
    derateCbsIndices(1:E(c),c) = selected;
    if E(c) <= numel(validCircle)
        % No circular-buffer repetition: every destination is unique.
        derateCbs(selected,c) = LLR_c;
    elseif E(c) < 8192
        % Avoid accumarray setup for short repeated sequences.
        for k = 1:E(c)
            idx = selected(k);
            cur_llr = derateCbs(idx,c) + LLR_c(k);
            derateCbs(idx,c) = max(-10000,min(10000,cur_llr));
        end
    else
        absoluteTotals = accumarray(selected,abs(LLR_c),[N,1],@sum,0);
        if all(absoluteTotals <= 10000)
        derateCbs(:,c) = accumarray(selected,LLR_c,[N,1],@sum,0);
        else
            for k = 1:E(c)
                idx = selected(k);
                cur_llr = derateCbs(idx,c) + LLR_c(k);
                derateCbs(idx,c) = max(-10000,min(10000,cur_llr));
            end
        end
    end

    derateCbsIndicesSizes(c) = E(c);

    %update current bit:
    current_bit = current_bit + E(c);
end

%add filler bits:
derateCbs(K_prime - 2*Zc + 1 : (K - 2*Zc),:) = 10000;
%for c = 1:size(derateCbs,2)
%    for idx = K_prime - 2*Zc + 1 : (K - 2*Zc)
%        line = sprintf('c,outIdx,inIdx,llr,%05d,%05d,%05d,%f',c,idx,99998,derateCbs(idx,c));
%        display([' ',line]);
%    end
%end

% threshold LLRs to match cuPHY
derateCbs(derateCbs > 10000)  = 10000;
derateCbs(derateCbs < -10000) = -10000;

% Adjust for Matlab to C indexing, includes padding used in C
derateCbsIndices = derateCbsIndices + 2*Zc - 1;



end
