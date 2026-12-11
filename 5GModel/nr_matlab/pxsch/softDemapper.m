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

function [LLRseq, LLR_demap] = softDemapper(X_est, Ree, table, nl, Nt_data, Nf, nPrb, startPrb, ...
    nl_offset, qam, n_scid, TdiMode, symIdx_data, symIdx_dmrs, dmrsIdx, numDmrsCdmGrpsNoData, isDataPresent)

global SimCtrl

L_UE = nl;
if numDmrsCdmGrpsNoData == 1
    symAll = [min(symIdx_data(1), symIdx_dmrs(1)) : max(symIdx_data(end), symIdx_dmrs(end))];
    nSym_data = length(symAll);
else
    symAll = symIdx_data;
    nSym_data = Nt_data;
end

d_qpsk = table.d_qpsk;
d_qam16 = table.d_qam16;
d_qam64 = table.d_qam64;
d_qam256 = table.d_qam256;

QAM4_LLR = table.QAM4_LLR;
QAM16_LLR = table.QAM16_LLR;
QAM64_LLR = table.QAM64_LLR;
QAM256_LLR = table.QAM256_LLR;

LLR = zeros(8,L_UE,Nf,nSym_data);

Nf_data = 12*nPrb;   % number of subcarriers in FEG
layerQam(1:nl) = qam;      % bits per qam transmited by each layer. Dim: nl x 1
scid_vect(1:nl) = n_scid;  % scrambling id used by each layer. Dim: nl x 1

%FEG frequency index: 
freqIdx = (startPrb - 1)*12 + 1 : (startPrb + nPrb - 1)*12;

%loop over layers:
for s = 1 : nl
    qam = layerQam(s);

    %extract d:
    switch qam
        case {1, 2}
            d = d_qpsk;
        case 4
            d = d_qam16;
        case 6
            d = d_qam64;
        case 8
            d = d_qam256;
    end
    
    if SimCtrl.useCuphySoftDemapper
        switch qam
            case {1, 2}
                T = QAM4_LLR;
            case 4
                T = QAM16_LLR;
            case 6
                T = QAM64_LLR;
            case 8
                T = QAM256_LLR;
        end
        % Truncate to an fp16 representation
        colfp16 = fp16nv(T,  SimCtrl.fp16AlgoSel);
        % Convert back to fp16 for interpolation below
        T = double(colfp16);
    end
    
    pam = qam / 2; %number of bits in PAM constellations
    
    % Gather all symbols in frequency-major order (all times for f=1,
    % followed by all times for f=2), matching the original nested loops.
    x_est_grid = X_est(freqIdx,1:nSym_data,s + nl_offset);
    if qam == 1
        rotations = repmat(exp(-1j*pi/4),Nf_data,1);
        rotations(2:2:end) = exp(-1j*3*pi/4);
        x_est_grid = x_est_grid .* rotations;
    end
    x_est_vec = reshape(x_est_grid.',[],1);

    if TdiMode == 0
        N0_grid = repmat(reshape(Ree(s + nl_offset,freqIdx,1),Nf_data,1),1,nSym_data);
    elseif TdiMode == 1
        dmrsPosition = zeros(1,nSym_data);
        dmrsEnds = cellfun(@(x) x(end),dmrsIdx);
        for t = 1:nSym_data
            position = find(symAll(t) <= dmrsEnds,1);
            if isempty(position)
                position = length(dmrsIdx);
            end
            dmrsPosition(t) = position;
        end
        N0_grid = reshape(Ree(s + nl_offset,freqIdx,dmrsPosition),Nf_data,nSym_data);
    elseif TdiMode == 2
        N0_grid = reshape(Ree(s + nl_offset,freqIdx,1:nSym_data),Nf_data,nSym_data);
    else
        error('TdiMode is not supported');
    end
    N0_vec = reshape(N0_grid.',[],1);

    % Store each demapper result in the preallocated output. Avoid a second
    % qam-by-RE interleaving buffer for every layer in this hot path.
    if SimCtrl.useCuphySoftDemapper == 0
        if qam == 1
            LLR(1,s,freqIdx,:) = permute(reshape(real(x_est_vec), ...
                [1,nSym_data,Nf_data]),[1,3,2]);
        else
            llr_real = max_pam_LLR(real(x_est_vec),N0_vec,d,pam);
            llr_imag = max_pam_LLR(imag(x_est_vec),N0_vec,d,pam);
            LLR(1:2:qam,s,freqIdx,:) = permute(reshape(llr_real, ...
                [pam,nSym_data,Nf_data]),[1,3,2]);
            LLR(2:2:qam,s,freqIdx,:) = permute(reshape(llr_imag, ...
                [pam,nSym_data,Nf_data]),[1,3,2]);
        end
    elseif SimCtrl.useCuphySoftDemapper == 1
        LLR(1:qam,s,freqIdx,:) = permute(reshape( ...
            cuPhySoftDemapper(x_est_vec,T,qam,N0_vec), ...
            [qam,nSym_data,Nf_data]),[1,3,2]);
    elseif SimCtrl.useCuphySoftDemapper == 2
        fp_flag = SimCtrl.fp_flag_pusch_demapper;
        fp_flag_out_llr = SimCtrl.fp_flag_pusch_demapper_out_llr;
        llr_cuphy = cuPhySimplifiedSoftDemapper_Varray(x_est_vec,qam,N0_vec,fp_flag,fp_flag_out_llr);
        LLR(1:qam,s,freqIdx,:) = permute(reshape(llr_cuphy.value, ...
            [qam,nSym_data,Nf_data]),[1,3,2]);
    elseif SimCtrl.useCuphySoftDemapper == 3
        for idx = 1:numel(x_est_vec)
            freqOffset = ceil(idx / nSym_data);
            symOffset = mod(idx - 1,nSym_data) + 1;
            LLR(1:qam,s,freqIdx(freqOffset),symOffset) = ...
                llrNetSoftDemapper(x_est_vec(idx),T,qam,N0_vec(idx));
        end
    else
        error('useCuphySoftDemapper is not supported');
    end

end

LLR(isnan(LLR)) = 1;
LLR = real(LLR);

freqIdx = 12*(startPrb - 1) + 1 : 12*(startPrb + nPrb - 1);
% LLR_demap = LLR(1 : qam, portIdx + 8*n_scid, freqIdx, :);
LLR_demap = LLR(1 : qam, :, freqIdx, :);

%next demap:
LLRseq = LLR_demap(:);

return
