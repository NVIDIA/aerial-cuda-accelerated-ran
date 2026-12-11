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

function [LLRseq] = softDemapper_DL(Qams_eq, Ree, table, nl, Nt_data, Nf, nPrb, startPrb, ...
    qam, n_scid)

global SimCtrl

L_UE = nl;
nSym_data = Nt_data;

d_qpsk = table.d_qpsk;
d_qam16 = table.d_qam16;
d_qam64 = table.d_qam64;
d_qam256 = table.d_qam256;

QAM4_LLR = table.QAM4_LLR;
QAM16_LLR = table.QAM16_LLR;
QAM64_LLR = table.QAM64_LLR;
QAM256_LLR = table.QAM256_LLR;

%extract d:
switch qam
    case 2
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
        case 2
            T = QAM4_LLR;
        case 4
            T = QAM16_LLR;
        case 6
            T = QAM64_LLR;
        case 8
            T = QAM256_LLR;
    end
    % Truncate to an fp16 representation
    colfp16 = fp16nv(T, SimCtrl.fp16AlgoSel);
    % Convert back to fp16 for interpolation below
    T = double(colfp16);
end

pam = qam / 2; %number of bits in PAM constellations

%compute LLRs:

nQam = length(Qams_eq);
symbols = reshape(Qams_eq,1,[]);
if SimCtrl.useCuphySoftDemapper == 0
    llr_real = max_pam_LLR(real(symbols),Ree,d,pam);
    llr_imag = max_pam_LLR(imag(symbols),Ree,d,pam);
    llr = zeros(qam,nQam);
    llr(1:2:end,:) = llr_real;
    llr(2:2:end,:) = llr_imag;
else
    llr = reshape(cuPhySoftDemapper(symbols,T,qam,Ree),qam,nQam);
end
llr(isnan(llr)) = 1;
LLRseq = real(llr(:));

return
