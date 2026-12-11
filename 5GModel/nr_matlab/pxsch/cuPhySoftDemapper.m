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

function out = cuPhySoftDemapper(in, T, QAM_bits, QAM_noise_var)
% Implements symbol demodulation (otherwise known as soft demapping)
% using generated tables, with results intended to provide the same
% outputs as the MATLAB nrSymbolDemodulate() function, but using the
% cuPHY library implementation.
%---------------------------------------------------------------------

% PAM noise is 1/2 QAM noise, assuming noise power is equally
% distributed between the in-phase and quadrature components
in = in(:);
PAM_noise_var = reshape(QAM_noise_var,1,[]) / 2;
if numel(PAM_noise_var) == 1
    PAM_noise_var = repmat(PAM_noise_var,1,numel(in));
end
num_symbols = numel(in);
out = zeros(num_symbols * QAM_bits, 1);

%---------------------------------------------------------------------
PAM_bits = max(QAM_bits / 2, 1);
%---------------------------------------------------------------------

in_phase   = reshape(real(in), 1, length(in));
quadrature = reshape(imag(in), 1, length(in));
LLR_mat    = zeros(QAM_bits, length(in));

if QAM_bits == 1
    LLR_mat = in_phase;
else
    for ii = 1:PAM_bits
        %     LLR_mat(ii * 2 - 1,:) = interp1(T(:,1), T(:,ii+1), in_phase, 'linear');
        LLR_mat(ii * 2 - 1,:) = linearInterp(T(:,1), T(:,ii+1), in_phase);
        if QAM_bits > 1
            %         LLR_mat(ii * 2 - 0,:) = interp1(T(:,1), T(:,ii+1), quadrature, 'linear');
            LLR_mat(ii * 2 - 0,:) = linearInterp(T(:,1), T(:,ii+1), quadrature);
        end
    end
end

% Comment out to save runtime
% if SimCtrl.fp16AlgoSel == 0
%     LLR_mat_fp16 = half(LLR_mat);
% else
%     LLR_mat_fp16 = vfp16(LLR_mat);
% end
% LLR_mat = double(LLR_mat_fp16);

out = LLR_mat .* (1 ./ PAM_noise_var);
out = out(:);

return

function out = linearInterp(x, y, in)

Nx = length(x);
in = reshape(in,1,[]);
% Match find(x > in,1) for every input, including both extrapolation ends.
idx2 = sum(x(:) <= in,1) + 1;
idx2 = min(Nx,max(2,idx2));
idx1 = idx2 - 1;

x1 = x(idx1).';
x2 = x(idx2).';
y1 = y(idx1).';
y2 = y(idx2).';
out = (y2-y1)./(x2-x1).*(in-x1) + y1;

return
