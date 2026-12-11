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

function dcicw = pdcchDecode(symbols, nID, rnti)
%pdcchDecode Soft-demodulate and descramble PDCCH QPSK symbols.
%
% This project-owned function replaces the 5G Toolbox nrPDCCHDecode call
% used by detPdcch.m. Positive output LLRs represent bit zero.

if nargin ~= 3
    error('pdcchDecode requires symbols, nID, and rnti.');
end

validateattributes(symbols, {'single', 'double'}, {'vector', 'finite'});
validateattributes(nID, {'numeric'}, ...
    {'scalar', 'integer', 'nonnegative', '<=', 65535});
validateattributes(rnti, {'numeric'}, ...
    {'scalar', 'integer', 'nonnegative', '<=', 65535});

symbols = double(symbols(:));
dcicw = zeros(2 * numel(symbols), 1);
dcicw(1:2:end) = real(symbols);
dcicw(2:2:end) = imag(symbols);

cInit = mod(double(rnti) * 2^16 + double(nID), 2^31);
scramblingSequence = build_Gold_sequence(cInit, numel(dcicw));
dcicw = dcicw .* (1 - 2 * double(scramblingSequence(:)));

end
