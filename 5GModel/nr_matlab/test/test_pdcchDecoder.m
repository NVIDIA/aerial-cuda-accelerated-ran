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

function test_pdcchDecoder
% Exercise the project-owned PDCCH demodulator and DCI polar decoder.

if exist('nrDCIEncode', 'file') ~= 2
    error('test_pdcchDecoder requires 5G Toolbox for the encode oracle.');
end

rng(527, 'twister');
aggrLevels = [1 2 4 8 16];
payloadSizes = [12 39 43 140 140];
for caseIdx = 1:numel(aggrLevels)
    A = payloadSizes(caseIdx);
    E = 108 * aggrLevels(caseIdx);
    rnti = [0 4660 65535 37 1123];
    nid = 17 + caseIdx;
    scramblingRnti = 100 + caseIdx;
    payload = randi([0 1], A, 1);
    encoded = nrDCIEncode(payload, rnti(caseIdx), E);
    symbols = nrPDCCH(encoded, nid, scramblingRnti);
    ownLlrs = pdcchDecode(symbols, nid, scramblingRnti);
    refLlrs = nrPDCCHDecode(symbols, nid, scramblingRnti, 1);
    assert(isequal(ownLlrs < 0, refLlrs < 0));
    [ownPayload, ownError] = dciDecode(ownLlrs, A, 8, rnti(caseIdx));
    [refPayload, refError] = nrDCIDecode(refLlrs, A, 8, rnti(caseIdx));
    assert(~ownError && ~refError);
    assert(isequal(ownPayload, payload));
    assert(isequal(ownPayload, refPayload));
end

% The RNTI mask must be checked even when the polar codeword is noiseless.
payload = randi([0 1], 39, 1);
encoded = nrDCIEncode(payload, 4660, 216);
symbols = nrPDCCH(encoded, 37, 123);
llrs = pdcchDecode(symbols, 37, 123);
[~, ownError] = dciDecode(llrs, 39, 8, 4661);
[~, refError] = nrDCIDecode(nrPDCCHDecode(symbols, 37, 123, 1), ...
    39, 8, 4661);
assert(ownError && refError);

% Deterministic noisy DCI: SC fails, while CRC-aided L=8 recovers it.
rng(812, 'twister');
payload = randi([0 1], 39, 1);
encoded = nrDCIEncode(payload, 4660, 108);
noise = randn(108, 4);
llrs = 2 * (1 - 2 * double(encoded)) + 1.5 * noise(:, 4);
[~, scError] = dciDecode(llrs, 39, 1, 4660);
tic;
[listPayload, listError] = dciDecode(llrs, 39, 8, 4660);
fallbackSeconds = toc;
[refPayload, refError] = nrDCIDecode(llrs, 39, 8, 4660);
assert(scError && ~listError && ~refError);
assert(isequal(listPayload, payload) && isequal(listPayload, refPayload));

fprintf('test_pdcchDecoder: 7/7 PASS (L=8 list recovery %.3f s)\n', ...
    fallbackSeconds);

end
