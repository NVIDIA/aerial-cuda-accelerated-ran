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

function test_bchDecoder
% Round-trip the project-owned BCH decoder for every supported Lssb value.

rng(17, 'twister');
for Lssb = [4 8 64]
    for testIdx = 1:3
        NcellID = randi([0 1007]);
        payload = randi([0 2^24 - 1]);
        SFN = randi([0 1023]);
        nHf = randi([0 1]);
        if Lssb == 4
            blockIdx = randi([0 3]);
        elseif Lssb == 8
            blockIdx = randi([0 7]);
        else
            blockIdx = randi([0 63]);
        end
        kSsb = randi([0 31]);

        scrambled = pbch_payload_coding(payload, SFN, nHf, blockIdx, ...
            NcellID, Lssb, kSsb);
        [withCrc, ~] = add_CRC_LUT(scrambled(:), '24C');
        [encoded, N] = polar_encode(withCrc, 56, 864);
        rateMatched = polar_rate_match(encoded, N, 56, 864);
        llrs = 20 * (1 - 2 * double(rateMatched));

        [scrBlk, errFlag, trBlk, sfn4lsb, hrf, msbIdxOffset] = ...
            bchDecoder(llrs, 8, Lssb, NcellID);

        assert(~errFlag);
        assert(isequal(scrBlk, logical(scrambled(:))));
        assert(isequal(trBlk, logical((dec2bin(payload, 24) - '0').')));
        sfnBits = dec2bin(SFN, 4) - '0';
        assert(isequal(sfn4lsb, logical(sfnBits(end-3:end).')));
        assert(isequal(hrf, logical(nHf)));
        if Lssb == 64
            blockBits = dec2bin(blockIdx, 6) - '0';
            assert(isequal(msbIdxOffset, logical(blockBits(1:3).')));
        else
            assert(isequal(msbIdxOffset, logical(kSsb >= 16)));
        end

        % R2024a 5G Toolbox remains a validation oracle when installed, but
        % the replacement itself has no Toolbox runtime dependency.
        if exist('nrBCHDecode', 'file') == 2
            [refScr, refErr, refTr, refSfn, refHrf, refOffset] = ...
                nrBCHDecode(llrs, 8, Lssb, NcellID);
            assert(isequal(scrBlk, refScr));
            assert(isequal(errFlag, refErr));
            assert(isequal(trBlk, refTr));
            assert(isequal(sfn4lsb, refSfn));
            assert(isequal(hrf, refHrf));
            assert(isequal(msbIdxOffset, refOffset));
        end
    end
end

% A reproducible noisy block where SC misses but the CRC-aided list finds
% the transmitted BCH candidate. The first 40 columns advance the RNG to
% the second trial at sigma=10 from the seeded noise search.
rng(231, 'twister');
scrambled = pbch_payload_coding(123456, 513, 0, 1, 37, 4, 3);
[withCrc, ~] = add_CRC_LUT(scrambled(:), '24C');
[encoded, N] = polar_encode(withCrc, 56, 864);
rateMatched = polar_rate_match(encoded, N, 56, 864);
noise = randn(864, 42);
llrs = 4 * (1 - 2 * double(rateMatched)) + 10 * noise(:, 42);
[~, scError] = bchDecoder(llrs, 1, 4, 37);
[listScr, listError] = bchDecoder(llrs, 8, 4, 37);
assert(scError && ~listError);
assert(isequal(listScr, logical(scrambled(:))));
if exist('nrBCHDecode', 'file') == 2
    [refScr, refError] = nrBCHDecode(llrs, 8, 4, 37);
    assert(~refError && isequal(listScr, refScr));
end

% With no valid CRC path, the Toolbox returns the scrambled candidate but
% zeros the descrambled PBCH payload outputs. Keep that failure contract.
rng(19, 'twister');
llrs = randn(864, 1);
tic;
[scrBlk, errFlag, trBlk, sfn4lsb, hrf, msbIdxOffset] = ...
    bchDecoder(llrs, 8, 4, 1);
fallbackSeconds = toc;
assert(errFlag);
assert(~any(trBlk) && ~any(sfn4lsb) && ~hrf && ~msbIdxOffset);
if exist('nrBCHDecode', 'file') == 2
    [refScr, refErr, refTr, refSfn, refHrf, refOffset] = ...
        nrBCHDecode(llrs, 8, 4, 1);
    assert(logical(refErr) && isequal(scrBlk, refScr));
    assert(isequal(trBlk, refTr) && isequal(sfn4lsb, refSfn));
    assert(isequal(hrf, refHrf) && isequal(msbIdxOffset, refOffset));
end

fprintf('test_bchDecoder: 11/11 PASS (L=8 CRC-failure fallback %.3f s)\n', ...
    fallbackSeconds);

end
