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

function [scrBlk, errFlag, trBlk, sfn4lsb, hrf, msbIdxOffset] = ...
    bchDecoder(cdBlk, L, Lssb, NcellID)
%bchDecoder Project-owned BCH decoder for TS 38.212 Section 7.1.
%
% This function replaces the MATLAB 5G Toolbox nrBCHDecode call used by the
% SSB receiver. It performs polar rate recovery, a fast successive
% cancellation decode, CRC24C validation, PBCH payload descrambling, and
% payload deinterleaving. CRC failures fall back to CRC-aided successive
% cancellation list decoding.
%
% Inputs:
%   cdBlk   - Rate-matched BCH LLRs. Positive values represent bit zero.
%   L       - Polar decoder list size. Must be a positive power of two.
%   Lssb    - Number of candidate SS/PBCH blocks: 4, 8, or 64.
%   NcellID - Physical cell identity in the range 0 through 1007.
%
% Outputs match the six-output nrBCHDecode interface used by detSsb.m.

if nargin ~= 4
    error('bchDecoder requires cdBlk, L, Lssb, and NcellID.');
end

validateattributes(cdBlk, {'single', 'double'}, {'real', 'vector', 'finite'});
validateattributes(L, {'numeric'}, {'scalar', 'integer', 'positive'});
validateattributes(Lssb, {'numeric'}, {'scalar', 'integer'});
validateattributes(NcellID, {'numeric'}, ...
    {'scalar', 'integer', 'nonnegative', '<=', 1007});
if bitand(uint64(L), uint64(L - 1)) ~= 0
    error('L must be a power of two.');
end
if ~ismember(Lssb, [4 8 64])
    error('Lssb must be 4, 8, or 64.');
end

K = 56;
N = 512;
E = numel(cdBlk);
if E < N
    error('The BCH coded block must contain at least 512 LLRs.');
end

cdBlk = double(cdBlk(:));
recBlk = rate_recover_polar(cdBlk, K, N);
infoIdx = information_indices(K, N, E);
fastDecoded = polar_sc_decode(recBlk, infoIdx);
if crc_passes(fastDecoded)
    decodedCandidate = fastDecoded;
    errFlag = false;
else
    if L == 1
        % A single-path list cannot recover a candidate rejected by SC.
        decodedCandidate = fastDecoded;
        errFlag = true;
    else
        [candidates, pathMetrics] = polar_scl_decode(recBlk, infoIdx, L);
        nPaths = size(candidates, 2);
        decoded = false(K, nPaths);
        crcPassed = false(1, nPaths);
        for pathIdx = 1:nPaths
            decoded(:, pathIdx) = input_deinterleave(candidates(:, pathIdx));
            crcPassed(pathIdx) = crc_passes(decoded(:, pathIdx));
        end

        passingPaths = find(crcPassed);
        if isempty(passingPaths)
            [~, selectedPath] = min(pathMetrics);
            errFlag = true;
        else
            [~, relativeIdx] = min(pathMetrics(passingPaths));
            selectedPath = passingPaths(relativeIdx);
            errFlag = false;
        end
        decodedCandidate = decoded(:, selectedPath);
    end
end
scrBlk = decodedCandidate(1:32);

trBlk = false(24, 1);
sfn4lsb = false(4, 1);
hrf = false;
if Lssb == 64
    msbIdxOffset = false(3, 1);
else
    msbIdxOffset = false;
end

% Match nrBCHDecode: on a CRC failure only the scrambled candidate is
% meaningful; the descrambled payload fields remain zero.
if ~errFlag
    aBar = decode_pbch_payload(scrBlk, Lssb, NcellID);
    trBlk = aBar(1:24);
    sfn4lsb = aBar(25:28);
    hrf = aBar(29);
    if Lssb == 64
        msbIdxOffset = aBar(30:32);
    else
        msbIdxOffset = aBar(30);
    end
end

end


function decoded = polar_sc_decode(channelLlrs, infoIdx)
% Decode the most likely SC path before invoking the expensive list decoder.

isInformation = false(numel(channelLlrs), 1);
isInformation(infoIdx + 1) = true;
[decisions, ~] = sc_decode_node(channelLlrs, isInformation);
decoded = input_deinterleave(decisions(infoIdx + 1));

end


function [decisions, partialSums] = sc_decode_node(llrs, infoMask)
% Recursive min-sum SC decoder. partialSums are the encoded node decisions.

if isscalar(llrs)
    decision = infoMask(1) && llrs(1) < 0;
    decisions = logical(decision);
    partialSums = decisions;
    return;
end

half = numel(llrs) / 2;
upper = llrs(1:half);
lower = llrs(half+1:end);
leftLlrs = sign(upper) .* sign(lower) .* min(abs(upper), abs(lower));
[leftDecisions, leftPartialSums] = sc_decode_node( ...
    leftLlrs, infoMask(1:half));
rightLlrs = lower + (1 - 2 * double(leftPartialSums)) .* upper;
[rightDecisions, rightPartialSums] = sc_decode_node( ...
    rightLlrs, infoMask(half+1:end));
decisions = [leftDecisions; rightDecisions];
partialSums = [xor(leftPartialSums, rightPartialSums); rightPartialSums];

end


function passed = crc_passes(decoded)
% Validate the CRC24C attached to the 32-bit scrambled PBCH payload.

payload = logical(decoded(1:32));
receivedCrc = logical(decoded(33:56));
[~, expectedCrc] = add_CRC_LUT(payload, '24C');
passed = isequal(receivedCrc, logical(expectedCrc(:)));

end


function recBlk = rate_recover_polar(cdBlk, K, N)
% Invert TS 38.212 Section 5.4.1 sub-block interleaving and bit selection.

E = numel(cdBlk);
P = polar_tables('P');
subBlockSize = N / 32;
J = zeros(N, 1);
for idx = 0:N-1
    blockIdx = floor(32 * idx / N);
    J(idx + 1) = P(blockIdx + 1) * subBlockSize + mod(idx, subBlockSize);
end

if E >= N
    y = zeros(N, 1);
    for idx = 0:E-1
        circularIdx = mod(idx, N) + 1;
        y(circularIdx) = y(circularIdx) + cdBlk(idx + 1);
    end
elseif K / E <= 7 / 16
    y = zeros(N, 1);
    y(N - E + 1:N) = cdBlk;
else
    y = 1e4 * ones(N, 1);
    y(1:E) = cdBlk;
end

recBlk = zeros(N, 1);
recBlk(J + 1) = y;

end


function infoIdx = information_indices(K, N, E)
% Derive the K information-bit locations from TS 38.212 Section 5.3.1.2.

Q_N_max = polar_tables('Q_N_max');
Q0N = Q_N_max(Q_N_max < N);
forbidden = [];

if E < N
    P = polar_tables('P');
    subBlockSize = N / 32;
    J = zeros(N, 1);
    for idx = 0:N-1
        blockIdx = floor(32 * idx / N);
        J(idx + 1) = P(blockIdx + 1) * subBlockSize + mod(idx, subBlockSize);
    end
    if K / E <= 7 / 16
        forbidden = J(1:N-E).';
        if E >= 3 * N / 4
            extraEnd = ceil(3 * N / 4 - E / 2) - 1;
        else
            extraEnd = ceil(9 * N / 16 - E / 4) - 1;
        end
        if extraEnd >= 0
            forbidden = [forbidden 0:extraEnd];
        end
    else
        forbidden = J(E+1:N).';
    end
end

available = setdiff(Q0N, forbidden, 'stable');
infoIdx = sort(available(end-K+1:end));

end


function [candidates, pathMetrics] = polar_scl_decode(channelLlrs, infoIdx, L)
% Min-sum SCL decoder. The list is capped by L; polar_transform uses
% vectorized XOR stages to bound the CRC-failure path's MATLAB overhead.

N = numel(channelLlrs);
isInformation = false(N, 1);
isInformation(infoIdx + 1) = true;
decisions = false(N, 1);
pathMetrics = 0;

for bitIdx = 0:N-1
    nPaths = size(decisions, 2);
    bitLlrs = zeros(1, nPaths);
    for pathIdx = 1:nPaths
        bitLlrs(pathIdx) = sc_bit_llr(channelLlrs, ...
            decisions(:, pathIdx), bitIdx);
    end

    if ~isInformation(bitIdx + 1)
        unexpected = bitLlrs < 0;
        pathMetrics = pathMetrics + abs(bitLlrs) .* unexpected;
        continue;
    end

    childDecisions = false(N, 2 * nPaths);
    childMetrics = zeros(1, 2 * nPaths);
    for pathIdx = 1:nPaths
        zeroChild = 2 * pathIdx - 1;
        oneChild = zeroChild + 1;
        childDecisions(:, zeroChild) = decisions(:, pathIdx);
        childDecisions(:, oneChild) = decisions(:, pathIdx);
        childDecisions(bitIdx + 1, oneChild) = true;
        childMetrics(zeroChild) = pathMetrics(pathIdx) + ...
            abs(bitLlrs(pathIdx)) * (bitLlrs(pathIdx) < 0);
        childMetrics(oneChild) = pathMetrics(pathIdx) + ...
            abs(bitLlrs(pathIdx)) * (bitLlrs(pathIdx) >= 0);
    end

    [childMetrics, order] = sort(childMetrics, 'ascend');
    keep = min(L, numel(order));
    decisions = childDecisions(:, order(1:keep));
    pathMetrics = childMetrics(1:keep);
end

candidates = false(numel(infoIdx), size(decisions, 2));
for pathIdx = 1:size(decisions, 2)
    candidates(:, pathIdx) = decisions(infoIdx + 1, pathIdx);
end

end


function llr = sc_bit_llr(alpha, decisions, bitIdx)
% Compute one SC bit LLR from the channel LLRs and prior source decisions.

n = numel(alpha);
if n == 1
    llr = alpha(1);
    return;
end

half = n / 2;
alpha0 = alpha(1:half);
alpha1 = alpha(half+1:end);
if bitIdx < half
    childAlpha = sign(alpha0) .* sign(alpha1) .* ...
        min(abs(alpha0), abs(alpha1));
    llr = sc_bit_llr(childAlpha, decisions(1:half), bitIdx);
else
    leftCodeword = polar_transform(decisions(1:half));
    childAlpha = (1 - 2 * double(leftCodeword)) .* alpha0 + alpha1;
    llr = sc_bit_llr(childAlpha, decisions(half+1:end), bitIdx - half);
end

end


function codeword = polar_transform(sourceBits)
% Apply the Arikan transform used by shared/polar_encode.m.

codeword = logical(sourceBits(:));
n = numel(codeword);
for stage = 0:log2(n)-1
    step = 2^stage;
    blocks = reshape(codeword, 2 * step, []);
    blocks(1:step, :) = xor(blocks(1:step, :), blocks(step+1:end, :));
    codeword = blocks(:);
end

end


function decoded = input_deinterleave(interleaved)
% Invert TS 38.212 Table 5.3.1.1-1 input interleaving.

K = numel(interleaved);
P_IL_max = polar_tables('P_IL_max');
Kmax = 164;
Pi = P_IL_max(P_IL_max >= Kmax - K) - (Kmax - K);
if numel(Pi) ~= K
    error('Invalid polar input-interleaver table.');
end
decoded = false(K, 1);
decoded(Pi + 1) = logical(interleaved(:));

end


function table = polar_tables(name)
% Cache immutable lookup tables once per MATLAB worker.

persistent tables
if isempty(tables)
    tableDir = fileparts(mfilename('fullpath'));
    pData = load(fullfile(tableDir, 'P1.mat'), 'P');
    qData = load(fullfile(tableDir, 'Q_N_max.mat'), 'Q_N_max');
    piData = load(fullfile(tableDir, 'P_IL_max.mat'), 'P_IL_max');
    tables.P = double(pData.P(:));
    tables.Q_N_max = double(qData.Q_N_max(:).');
    tables.P_IL_max = double(piData.P_IL_max(:));
end
table = tables.(name);

end


function aBar = decode_pbch_payload(scrBlk, Lssb, NcellID)
% Invert TS 38.212 Sections 7.1.1 and 7.1.2.

G = [16 23 18 17 8 30 10 6 24 7 0 5 3 2 1 4 ...
     9 11 12 13 14 15 19 20 21 22 25 26 27 28 29 31];

% The two unscrambled SFN bits select the quarter of the Gold sequence.
v = 2 * double(scrBlk(G(8) + 1)) + double(scrBlk(G(9) + 1));
isScrambled = true(32, 1);
jSfn = 0;
jHrf = 10;
jSsb = 11;
for payloadIdx = 0:31
    if ((payloadIdx > 0 && payloadIdx <= 6) || ...
            (payloadIdx >= 24 && payloadIdx <= 27))
        if payloadIdx == 25 || payloadIdx == 26
            isScrambled(G(jSfn + 1) + 1) = false;
        end
        jSfn = jSfn + 1;
    elseif payloadIdx == 28
        isScrambled(G(jHrf + 1) + 1) = false;
    elseif payloadIdx >= 29
        if Lssb == 64
            isScrambled(G(jSsb + 1) + 1) = false;
        end
        jSsb = jSsb + 1;
    end
end

if Lssb == 64
    M = 26;
else
    M = 29;
end
gold = build_Gold_sequence(NcellID, (v + 1) * M);
gold = logical(gold(v * M + 1:(v + 1) * M));
descrambleSequence = false(32, 1);
descrambleSequence(isScrambled) = gold;
interleavedPayload = xor(logical(scrBlk(:)), descrambleSequence);

aBar = false(32, 1);
jSfn = 0;
jHrf = 10;
jSsb = 11;
jOther = 14;
for payloadIdx = 0:31
    if ((payloadIdx > 0 && payloadIdx <= 6) || ...
            (payloadIdx >= 24 && payloadIdx <= 27))
        aBar(payloadIdx + 1) = interleavedPayload(G(jSfn + 1) + 1);
        jSfn = jSfn + 1;
    elseif payloadIdx == 28
        aBar(payloadIdx + 1) = interleavedPayload(G(jHrf + 1) + 1);
    elseif payloadIdx >= 29
        aBar(payloadIdx + 1) = interleavedPayload(G(jSsb + 1) + 1);
        jSsb = jSsb + 1;
    else
        aBar(payloadIdx + 1) = interleavedPayload(G(jOther + 1) + 1);
        jOther = jOther + 1;
    end
end

end
