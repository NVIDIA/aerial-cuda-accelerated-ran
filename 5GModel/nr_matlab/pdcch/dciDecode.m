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

function [payload, crcError] = dciDecode(dcicw, A, L, rnti)
%dciDecode Decode a rate-matched DCI polar codeword and validate CRC24C.
%
% This project-owned function replaces the 5G Toolbox nrDCIDecode call used
% by detPdcch.m. It performs polar rate recovery, input deinterleaving, RNTI
% CRC unmasking, and CRC24C validation. A fast SC path is attempted first;
% CRC failure falls back to CRC-aided successive-cancellation list decoding.

if nargin < 2
    error('dciDecode requires dcicw and A.');
end
if nargin < 3 || isempty(L)
    L = 8;
end
if nargin < 4 || isempty(rnti)
    rnti = 0;
end

validateattributes(dcicw, {'single', 'double'}, ...
    {'real', 'vector', 'finite', 'nonempty'});
validateattributes(A, {'numeric'}, ...
    {'scalar', 'integer', 'positive', '<=', 140});
validateattributes(L, {'numeric'}, {'scalar', 'integer', 'positive'});
validateattributes(rnti, {'numeric'}, ...
    {'scalar', 'integer', 'nonnegative', '<=', 65535});
if bitand(uint64(L), uint64(L - 1)) ~= 0
    error('L must be a power of two.');
end

K = double(A) + 24;
rateMatchedLlrs = double(dcicw(:));
E = numel(rateMatchedLlrs);
if K > E
    error('The DCI payload plus CRC (%d bits) exceeds E=%d.', K, E);
end

N = codeblock_size(K, E);
encodedLlrs = rate_recover(rateMatchedLlrs, N, K, E);
infoIdx = information_indices(N, K, E);

fastCandidate = polar_sc_decode(encodedLlrs, infoIdx);
[payload, crcPassed] = decode_candidate(fastCandidate, A, rnti);
if crcPassed
    crcError = 0;
    return;
end
if L == 1
    % No alternate path exists; avoid the expensive list traversal.
    crcError = 1;
    return;
end

[candidates, pathMetrics] = polar_scl_decode(encodedLlrs, infoIdx, L);
nPaths = size(candidates, 2);
candidatePayloads = false(A, nPaths);
crcPassed = false(1, nPaths);
for pathIdx = 1:nPaths
    [candidatePayloads(:, pathIdx), crcPassed(pathIdx)] = ...
        decode_candidate(candidates(:, pathIdx), A, rnti);
end

passingPaths = find(crcPassed);
if isempty(passingPaths)
    [~, selectedPath] = min(pathMetrics);
    crcError = 1;
else
    [~, relativeIdx] = min(pathMetrics(passingPaths));
    selectedPath = passingPaths(relativeIdx);
    crcError = 0;
end
payload = double(candidatePayloads(:, selectedPath));

end


function N = codeblock_size(K, E)

ceilLogE = ceil(log2(E));
if E <= (9 / 8) * 2^(ceilLogE - 1) && K / E < 9 / 16
    n1 = ceilLogE - 1;
else
    n1 = ceilLogE;
end
n2 = ceil(log2(K / (1 / 8)));
N = 2^max(min([n1 n2 9]), 5);

end


function encodedLlrs = rate_recover(llrs, N, K, E)

P = polar_tables('P');
subBlockSize = N / 32;
J = zeros(N, 1);
for idx = 0:N-1
    blockIdx = floor(32 * idx / N);
    J(idx + 1) = P(blockIdx + 1) * subBlockSize + mod(idx, subBlockSize);
end

yLlrs = zeros(N, 1);
if E >= N
    for idx = 0:E-1
        circularIdx = mod(idx, N) + 1;
        yLlrs(circularIdx) = yLlrs(circularIdx) + llrs(idx + 1);
    end
elseif K / E <= 7 / 16
    yLlrs(N-E+1:N) = llrs;
else
    yLlrs(1:E) = llrs;
    yLlrs(E+1:N) = Inf;
end

encodedLlrs = zeros(N, 1);
encodedLlrs(J + 1) = yLlrs;

end


function infoIdx = information_indices(N, K, E)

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
if numel(available) < K
    error('Unable to select %d DCI polar information positions.', K);
end
infoIdx = sort(available(end-K+1:end));

end


function decoded = polar_sc_decode(channelLlrs, infoIdx)

isInformation = false(numel(channelLlrs), 1);
isInformation(infoIdx + 1) = true;
[decisions, ~] = sc_decode_node(channelLlrs, isInformation);
decoded = decisions(infoIdx + 1);

end


function [decisions, partialSums] = sc_decode_node(llrs, infoMask)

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


function [candidates, pathMetrics] = polar_scl_decode(channelLlrs, infoIdx, L)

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

codeword = logical(sourceBits(:));
n = numel(codeword);
for stage = 0:log2(n)-1
    step = 2^stage;
    blocks = reshape(codeword, 2 * step, []);
    blocks(1:step, :) = xor(blocks(1:step, :), blocks(step+1:end, :));
    codeword = blocks(:);
end

end


function [payload, passed] = decode_candidate(interleaved, A, rnti)

K = numel(interleaved);
P_IL_max = polar_tables('P_IL_max');
Kmax = 164;
Pi = P_IL_max(P_IL_max >= Kmax - K) - (Kmax - K);
if numel(Pi) ~= K
    error('Invalid DCI polar input-interleaver table.');
end

decoded = false(K, 1);
decoded(Pi + 1) = logical(interleaved(:));
payloadLogical = decoded(1:A);
receivedCrc = decoded(A+1:end);
rntiBits = logical(bitget(uint16(rnti), 16:-1:1).');
receivedCrc(end-15:end) = xor(receivedCrc(end-15:end), rntiBits);
[~, expectedCrc] = add_CRC_LUT([ones(24, 1); double(payloadLogical)], '24C');
passed = isequal(receivedCrc, logical(expectedCrc(:)));
payload = double(payloadLogical);

end


function table = polar_tables(name)

persistent tables
if isempty(tables)
    tableDir = fullfile(fileparts(mfilename('fullpath')), '..', ...
        'standalone', 'standalone_polar_encoder');
    pData = load(fullfile(tableDir, 'P1.mat'), 'P');
    qData = load(fullfile(tableDir, 'Q_N_max.mat'), 'Q_N_max');
    piData = load(fullfile(tableDir, 'P_IL_max.mat'), 'P_IL_max');
    tables.P = double(pData.P(:));
    tables.Q_N_max = double(qData.Q_N_max(:).');
    tables.P_IL_max = double(piData.P_IL_max(:));
end
table = tables.(name);

end
