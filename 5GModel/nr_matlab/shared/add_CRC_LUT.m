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

function [ y, crc ] = add_CRC_LUT(x,crc_str, crc_table)

%function computes an appends CRC bits

%inputs:
%x       --> input bit sequence
%crc_str --> string indicating which crc polynomial to use

%outputs:
%y      --> input bits + crc
%crc    --> crc bits

%%
%SETUP

if nargin < 3
    useCrcTable = 0;
else
    useCrcTable = 1;
end

switch crc_str
    case '24A'
        g = [1 1 0 0 0 0 1 1 0 0 1 0 0 1 1 0 0 1 1 1 1 1 0 1 1];
        if useCrcTable
            crcTable = crc_table.crcTable_24A;
        end
    case '24B'
        g = [1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 0 0 0 1 1];
        if useCrcTable
            crcTable = crc_table.crcTable_24B;
        end
    case  '24C'
        g = [1 1 0 1 1 0 0 1 0 1 0 1 1 0 0 0 1 0 0 0 1 0 1 1 1];
        if useCrcTable
            crcTable = crc_table.crcTable_24C;
        end
    case '16'
        g = [1 0 0 0 1 0 0 0 0 0 0 1 0 0 0 0 1];
        if useCrcTable
            crcTable = crc_table.crcTable_16;
        end
    case '11'
        g = [1 1 1 0 0 0 1 0 0 0 0 1];
        if useCrcTable
            crcTable = crc_table.crcTable_11;
        end
end

g = logical(g);

%compute constants:
n = length(x);     % number of input bits
r = length(g) - 1; % number of crc bits

%%
%START

%copy sequence:
z = x;

%append zero bits:
z = [z ; zeros(r,1)];

%long division:

% Pack all complete input bytes in one matrix operation.  CRC state updates
% remain sequential by definition, but operate once per byte rather than once
% per bit.  Generate the same 256-entry transition table locally when callers
% do not provide the precomputed loadTable asset.
nBytes = floor(n/8);
if nBytes > 0
    byteBits = reshape(logical(x(1:8*nBytes)),8,nBytes).';
    bytes = uint32(double(byteBits) * (2.^(7:-1:0)).');
else
    bytes = zeros(0,1,'uint32');
end
if ~useCrcTable
    crcTable = localCrcTable(g);
end

crc1 = uint32(0);
mask = uint32(2^r - 1);
for i = 1:nBytes
    topByte = bitshift(crc1,-(r-8));
    pos = bitxor(topByte,bytes(i));
    crc1 = bitxor(bitand(bitshift(crc1,8),mask),uint32(crcTable(double(pos)+1)));
end

% Handle a non-byte-aligned suffix without padding or changing the CRC
% convention used by the original polynomial long division.
if 8*nBytes < n
    polynomial = uint32(sum(double(g(2:end)) .* 2.^(r-1:-1:0)));
    for i = 8*nBytes + 1 : n
        feedback = xor(bitget(crc1,r) ~= 0,logical(x(i)));
        crc1 = bitand(bitshift(crc1,1),mask);
        if feedback
            crc1 = bitxor(crc1,polynomial);
        end
    end
end
crc = logical(bitget(crc1,r:-1:1)).';

%append crc:
y = [x ; crc];

%logical case:
y = logical(y);

end


function table = localCrcTable(g)

persistent tables
r = length(g) - 1;
key = sprintf('r%d_%s',r,char('0' + g));
if ~isempty(tables) && isfield(tables,key)
    table = tables.(key);
    return;
end

mask = uint32(2^r - 1);
polynomial = uint32(sum(double(g(2:end)) .* 2.^(r-1:-1:0)));
table = zeros(256,1,'uint32');
for value = 0:255
    state = bitshift(uint32(value),r-8);
    for bit = 1:8
        feedback = bitget(state,r) ~= 0;
        state = bitand(bitshift(state,1),mask);
        if feedback
            state = bitxor(state,polynomial);
        end
    end
    table(value+1) = state;
end
if isempty(tables)
    tables = struct();
end
tables.(key) = table;

end
