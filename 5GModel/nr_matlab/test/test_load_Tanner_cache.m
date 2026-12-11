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

function test_load_Tanner_cache
% Verify a repeated lifting configuration cannot reuse another table's graph.

clear load_Tanner
for BGN = [1 2]
    if BGN == 1
        nC = 46;
    else
        nC = 42;
    end
    prefix = sprintf('BG%d', BGN);
    indicesField = [prefix '_NeighborIndicies'];
    neighborsField = [prefix '_numNeighbors'];
    shiftsField = [prefix '_NeighborPermutations_LS3'];

    tableA.(indicesField) = repmat({[1 2]}, nC, 1);
    tableA.(neighborsField) = 2 * ones(nC, 1);
    for lift = 1:8
        tableA.(sprintf('%s_NeighborPermutations_LS%d', prefix, lift)) = ...
            repmat({[0 1]}, nC, 1);
    end
    tableB = tableA;
    tableB.(indicesField){1} = [1 3];
    tableB.(shiftsField){1} = [0 3];

    graphA = load_Tanner(BGN, 3, 8, tableA);
    graphB = load_Tanner(BGN, 3, 8, tableB);
    assert(isequal(graphB.NeighborIdx{1}, [1 3]));
    assert(isequal(graphB.NeighborShift{1}, [0 3]));
    assert(~isequal(graphA.NeighborIdx, graphB.NeighborIdx));
    assert(~isequal(graphA.NeighborShift, graphB.NeighborShift));
    assert(isequal(load_Tanner(BGN, 3, 8, tableA), graphA));

    tableC = tableA;
    tableC.(neighborsField)(1) = 1;
    graphC = load_Tanner(BGN, 3, 8, tableC);
    assert(graphC.numNeighbors(1) == 1);
    assert(isequal(load_Tanner(BGN, 3, 8, tableA), graphA));

    clear tableA tableB tableC
end

fprintf('test_load_Tanner_cache: 2/2 PASS\n');
end
