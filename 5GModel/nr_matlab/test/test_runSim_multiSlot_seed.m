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

function test_runSim_multiSlot_seed
% Reject mixed schedule seeds before numerical execution starts.

testDir = tempname;
mkdir(testDir);
cleanup = onCleanup(@() rmdir(testDir, 's'));

firstFile = fullfile(testDir, 'first.yaml');
secondFile = fullfile(testDir, 'second.yaml');
scheduleFile = fullfile(testDir, 'schedule.yaml');
firstConfig.SimCtrl.seed = 11;
firstConfig.testAlloc = struct('dl', 1, 'ul', 0);
secondConfig = firstConfig;
secondConfig.SimCtrl.seed = 12;
WriteYaml(firstFile, firstConfig);
WriteYaml(secondFile, secondConfig);

firstSlot.config = {struct('channels', {{firstFile}})};
firstSlot.slot = 0;
secondSlot.config = {struct('channels', {{secondFile}})};
secondSlot.slot = 1;
schedule.SCHED = {firstSlot, secondSlot};
WriteYaml(scheduleFile, schedule);

try
    runSim_multiSlot(scheduleFile);
catch exception
    assert(strcmp(exception.identifier, 'runSim_multiSlot:MixedSeeds'), ...
        'Expected MixedSeeds, got %s: %s', ...
        exception.identifier, exception.message);
    return;
end
error('Mixed-seed schedule was not rejected.');

end
