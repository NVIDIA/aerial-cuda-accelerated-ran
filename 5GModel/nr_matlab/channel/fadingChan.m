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

function rxSampSum = fadingChan(txSamp, Chan, SimCtrl, currentTime)
%
% Pass time domain samples through pre-generated fading channel filter
%

txSamp = txSamp.';

Nout = Chan.Nout;
Nin = Chan.Nin;
[~, lenSamp] = size(txSamp);

NbatchSamp = Chan.NbatchSamp;
t_batch = Chan.T_samp*NbatchSamp;
lenFir = Chan.lenFir;
Nbatch = ceil(lenSamp/NbatchSamp);

startBatch = floor(currentTime/t_batch);

chanMatrix = Chan.chanMatrix;

% Apply channel filtering
rxSampSum = zeros(Nout, lenSamp);
for idxOut = 1:Nout
    for idxIn = 1:Nin
        inBuff = zeros(1, lenFir-1);        
        for idxBatch = 1:Nbatch
            startSamp = (idxBatch-1)*NbatchSamp+1;
            endSamp = min(idxBatch*NbatchSamp, lenSamp);
            sampIn = txSamp(idxIn, startSamp:endSamp);                   
            chanBatch = reshape(chanMatrix(idxIn, idxOut, :, ...
                idxBatch+startBatch), [1, lenFir]);
            [sampOut, outBuff] = filter(chanBatch, 1, sampIn, inBuff);
            inBuff = outBuff;
            rxSampSum(idxOut, startSamp:endSamp) = ...
                rxSampSum(idxOut, startSamp:endSamp) + sampOut;
        end
    end
end

rxSampSum = rxSampSum.';

return
