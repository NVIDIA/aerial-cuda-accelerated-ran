# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Line-by-line translation seed for ``nr_matlab/pxsch/rateMatchSeqLenTx.m``."""

from __future__ import annotations

import math
from types import ModuleType as _ModuleType


def _count_pusch_uci_resource_elements(
    numpy_module: _ModuleType,
    symbol_count: int,
    prb_count: int,
    dmrs_symbol_locations: object,
    data_symbol_locations: object,
    start_symbol: int,
    dmrs_cdm_groups_without_data: int,
    data_present: int,
) -> tuple[int, int, int]:
    """Count UL-SCH and UCI resource elements, including capacity after the first DMRS."""
    pusch_resource_elements_per_symbol = (
        numpy_module.ones((int(symbol_count), 1), dtype=numpy_module.float64)
        * int(prb_count)
        * 12
    )
    ulsch_resource_elements_per_symbol = pusch_resource_elements_per_symbol.copy()
    relative_dmrs_symbols = (
        numpy_module.asarray(dmrs_symbol_locations, dtype=numpy_module.int64).reshape(
            -1
        )
        - int(start_symbol)
        + 1
    )
    relative_data_symbols = (
        numpy_module.asarray(data_symbol_locations, dtype=numpy_module.int64).reshape(
            -1
        )
        - int(start_symbol)
        + 1
    )
    relative_dmrs_symbols = relative_dmrs_symbols[
        (relative_dmrs_symbols >= 1) & (relative_dmrs_symbols <= int(symbol_count))
    ]
    relative_data_symbols = relative_data_symbols[
        (relative_data_symbols >= 1) & (relative_data_symbols <= int(symbol_count))
    ]
    if relative_dmrs_symbols.size:
        if int(dmrs_cdm_groups_without_data) == 1 and data_present:
            ulsch_resource_elements_per_symbol[relative_dmrs_symbols - 1, :] = (
                0.5 * ulsch_resource_elements_per_symbol[relative_dmrs_symbols - 1, :]
            )
        else:
            ulsch_resource_elements_per_symbol[relative_dmrs_symbols - 1, :] = 0
    ulsch_resource_element_count = int(
        numpy_module.sum(ulsch_resource_elements_per_symbol)
    )
    uci_resource_elements_per_symbol = pusch_resource_elements_per_symbol.copy()
    if relative_dmrs_symbols.size:
        uci_resource_elements_per_symbol[relative_dmrs_symbols - 1, :] = 0
    uci_resource_element_count = int(numpy_module.sum(uci_resource_elements_per_symbol))
    if relative_dmrs_symbols.size:
        data_symbols_after_first_dmrs = relative_data_symbols[
            relative_dmrs_symbols[0] < relative_data_symbols
        ]
        first_uci_data_symbol = (
            int(data_symbols_after_first_dmrs[0])
            if data_symbols_after_first_dmrs.size
            else None
        )
    else:
        first_uci_data_symbol = 1
    uci_resource_elements_from_first_data_symbol = (
        0
        if first_uci_data_symbol is None
        else int(
            numpy_module.sum(
                uci_resource_elements_per_symbol[first_uci_data_symbol - 1 :]
            )
        )
    )
    return (
        ulsch_resource_element_count,
        uci_resource_element_count,
        uci_resource_elements_from_first_data_symbol,
    )


def rateMatchSeqLenTx(
    nBitsHarq,
    nBitsCsi1,
    nBitsCsi2,
    pduBitmap,
    alphaScaling,
    betaOffsetHarqAck,
    betaOffsetCsi1,
    betaOffsetCsi2,
    nPuschSym,
    dataSymLoc_array,
    dmrsSymLoc_array,
    nPrb,
    Nl,
    Qm,
    C,
    K,
    codeRate,
    startSym,
    numDmrsCdmGrpsNoData,
):
    np = _import_numpy()
    alpha = alphaScalingToAlphaMapping(alphaScaling)
    betaOffsetPusch = betaOffsetHarqMapping(betaOffsetHarqAck)
    isDataPresent = int(pduBitmap) & 1

    mUlsch, mScUciSum, mScUciSumFroml0 = _count_pusch_uci_resource_elements(
        numpy_module=np,
        symbol_count=nPuschSym,
        prb_count=nPrb,
        dmrs_symbol_locations=dmrsSymLoc_array,
        data_symbol_locations=dataSymLoc_array,
        start_symbol=startSym,
        dmrs_cdm_groups_without_data=numDmrsCdmGrpsNoData,
        data_present=isDataPresent,
    )

    CodedBitsSum = int(K) * int(C)

    if int(nBitsHarq) <= 2:
        nBitsAckRvd = 2
    else:
        nBitsAckRvd = 0

    qPrimeAck_rvd, G_harq_rvd = rateMatchAck(
        isDataPresent=isDataPresent,
        oAck=nBitsAckRvd,
        betaOffsetPusch=betaOffsetPusch,
        mScUciSum=mScUciSum,
        CodedBitsSum=CodedBitsSum,
        alpha=alpha,
        mScUciSumFroml0=mScUciSumFroml0,
        nl=Nl,
        qam=Qm,
        codeRate=codeRate,
    )
    qPrimeAck, G_harq = rateMatchAck(
        isDataPresent=isDataPresent,
        oAck=nBitsHarq,
        betaOffsetPusch=betaOffsetPusch,
        mScUciSum=mScUciSum,
        CodedBitsSum=CodedBitsSum,
        alpha=alpha,
        mScUciSumFroml0=mScUciSumFroml0,
        nl=Nl,
        qam=Qm,
        codeRate=codeRate,
    )

    if int(nBitsCsi1):
        betaOffsetPusch = betaOffsetCsiMapping(betaOffsetCsi1)
        lCsi1 = crcLength(nBitsCsi1)
        QPrimeAckCsi1 = qPrimeAck if int(nBitsHarq) > 2 else qPrimeAck_rvd
        firstTermCsi1 = firstTerm(
            isDataPresent=isDataPresent,
            oUci=nBitsCsi1,
            lUci=lCsi1,
            betaOffsetPusch=betaOffsetPusch,
            mScUciSum=mScUciSum,
            CodeBlockSizeSum=CodedBitsSum,
            R=codeRate,
            Qm=Qm,
        )
        if isDataPresent:
            qPrimeCsi1 = min(
                firstTermCsi1, math.ceil(alpha * mScUciSum) - QPrimeAckCsi1
            )
        elif int(nBitsCsi2):
            qPrimeCsi1 = min(firstTermCsi1, mScUciSum - QPrimeAckCsi1)
        else:
            qPrimeCsi1 = mScUciSum - QPrimeAckCsi1
        G_csi1 = int(Nl) * int(qPrimeCsi1) * int(Qm)
    else:
        qPrimeCsi1 = 0
        G_csi1 = 0

    if int(nBitsCsi2):
        betaOffsetPusch = betaOffsetCsiMapping(betaOffsetCsi2)
        lCsi2 = crcLength(nBitsCsi2)
        QPrimeAckCsi2 = qPrimeAck if int(nBitsHarq) > 2 else 0
        firstTermCsi2 = firstTerm(
            isDataPresent=isDataPresent,
            oUci=nBitsCsi2,
            lUci=lCsi2,
            betaOffsetPusch=betaOffsetPusch,
            mScUciSum=mScUciSum,
            CodeBlockSizeSum=CodedBitsSum,
            R=codeRate,
            Qm=Qm,
        )
        if isDataPresent:
            qPrimeCsi2 = min(
                firstTermCsi2, math.ceil(alpha * mScUciSum) - QPrimeAckCsi2 - qPrimeCsi1
            )
        else:
            qPrimeCsi2 = mScUciSum - QPrimeAckCsi2 - qPrimeCsi1
        G_csi2 = int(Nl) * int(qPrimeCsi2) * int(Qm)
    else:
        G_csi2 = 0

    G_Ulsch = mUlsch * int(Qm) * int(Nl)
    if isDataPresent:
        G = G_Ulsch - G_harq * (nBitsAckRvd == 0) - G_csi1 - G_csi2
    else:
        G = 0
    return int(G_harq), int(G_harq_rvd), int(G_csi1), int(G_csi2), int(G)


def rateMatchSeqLen(
    nBitsHarq,
    nBitsCsi1,
    pduBitmap,
    alphaScaling,
    betaOffsetHarqAck,
    betaOffsetCsi1,
    nPuschSym,
    dataSymLoc_array,
    dmrsSymLoc_array,
    nPrb,
    Nl,
    Qm,
    C,
    K,
    codeRate,
    startSym,
    numDmrsCdmGrpsNoData,
):
    """Receive-side first pass matching MATLAB ``rateMatchSeqLen.m``.

    CSI-Part-2 presence limits CSI-Part-1 capacity, but its decoded payload
    size is not known and no CSI-Part-2 rate-matched region is allocated yet.
    Reuse the common arithmetic with a one-bit presence sentinel, then remove
    that sentinel's allocation from the returned UL-SCH capacity.
    """

    csi2_present = bool(int(pduBitmap) & (1 << 5))
    G_harq, G_harq_rvd, G_csi1, G_csi2_sentinel, G = rateMatchSeqLenTx(
        nBitsHarq=nBitsHarq,
        nBitsCsi1=nBitsCsi1,
        nBitsCsi2=int(csi2_present),
        pduBitmap=pduBitmap,
        alphaScaling=alphaScaling,
        betaOffsetHarqAck=betaOffsetHarqAck,
        betaOffsetCsi1=betaOffsetCsi1,
        betaOffsetCsi2=betaOffsetCsi1,
        nPuschSym=nPuschSym,
        dataSymLoc_array=dataSymLoc_array,
        dmrsSymLoc_array=dmrsSymLoc_array,
        nPrb=nPrb,
        Nl=Nl,
        Qm=Qm,
        C=C,
        K=K,
        codeRate=codeRate,
        startSym=startSym,
        numDmrsCdmGrpsNoData=numDmrsCdmGrpsNoData,
    )
    if int(pduBitmap) & 1:
        G += G_csi2_sentinel
    return G_harq, G_harq_rvd, G_csi1, G


def rateMatchAck(
    isDataPresent,
    oAck,
    betaOffsetPusch,
    mScUciSum,
    CodedBitsSum,
    alpha,
    mScUciSumFroml0,
    nl,
    qam,
    codeRate,
):
    lAck = crcLength(oAck)
    firstTermAck = firstTerm(
        isDataPresent=isDataPresent,
        oUci=oAck,
        lUci=lAck,
        betaOffsetPusch=betaOffsetPusch,
        mScUciSum=mScUciSum,
        CodeBlockSizeSum=CodedBitsSum,
        R=codeRate,
        Qm=qam,
    )
    secondTermAck = math.ceil(alpha * mScUciSumFroml0)
    Qack = min(firstTermAck, secondTermAck)
    EAck = int(nl) * Qack * int(qam)
    return Qack, EAck


def crcLength(nBits):
    nBits = int(nBits)
    if nBits <= 11:
        return 0
    if nBits <= 19:
        return 6
    return 11


def firstTerm(
    isDataPresent, oUci, lUci, betaOffsetPusch, mScUciSum, CodeBlockSizeSum, R, Qm
):
    if isDataPresent:
        numerator = (int(oUci) + int(lUci)) * betaOffsetPusch * int(mScUciSum)
        denominator = int(CodeBlockSizeSum)
    else:
        numerator = (int(oUci) + int(lUci)) * betaOffsetPusch
        denominator = float(R) * int(Qm)
    return math.ceil(numerator / denominator)


def alphaScalingToAlphaMapping(alphaScaling):
    return {0: 0.5, 1: 0.65, 2: 0.8, 3: 1}[int(alphaScaling)]


def betaOffsetHarqMapping(betaOffsetHarqAck):
    return {
        0: 1.000,
        1: 2.000,
        2: 2.500,
        3: 3.125,
        4: 4.000,
        5: 5.000,
        6: 6.250,
        7: 8.000,
        8: 10.000,
        9: 12.625,
        10: 15.875,
        11: 20.000,
        12: 31.000,
        13: 50.000,
        14: 80.000,
        15: 126.000,
    }[int(betaOffsetHarqAck)]


def betaOffsetCsiMapping(betaOffsetCsi):
    return {
        0: 1.125,
        1: 1.250,
        2: 1.375,
        3: 1.625,
        4: 1.750,
        5: 2.000,
        6: 2.250,
        7: 2.500,
        8: 2.875,
        9: 3.125,
        10: 3.500,
        11: 4.000,
        12: 5.000,
        13: 6.250,
        14: 8.000,
        15: 10.000,
        16: 12.625,
        17: 15.875,
        18: 20.000,
    }[int(betaOffsetCsi)]


def _import_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to run native PUSCH UCI rate matching"
        ) from exc
    return np
