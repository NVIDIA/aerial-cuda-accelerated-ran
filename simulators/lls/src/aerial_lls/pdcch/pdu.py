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

"""Channel-owned PDCCH/DCI MAC-to-PHY PDU construction."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Self

import numpy as np

from aerial_lls.common.precoding import loadPrecodingMatrix
from aerial_lls.interop.matlab.payload import matlab_threefry_payload_bits
from aerial_lls.interop.matlab.structure import MatlabStruct, struct
from aerial_lls.pdcch.dci import DciMessage, DciPayload, encode_dci
from aerial_lls.pdcch.findPdcchSS import findPdcchSS


def _bits_to_int(values) -> int:
    return int("".join(str(int(value)) for value in values), 2)


def _payload_fingerprint(values: Sequence[int]) -> str:
    bits = tuple(int(value) for value in values)
    if any(bit not in (0, 1) for bit in bits):
        raise ValueError("DCI payload must contain only zero or one")
    return hashlib.sha256(b"lls-pdcch-payload-v1\0" + bytes(bits)).hexdigest()


class _TrackedPayload(list[int]):
    """List-compatible payload with an identity refreshed only on mutation."""

    def __init__(
        self,
        values: Iterable[int],
        *,
        payload_size: int,
        semantic_identity: str | None = None,
        recorded_bits_identity: str | None = None,
    ) -> None:
        super().__init__(int(value) for value in values)
        self._payload_size = payload_size
        self._semantic_identity = semantic_identity
        self._semantic_bits_identity = recorded_bits_identity
        self._identity = ""
        self._bits_identity = ""
        self._version = 0
        self._refresh(mutated=False)

    @property
    def identity(self) -> str:
        """Return the cached effective-payload identity."""

        return self._identity

    @property
    def bits_identity(self) -> str:
        """Return the cached raw-bit identity."""

        return self._bits_identity

    @property
    def payload_size(self) -> int:
        """Return the number of effective payload bits."""

        return self._payload_size

    @property
    def version(self) -> int:
        """Return a mutation counter for aggregate PDU identity caches."""

        return self._version

    def _refresh(self, *, mutated: bool = True) -> None:
        if mutated:
            self._version += 1
        self._identity = ""
        self._bits_identity = ""
        if len(self) < self._payload_size:
            raise ValueError("DCI payload is shorter than PayloadSizeBits")
        bits_identity = _payload_fingerprint(self[: self._payload_size])
        if (
            self._semantic_identity is not None
            and self._semantic_bits_identity == bits_identity
        ):
            identity = self._semantic_identity
        else:
            identity = bits_identity
        self._bits_identity = bits_identity
        self._identity = identity

    def _clone(self) -> Self:
        cloned = type(self)(
            self,
            payload_size=self._payload_size,
            semantic_identity=self._semantic_identity,
            recorded_bits_identity=self._semantic_bits_identity,
        )
        cloned._version = self._version
        return cloned

    def __copy__(self) -> Self:
        return self._clone()

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        cloned = self._clone()
        memo[id(self)] = cloned
        return cloned

    def __setitem__(self, key: int | slice, value: int | Iterable[int]) -> None:
        super().__setitem__(key, value)  # type: ignore[index,assignment]
        self._refresh()

    def __delitem__(self, key: int | slice) -> None:
        super().__delitem__(key)
        self._refresh()

    def append(self, value: int) -> None:
        super().append(value)
        self._refresh()

    def extend(self, values: Iterable[int]) -> None:
        super().extend(values)
        self._refresh()

    def insert(self, index: int, value: int) -> None:
        super().insert(index, value)
        self._refresh()

    def pop(self, index: int = -1) -> int:
        value = super().pop(index)
        self._refresh()
        return value

    def remove(self, value: int) -> None:
        super().remove(value)
        self._refresh()

    def clear(self) -> None:
        super().clear()
        self._refresh()

    def reverse(self) -> None:
        super().reverse()
        self._refresh()

    def sort(
        self,
        *,
        key: Callable[[int], Any] | None = None,
        reverse: bool = False,
    ) -> None:
        super().sort(key=key, reverse=reverse)
        self._refresh()

    def __iadd__(self, values: Iterable[int]) -> Self:
        super().__iadd__(values)
        self._refresh()
        return self

    def __imul__(self, count: int) -> Self:
        super().__imul__(count)
        self._refresh()
        return self


def _valid_fingerprint(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(digit in "0123456789abcdef" for digit in value)
    )


def _set_metadata(target: MatlabStruct, name: str, value: object) -> None:
    """Store Python-only metadata outside the serialized mapping schema."""

    object.__setattr__(target, name, value)


def _cache_dci_payload(dci: MatlabStruct) -> _TrackedPayload:
    payload = dci.Payload
    payload_size = int(dci.PayloadSizeBits)
    if isinstance(payload, _TrackedPayload) and payload.payload_size == payload_size:
        if not payload.identity:
            payload._refresh(mutated=False)
        _set_metadata(dci, "PayloadFingerprint", payload.identity)
        _set_metadata(dci, "PayloadBitsFingerprint", payload.bits_identity)
        return payload
    if isinstance(payload, _TrackedPayload):
        payload = list(payload)
    existing = getattr(dci, "PayloadFingerprint", None)
    recorded_bits = getattr(dci, "PayloadBitsFingerprint", None)
    tracked = _TrackedPayload(
        payload,
        payload_size=payload_size,
        semantic_identity=existing if _valid_fingerprint(existing) else None,
        recorded_bits_identity=(
            recorded_bits if _valid_fingerprint(recorded_bits) else None
        ),
    )
    dci.Payload = tracked
    _set_metadata(dci, "PayloadFingerprint", tracked.identity)
    _set_metadata(dci, "PayloadBitsFingerprint", tracked.bits_identity)
    return tracked


def _refresh_pdu_payload_identity(pdu: MatlabStruct) -> tuple[str, ...]:
    identities: list[str] = []
    sources: list[_TrackedPayload] = []
    versions: list[int] = []
    for index in range(int(pdu.numDlDci)):
        dci = pdu.DCI[index]
        payload = _cache_dci_payload(dci)
        identities.append(payload.identity)
        sources.append(payload)
        versions.append(payload.version)
    _set_metadata(pdu, "PayloadIdentity", tuple(identities))
    _set_metadata(pdu, "PayloadIdentitySources", tuple(sources))
    _set_metadata(pdu, "PayloadIdentityVersions", tuple(versions))
    return pdu.PayloadIdentity


def _ensure_pdu_payload_identity(pdu: MatlabStruct) -> tuple[str, ...]:
    identity = getattr(pdu, "PayloadIdentity", None)
    sources = getattr(pdu, "PayloadIdentitySources", ())
    versions = getattr(pdu, "PayloadIdentityVersions", ())
    count = int(pdu.numDlDci)
    if (
        isinstance(identity, tuple)
        and len(identity) == count
        and len(sources) == count
        and len(versions) == count
    ):
        for index in range(count):
            dci = pdu.DCI[index]
            source = sources[index]
            if (
                dci.Payload is not source
                or not isinstance(source, _TrackedPayload)
                or source.version != versions[index]
                or source.payload_size != int(dci.PayloadSizeBits)
            ):
                break
        else:
            return identity
    return _refresh_pdu_payload_identity(pdu)


def _semantic_payload(value: DciMessage | DciPayload) -> DciPayload:
    if isinstance(value, DciPayload):
        return value
    if isinstance(value, DciMessage):
        return encode_dci(value)
    raise TypeError("semantic_dci entries must be a DciMessage or DciPayload")


def _has_explicit_payload(dci) -> bool:
    payload = getattr(dci, "Payload", ())
    try:
        return len(payload) > 0
    except TypeError:
        return bool(payload)


def _allocate_pdcch_cce(
    dci: MatlabStruct,
    pdcch: MatlabStruct,
    item: MatlabStruct,
    n_cce: int,
    coreset: int,
    carrier: Any,
    occupied: np.ndarray,
) -> int:
    """Assign one DCI CCE location while retaining search and occupancy order."""
    aggregation = int(dci.AggregationLevel)
    if pdcch.forceCceIndex:
        item.CceIndex = dci.cceIndex
    else:
        candidates = min(n_cce // aggregation, 8)
        if candidates == 7:
            candidates = 6
        starts = findPdcchSS(
            coresetIdx=coreset,
            slot_number=carrier.idxSlotInFrame % carrier.N_slot_frame_mu,
            rnti=item.RNTI,
            N_CCE=n_cce,
            aggrL=aggregation,
            M_candidate=candidates,
            isCSS=pdcch.isCSS,
        )
        for start in starts:
            start = int(start)
            if not np.any(occupied[start : start + aggregation]):
                occupied[start : start + aggregation] = True
                item.CceIndex = start
                break
        else:
            raise ValueError("DCI can not be allocated")
    return aggregation


def _populate_pdcch_dci_payload(
    semantic_items: tuple[DciMessage | DciPayload, ...] | None,
    pdu: MatlabStruct,
    dci: MatlabStruct,
    dci_index: int,
    item: MatlabStruct,
    generate_payload: bool,
    control: Any,
) -> None:
    """Populate semantic or legacy DCI payload bits and their identity metadata."""
    if semantic_items is not None:
        if pdu.testModel or int(dci.seed) > 0 or _has_explicit_payload(dci):
            raise ValueError(
                "semantic DCI conflicts with legacy test-model, seed, or raw payload"
            )
        encoded = _semantic_payload(semantic_items[dci_index])
        item.Payload = list(encoded.bits)
        item.PayloadSizeBits = encoded.aligned_width
        _set_metadata(item, "DciFormat", encoded.dci_format.value)
        _set_metadata(item, "PayloadFingerprint", encoded.fingerprint)
        _set_metadata(
            item, "PayloadBitsFingerprint", _payload_fingerprint(item.Payload)
        )
    elif generate_payload:
        if pdu.testModel or dci.seed > 0 or (not dci.Payload):
            item.Payload = matlab_threefry_payload_bits(
                dci.seed, item.PayloadSizeBits, control=control
            )
        elif len(dci.Payload) == item.PayloadSizeBits:
            item.Payload = dci.Payload
        else:
            raise ValueError("DCI payload size mismatch")
        fingerprint = _payload_fingerprint(item.Payload)
        _set_metadata(item, "PayloadFingerprint", fingerprint)
        _set_metadata(item, "PayloadBitsFingerprint", fingerprint)


def build_pdcch_pdu(
    mac: Any,
    alloc_index: int,
    *,
    generate_payload: bool = True,
    semantic_dci: Sequence[DciMessage | DciPayload] | None = None,
) -> MatlabStruct:
    """Build one PDCCH MAC-to-PHY PDU, optionally from semantic DCI messages.

    Args:
        mac: MAC configuration object containing the PDCCH allocation.
        alloc_index: One-based index of the configured PDCCH allocation.
        generate_payload: Whether to generate a legacy payload when semantic DCI
            is not supplied.
        semantic_dci: Optional semantic messages or pre-encoded payloads, one per
            selected DCI entry.

    Returns:
        A MATLAB-compatible PDCCH PDU structure.

    Raises:
        ValueError: If allocation, payload, or semantic DCI inputs conflict.
        TypeError: If a semantic DCI entry has an unsupported type.

    Examples:
        >>> pdu = build_pdcch_pdu(mac, 1)  # doctest: +SKIP
    """
    carrier = mac.Config.carrier
    table = mac.Config.table
    control = mac.Config.SimCtrl
    pdcch = mac.Config.pdcch[alloc_index - 1]
    coreset_map = np.asarray(pdcch.coresetMap).reshape(-1).astype(int).tolist()
    resource = coreset_map + [0] * (64 - len(coreset_map))
    pdu = struct(
        type="pdcch",
        dciUL=pdcch.dciUL,
        BWPSize=pdcch.BWPSize,
        BWPStart=pdcch.BWPStart,
        SubcarrierSpacing=carrier.mu,
        CyclicPrefix=carrier.CpType,
        StartSymbolIndex=pdcch.StartSymbolIndex,
        DurationSymbols=pdcch.DurationSymbols,
        FreqDomainResource0=_bits_to_int(resource[:32]),
        FreqDomainResource1=_bits_to_int(resource[32:]),
        precoderGranularity=pdcch.precoderGranularity,
        numDlDci=pdcch.numDlDci,
        testModel=pdcch.testModel,
        idxUE=pdcch.idxUE,
        DCI=[],
    )
    coreset = pdcch.coresetIdx
    if coreset > 0:
        pdu.CoreSetType, pdu.CceRegMappingType = 1, pdcch.CceRegMappingType
        pdu.RegBundleSize = pdcch.RegBundleSize
        pdu.InterleaverSize = pdcch.InterleaverSize
        pdu.ShiftIndex = pdcch.ShiftIndex
    else:
        pdu.CoreSetType, pdu.CceRegMappingType = 0, 1
        pdu.RegBundleSize, pdu.InterleaverSize = 6, 2
        pdu.ShiftIndex = carrier.N_ID_CELL
    n_cce = int(sum(coreset_map) * pdcch.DurationSymbols)
    occupied = np.zeros(n_cce, dtype=bool)
    selected_dci = pdcch.DCI[: int(pdu.numDlDci)]
    semantic_items = None if semantic_dci is None else tuple(semantic_dci)
    if semantic_items is not None and len(semantic_items) != len(selected_dci):
        raise ValueError("semantic DCI count must match selected DCI entries")
    for dci_index, dci in enumerate(selected_dci):
        item = struct(RNTI=dci.RNTI)
        if coreset > 0:
            item.ScramblingId = dci.ScramblingId
            item.ScramblingRNTI = dci.ScramblingRNTI
        else:
            item.ScramblingId, item.ScramblingRNTI = carrier.N_ID_CELL, 0
        aggregation = _allocate_pdcch_cce(
            dci=dci,
            pdcch=pdcch,
            item=item,
            n_cce=n_cce,
            coreset=coreset,
            carrier=carrier,
            occupied=occupied,
        )
        item.AggregationLevel = aggregation
        item.enablePrcdBf, item.PM_W = loadPrecodingMatrix(dci.prcdBf, table)
        item.numPRGs = 1
        item.prgSize = aggregation * 6 / pdu.DurationSymbols
        item.digBFInterfaces = dci.digBFInterfaces
        item.PMidx = dci.prcdBf
        item.beamIdx = dci.beamIdx
        item.beta_PDCCH_1_0 = dci.beta_PDCCH_1_0
        item.powerControlOffsetSS = dci.powerControlOffsetSS
        item.powerControlOffsetSSProfileNR = dci.powerControlOffsetSSProfileNR
        item.PayloadSizeBits = 6 * 9 * 2 if pdu.testModel else dci.PayloadSizeBits
        _populate_pdcch_dci_payload(
            semantic_items=semantic_items,
            pdu=pdu,
            dci=dci,
            dci_index=dci_index,
            item=item,
            generate_payload=generate_payload,
            control=control,
        )
        pdu.DCI.append(item)
    if generate_payload or semantic_items is not None:
        _refresh_pdu_payload_identity(pdu)
    return pdu


__all__ = ["build_pdcch_pdu"]
