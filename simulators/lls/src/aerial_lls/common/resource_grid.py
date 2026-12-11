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

"""LLS PUSCH reference signals, resource mapping, and OFDM."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from functools import lru_cache as lru_cache
from typing import Any

import torch

from aerial_lls.runtime.device_constants import device_tuple
from aerial_lls.runtime.resources import active_runtime_resources

from .scrambling import build_gold_sequence

_LOW_PAPR_DEVICE_CACHE: OrderedDict[
    tuple[int, int, int, str, torch.dtype], torch.Tensor
] = OrderedDict()


def _device_indices(values: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return device_tuple(values, torch.int64, str(device))


# TS 38.211 5.2.2.2 short low-PAPR phase tables.  The compact alphabet maps
# 0,1,2,3 to -3,-1,1,3.  This is the frozen LLS/MATLAB table transcription.
_SHORT_PHI = {
    6: (
        "013310",
        "031130",
        "000320",
        "222310",
        "222013",
        "021000",
        "023000",
        "012021",
        "010200",
        "002030",
        "023200",
        "010220",
        "223103",
        "223313",
        "222031",
        "222130",
        "011131",
        "001210",
        "000201",
        "022010",
        "030220",
        "020001",
        "220323",
        "220020",
        "223133",
        "220233",
        "221131",
        "221311",
        "221301",
        "220211",
    ),
    12: (
        "020003012220",
        "032023112333",
        "033203123030",
        "001333030210",
        "011232212102",
        "003200013123",
        "213111012220",
        "103100012120",
        "013201032332",
        "011001032310",
        "030330113320",
        "010110331120",
        "013001021033",
        "021133011010",
        "230233321213",
        "023110011320",
        "111120133102",
        "122123311020",
        "023311033030",
        "003013331020",
        "323230123210",
        "032302222303",
        "033310010230",
        "310301333010",
        "012023331033",
        "032133021212",
        "123021211021",
        "003330120320",
        "213221112302",
        "030300311230",
    ),
    18: (
        "131032013011222111",
        "303123010010321303",
        "032113012222213101",
        "003332023320031012",
        "221101200020112132",
        "302231211022133031",
        "031232012202331000",
        "220332303122120013",
        "020020032010001223",
        "313200120033323030",
        "000203223002313003",
        "003331101113200131",
        "010022101011331323",
        "220000230332013102",
        "031010220011302322",
        "320203310010030123",
        "010102301333210310",
        "013313101210111332",
        "020113200010022211",
        "333010131210200133",
        "022022301013031110",
        "201033102001012333",
        "002112201333313232",
        "310200033120132233",
        "311201010010222003",
        "002033313220003011",
        "011020311033013111",
        "003302310210301113",
        "102000223303301302",
        "032111121330123131",
    ),
    24: (
        "103132312010123010333000",
        "103220200201130333023300",
        "100211023101102232011300",
        "203101332122301000130100",
        "130013112323110232102100",
        "012002203110232101020000",
        "032312020210100001112200",
        "023121303101031110110330",
        "020311103210123121200000",
        "221012202120300310230200",
        "000130323201102232103230",
        "031321113322233200120230",
        "303102321101303113300300",
        "031313322023030012301100",
        "020113230213310301100030",
        "011020011312132013221100",
        "002133012112211302021110",
        "313120220030111110012200",
        "020200202000002002202200",
        "003321112012130101120310",
        "001110210130203033211200",
        "312130223103203111120000",
        "020302032101000023123330",
        "012011222331212110003210",
        "031011131130130301322100",
        "021001201022122333121210",
        "131133111310232200010100",
        "300133013222313013132100",
        "020202232001231032100000",
        "301231101310103132203000",
    ),
}


def _largest_prime_below(limit: int) -> int:
    for candidate in range(int(limit) - 1, 1, -1):
        if all(candidate % divisor for divisor in range(2, math.isqrt(candidate) + 1)):
            return candidate
    raise ValueError(f"no prime exists below sequence length {limit}")


def _low_papr_sequence(
    length: int,
    group: int,
    sequence: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Generate the TS 38.211 5.2.2 low-PAPR base sequence."""

    if int(length) < 36 and int(length) not in (6, 12, 18, 24, 30):
        raise ValueError("short low-PAPR length must be 6, 12, 18, 24, or 30")
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    index = torch.arange(1, int(length) + 1, dtype=real_dtype, device=device)
    # TS 38.211 defines M_ZC=30 directly rather than through the shorter
    # phi tables. Preserve LLS LowPaprSeqGen_torch's phase expression.
    if int(length) == 30:
        phase = -torch.pi * (int(group) + 1) * index * (index + 1) / 31
        return torch.exp(1j * phase).to(dtype)
    if int(length) < 36:
        if not 0 <= int(group) < 30:
            raise ValueError("low-PAPR group must be between 0 and 29")
        decoded = (-3, -1, 1, 3)
        phase_values = torch.tensor(
            [decoded[int(char)] for char in _SHORT_PHI[int(length)][int(group)]],
            dtype=real_dtype,
            device=device,
        )
        return torch.exp(1j * torch.pi * phase_values / 4).to(dtype)
    prime = _largest_prime_below(int(length))
    q_bar = prime * (int(group) + 1) / 31
    q = math.floor(q_bar + 0.5) + int(sequence) * ((-1) ** math.floor(2 * q_bar))
    reduced = torch.remainder(index - 1, prime)
    phase = -torch.pi * q * reduced * (reduced + 1) / prime
    return torch.exp(1j * phase).to(dtype)


def low_papr_sequence(
    length: int,
    group: int,
    sequence: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Public GPU low-PAPR primitive shared by UL channel implementations."""

    return _cached_low_papr_sequence(
        length=int(length),
        group=int(group),
        sequence=int(sequence),
        device=str(device),
        dtype=dtype,
    )


def _cached_low_papr_sequence(
    length: int, group: int, sequence: int, device: str, dtype: torch.dtype
) -> torch.Tensor:
    key = (length, group, sequence, device, dtype)
    resources = active_runtime_resources()
    if resources is not None:
        digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()
        return resources.get_or_create(
            f"pusch:low-papr:{digest}",
            lambda: _low_papr_sequence(
                length, group, sequence, device=torch.device(device), dtype=dtype
            ),
            kind="device-constant",
            family="pusch",
            estimated_peak_bytes=length * torch.empty((), dtype=dtype).element_size(),
        )
    cached = _LOW_PAPR_DEVICE_CACHE.get(key)
    if cached is None:
        cached = _low_papr_sequence(
            length, group, sequence, device=torch.device(device), dtype=dtype
        )
        _LOW_PAPR_DEVICE_CACHE[key] = cached
        while len(_LOW_PAPR_DEVICE_CACHE) > 128:
            _LOW_PAPR_DEVICE_CACHE.popitem(last=False)
    else:
        _LOW_PAPR_DEVICE_CACHE.move_to_end(key)
    return cached


def generate_transform_precoding_dmrs(
    *,
    slot_number: int,
    frame_slots: int,
    symbols_per_slot: int,
    rb_size: int,
    symbols: tuple[int, ...],
    pusch_identity: int,
    group_or_sequence_hopping: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate DFT-s-OFDM DMRS and hopping state on the selected GPU."""

    hopping = int(group_or_sequence_hopping)
    if hopping == 1:
        gold = build_gold_sequence(
            int(pusch_identity) // 30,
            10 * int(frame_slots) * int(symbols_per_slot),
            device,
        ).reshape(-1)
    elif hopping == 2:
        gold = build_gold_sequence(
            int(pusch_identity),
            10 * int(frame_slots) * int(symbols_per_slot),
            device,
        ).reshape(-1)
    elif hopping == 0:
        gold = None
    else:
        raise ValueError("groupOrSequenceHopping is not supported")
    sequence_length = int(rb_size) * 6
    columns = []
    groups = []
    sequences = []
    for one_based_symbol in symbols:
        symbol = int(one_based_symbol) - 1
        if hopping == 1:
            base = 8 * (int(slot_number) * int(symbols_per_slot) + symbol)
            weights = 1 << torch.arange(8, dtype=torch.int64, device=device)
            frequency_hop = (
                int(torch.sum(gold[base : base + 8].to(torch.int64) * weights).item())
                % 30
            )
            sequence = 0
        elif hopping == 2:
            frequency_hop = 0
            sequence = (
                int(gold[int(slot_number) * int(symbols_per_slot) + symbol].item())
                if sequence_length >= 72
                else 0
            )
        else:
            frequency_hop = 0
            sequence = 0
        group = (frequency_hop + int(pusch_identity)) % 30
        columns.append(
            _low_papr_sequence(
                sequence_length,
                group,
                sequence,
                device=device,
                dtype=dtype,
            )
        )
        groups.append(group)
        sequences.append(sequence)
    return (
        torch.stack(columns, dim=1),
        torch.tensor(groups, dtype=torch.int64, device=device),
        torch.tensor(sequences, dtype=torch.int64, device=device),
    )


def generate_dmrs(
    *,
    slot_number: int,
    symbols_per_slot: int,
    subcarriers: int,
    symbols: tuple[int, ...],
    scrambling_identity: int,
    scid: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Generate only the selected LLS PUSCH DMRS sequence boundary."""

    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    columns: list[torch.Tensor] = []
    for symbol in symbols:
        c_init = (
            2**17
            * (int(slot_number) * int(symbols_per_slot) + int(symbol))
            * (2 * int(scrambling_identity) + 1)
            + 2 * int(scrambling_identity)
            + int(scid)
        ) % 2**31
        bits = build_gold_sequence(c_init, int(subcarriers), device).reshape(-1, 2)
        pairs = bits.to(real_dtype)
        values = torch.complex(1.0 - 2.0 * pairs[:, 0], 1.0 - 2.0 * pairs[:, 1]).to(
            dtype
        ) * math.sqrt(0.5)
        columns.append(values)
    return torch.stack(columns, dim=1)


def _prepare_pusch_mapping_symbols(
    modulated_symbols: Any,
    layers: int,
    antennas: int,
    precoding_matrix: torch.Tensor | None,
    normalize_power_over_layers: bool,
) -> tuple[torch.Tensor, torch.device, torch.dtype, torch.Tensor | None, torch.Tensor]:
    """Validate layers and prepare the optional precoded and normalized symbols."""
    qams = torch.as_tensor(modulated_symbols)
    (device, dtype) = (qams.device, qams.dtype)
    if qams.ndim == 1:
        qams = qams[:, None]
    if qams.shape[1] != int(layers):
        raise ValueError("modulated symbol layer count does not match configuration")
    if int(layers) > int(antennas):
        raise ValueError("layer count exceeds transmit antenna count")
    weights = None
    if precoding_matrix is not None:
        weights = torch.as_tensor(precoding_matrix, dtype=dtype, device=device)
        if weights.shape != (int(antennas), int(layers)):
            raise ValueError("precoding matrix shape does not match antennas/layers")
        precoded = qams @ weights.transpose(0, 1)
    else:
        precoded = qams
    if normalize_power_over_layers and weights is None:
        precoded = precoded / float(layers) ** 0.5
    return (qams, device, dtype, weights, precoded)


def _scatter_pusch_data_streams(
    weights: torch.Tensor | None,
    antennas: int,
    layers: int,
    grid: torch.Tensor,
    symbol_frequency: torch.Tensor,
    symbol: int,
    values: torch.Tensor,
    data_indices: list[torch.Tensor],
) -> None:
    """Write one data symbol across streams and retain its resource-index order."""
    mapped_streams = int(antennas) if weights is not None else int(layers)
    for stream in range(mapped_streams):
        grid[symbol_frequency, symbol - 1, stream] = values[:, stream]
        data_indices.append(
            torch.stack(
                (
                    symbol_frequency,
                    torch.full_like(symbol_frequency, symbol - 1),
                    torch.full_like(symbol_frequency, stream),
                ),
                dim=1,
            )
        )


def _apply_pusch_dmrs_cover_codes(
    dmrs_sequence: torch.Tensor,
    transform_precoding: bool,
    dmrs_frequency: torch.Tensor,
    start_prb_one_based: int,
    focc_table: tuple[int, ...],
    port: int,
    tocc_table: tuple[int, ...],
) -> torch.Tensor:
    """Select the DMRS band and apply the original frequency and time cover codes."""
    values = dmrs_sequence
    if not transform_precoding and values.shape[0] != dmrs_frequency.numel():
        sequence_first = 6 * (int(start_prb_one_based) - 1)
        values = values[sequence_first : sequence_first + dmrs_frequency.numel()]
    if not transform_precoding and focc_table[port - 1]:
        focc = torch.ones_like(values)
        focc[1::2] = -1
        values = values * focc
    if not transform_precoding and tocc_table[port - 1]:
        tocc = torch.ones_like(values)
        tocc[:, 1::2] = -1
        values = values * tocc
    return values


def map_resources(
    modulated_symbols: Any,
    *,
    subcarriers: int,
    symbols_per_slot: int,
    antennas: int,
    layers: int,
    start_prb_one_based: int,
    frequency_elements: int,
    data_symbols: tuple[int, ...],
    dmrs_symbols: tuple[int, ...],
    cdm_groups_without_data: int,
    dmrs_sequence: torch.Tensor,
    dmrs_port_indices: tuple[int, ...],
    dmrs_energy: float,
    normalize_power_over_layers: bool,
    transform_precoding: bool = False,
    precoding_matrix: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    qams, device, dtype, weights, precoded = _prepare_pusch_mapping_symbols(
        modulated_symbols=modulated_symbols,
        layers=layers,
        antennas=antennas,
        precoding_matrix=precoding_matrix,
        normalize_power_over_layers=normalize_power_over_layers,
    )

    grid = torch.zeros(
        (int(subcarriers), int(symbols_per_slot), int(antennas)),
        dtype=dtype,
        device=device,
    )
    frequency = 12 * (int(start_prb_one_based) - 1) + torch.arange(
        int(frequency_elements), dtype=torch.int64, device=device
    )
    dmrs_set = set(int(symbol) for symbol in dmrs_symbols)
    symbol_range = range(
        min((*data_symbols, *dmrs_symbols)), max((*data_symbols, *dmrs_symbols)) + 1
    )
    qam_index = 0
    data_indices: list[torch.Tensor] = []
    for symbol in symbol_range:
        if symbol in dmrs_set and int(cdm_groups_without_data) == 1:
            count = int(frequency_elements) // 2
            symbol_frequency = frequency[1::2]
        elif symbol not in dmrs_set:
            count = int(frequency_elements)
            symbol_frequency = frequency
        else:
            continue
        values = precoded[qam_index : qam_index + count]
        if transform_precoding:
            scale = math.sqrt(
                (2.0 if symbol in dmrs_set else 1.0) / int(frequency_elements)
            )
            values = scale * torch.fft.fft(values, dim=0)
            values = values.to(dtype)
        _scatter_pusch_data_streams(
            weights=weights,
            antennas=antennas,
            layers=layers,
            grid=grid,
            symbol_frequency=symbol_frequency,
            symbol=symbol,
            values=values,
            data_indices=data_indices,
        )
        qam_index += count
    if qam_index != qams.shape[0]:
        raise ValueError("resource mapping did not consume every modulated symbol")
    data_mapped_grid = grid.clone()

    dmrs_frequency = 12 * (int(start_prb_one_based) - 1) + torch.arange(
        0, int(frequency_elements), 2, dtype=torch.int64, device=device
    )
    symbol_indices = _device_indices(
        tuple(symbol - 1 for symbol in dmrs_symbols), device
    )
    dmrs_indices: list[torch.Tensor] = []
    focc_table = (0, 1, 0, 1, 0, 1, 0, 1)
    tocc_table = (0, 0, 0, 0, 1, 1, 1, 1)
    grid_table = (0, 0, 1, 1, 0, 0, 1, 1)
    for layer, port in enumerate(dmrs_port_indices):
        values = _apply_pusch_dmrs_cover_codes(
            dmrs_sequence=dmrs_sequence,
            transform_precoding=transform_precoding,
            dmrs_frequency=dmrs_frequency,
            start_prb_one_based=start_prb_one_based,
            focc_table=focc_table,
            port=port,
            tocc_table=tocc_table,
        )
        layer_frequency = dmrs_frequency + grid_table[port - 1]
        contribution = (float(dmrs_energy) ** 0.5) * values
        if normalize_power_over_layers and weights is None:
            contribution = contribution / float(layers) ** 0.5
        if weights is None:
            grid[layer_frequency[:, None], symbol_indices[None, :], layer] += (
                contribution
            )
            output_streams = (layer,)
        else:
            antenna_indices = torch.arange(int(antennas), device=device)
            grid[
                layer_frequency[:, None, None],
                symbol_indices[None, :, None],
                antenna_indices[None, None, :],
            ] += contribution[:, :, None] * weights[:, layer][None, None, :]
            output_streams = tuple(range(int(antennas)))
        ff, ss = torch.meshgrid(layer_frequency, symbol_indices, indexing="ij")
        for stream in output_streams:
            dmrs_indices.append(
                torch.stack(
                    (
                        ff.reshape(-1),
                        ss.reshape(-1),
                        torch.full_like(ff.reshape(-1), stream),
                    ),
                    dim=1,
                )
            )
    return {
        "precoded_symbols": precoded,
        "data_resource_indices": torch.cat(data_indices, dim=0),
        "data_mapped_grid": data_mapped_grid,
        "dmrs_mapped_indices": torch.cat(dmrs_indices, dim=0),
        "resource_grid": grid,
    }


def ofdm_modulate(
    grid: torch.Tensor,
    *,
    fft_size: int,
    cp_long: int,
    cp_short: int,
    numerology: int,
    slot_index: int,
    samples_per_slot: int,
    batched: bool = False,
) -> torch.Tensor:
    """Apply the exact LLS subcarrier placement, IFFT scaling, and CP rule."""

    subcarriers, symbols, antennas = grid.shape
    slot_in_subframe = int(slot_index) % 2 ** int(numerology)
    if not batched:
        antenna_slots: list[torch.Tensor] = []
        for antenna in range(antennas):
            parts: list[torch.Tensor] = []
            for symbol in range(symbols):
                symbol_in_subframe = slot_in_subframe * symbols + symbol + 1
                frequency = grid[:, symbol, antenna]
                fft_input = torch.zeros(
                    int(fft_size), dtype=grid.dtype, device=grid.device
                )
                fft_input[: subcarriers // 2] = frequency[subcarriers // 2 :]
                fft_input[-subcarriers // 2 :] = frequency[: subcarriers // 2]
                time = torch.fft.ifft(fft_input, n=int(fft_size)) * math.sqrt(
                    int(fft_size)
                )
                cp = (
                    int(cp_long)
                    if symbol_in_subframe in (1, 1 + 7 * 2 ** int(numerology))
                    else int(cp_short)
                )
                parts.append(torch.cat((time[-cp:], time)))
            antenna_slots.append(torch.cat(parts)[: int(samples_per_slot)])
        return torch.stack(antenna_slots, dim=1)

    fft_input = torch.zeros(
        (int(fft_size), symbols, antennas),
        dtype=grid.dtype,
        device=grid.device,
    )
    fft_input[: subcarriers // 2] = grid[subcarriers // 2 :]
    fft_input[-subcarriers // 2 :] = grid[: subcarriers // 2]
    time = torch.fft.ifft(fft_input, n=int(fft_size), dim=0) * math.sqrt(int(fft_size))
    parts: list[torch.Tensor] = []
    for symbol in range(symbols):
        symbol_in_subframe = slot_in_subframe * symbols + symbol + 1
        cp = (
            int(cp_long)
            if symbol_in_subframe in (1, 1 + 7 * 2 ** int(numerology))
            else int(cp_short)
        )
        parts.append(torch.cat((time[-cp:, symbol], time[:, symbol]), dim=0))
    return torch.cat(parts, dim=0)[: int(samples_per_slot)]


def ofdm_demodulate(
    samples: torch.Tensor,
    *,
    subcarriers: int,
    symbols_per_slot: int,
    fft_size: int,
    cp_long: int,
    cp_short: int,
    numerology: int,
    slot_index: int,
    batched: bool = False,
) -> torch.Tensor:
    """Apply LLS's time-domain gNB FFT and subcarrier extraction."""

    if samples.ndim != 2:
        raise ValueError("OFDM receive samples must have time and antenna axes")
    antennas = int(samples.shape[1])
    grid = torch.zeros(
        (int(subcarriers), int(symbols_per_slot), antennas),
        dtype=samples.dtype,
        device=samples.device,
    )
    slot_in_subframe = int(slot_index) % 2 ** int(numerology)
    if not batched:
        for antenna in range(antennas):
            start = 0
            for symbol in range(int(symbols_per_slot)):
                symbol_in_subframe = (
                    slot_in_subframe * int(symbols_per_slot) + symbol + 1
                )
                cp = (
                    int(cp_long)
                    if symbol_in_subframe in (1, 1 + 7 * 2 ** int(numerology))
                    else int(cp_short)
                )
                time = samples[start + cp : start + cp + int(fft_size), antenna]
                frequency = torch.fft.fft(time, n=int(fft_size)) / math.sqrt(
                    int(fft_size)
                )
                grid[: subcarriers // 2, symbol, antenna] = frequency[
                    -subcarriers // 2 :
                ]
                grid[subcarriers // 2 :, symbol, antenna] = frequency[
                    : subcarriers // 2
                ]
                start += cp + int(fft_size)
        return grid

    start = 0
    for symbol in range(int(symbols_per_slot)):
        symbol_in_subframe = slot_in_subframe * int(symbols_per_slot) + symbol + 1
        cp = (
            int(cp_long)
            if symbol_in_subframe in (1, 1 + 7 * 2 ** int(numerology))
            else int(cp_short)
        )
        time = samples[start + cp : start + cp + int(fft_size)]
        frequency = torch.fft.fft(time, n=int(fft_size), dim=0) / math.sqrt(
            int(fft_size)
        )
        grid[: subcarriers // 2, symbol] = frequency[-subcarriers // 2 :]
        grid[subcarriers // 2 :, symbol] = frequency[: subcarriers // 2]
        start += cp + int(fft_size)
    return grid
