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

"""Convert an existing SLS dump into five independent RanPerf cuPHY TVs.

Run SLS separately with --dump-lls, then run this script in the LLS environment.
Pass --dump-dir and --output-dir. For a dump without interface counts, also pass
--downlink-fronthaul-ports 16 --uplink-fronthaul-ports 16 --srs-fronthaul-ports 64
for the RanPerf baseline.

The output contains ranPerf/cell_<source ID>/slot_<zero-based slot>/<channel>/,
summary.json and benchmark/cubb_gpu_test_bench.yaml. Uplink is temporarily derived
from the first half of scheduled DL UEs, retaining their ranks, MCS and PRBs.
The source TDD timeline is not replayed by the pooled F14 benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, suppress
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
from pathlib import Path
from typing import Any, Literal

import numpy as np
import prepare_cubb_gpu_test_bench
import torch
import yaml
from aerial_lls.artifacts.bfw import write_bfw_gnb_cuphy
from aerial_lls.artifacts.pusch import (
    write_pusch_gnb_core_multi,
)
from aerial_lls.artifacts.srs import (
    write_srs_gnb_cuphy,
)
from aerial_lls.bfw import BfwCasePlan, BfwEstimateInput
from aerial_lls.bfw.config import BfwCaseConfig, BfwEstimateBufferConfig, BfwGroupConfig
from aerial_lls.case_policy import AcceptancePolicy
from aerial_lls.pdsch import config_manifest
from aerial_lls.pusch.gentv_catalog import gentv_cfg_row, gentv_manifest
from aerial_lls.pusch.gentv_config import PuschConfigBuilder, PuschConfigOverride
from aerial_lls.pusch.transmitter import precoding_matrix
from aerial_lls.pusch.workflow import (
    PuschCasePlan,
    PuschMultiUePlan,
    PuschMultiUeResult,
)
from aerial_lls.runtime import ExecutionPolicy, ThreefryStream
from aerial_lls.srs import SrsCasePlan, resolve_gentv_case

_RNTI_BASE = 1000
_PCI_BASE = 40
_BFW_NOISE_ENERGY_DB = -30.0
_BFW_BFP_BITS = 9
_BFW_REGULARIZATION = 0.01
_BFW_FP16_ALGORITHM = 2
_BFW_POWER_NORMALIZATION = 1


def _positive_indices(values: object, name: str) -> None:
    """Reject empty, duplicate or nonpositive source IDs before index conversion."""
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{name} IDs must be a nonempty list")
    if any(type(value) is not int or value < 1 for value in values):
        raise ValueError(f"{name} IDs must be positive integers")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} IDs must be unique")


@dataclass(frozen=True)
class Grant:
    """One scheduled UE row, preserving the dump's mixed indexing conventions.

    Cell, slot and UE IDs are global and one-based. MCS and PRB start are
    zero-based; rank is a layer count, and count is the allocated PRB count.

    Args:
        cell: Global one-based source cell ID.
        slot: Global one-based physical slot ID, preserving TDD gaps.
        ue: Global one-based source UE ID.
        mcs: Zero-based MCS index in the declared table.
        rank: Number of layers scheduled for this UE.
        start: Zero-based first allocated PRB.
        count: Number of allocated PRBs.
    """

    cell: int
    slot: int
    ue: int
    mcs: int
    rank: int
    start: int
    count: int


class SlsDump:
    """Own lazy, pickle-free archives; source identifiers remain one-based."""

    def __init__(
        self, directory: Path, *, interface_counts: Mapping[str, int] | None = None
    ) -> None:
        """Open and validate the SLS archives and schedule.

        Args:
            directory: Directory containing channel.npz, bfw.npz and
                slot_config.txt; source cell, physical slot and UE IDs are one-based.
            interface_counts: Explicit target downlink/uplink/srs counts; values
                must agree with any corresponding archived metadata.

        Raises:
            ValueError: Metadata, grants, matrix shapes or layer ownership disagree.
            OSError: An input file cannot be opened.
        """
        self.directory = Path(directory)
        with ExitStack() as archives:
            self.channels = archives.enter_context(
                np.load(self.directory / "channel.npz", allow_pickle=False)
            )
            self.beams = archives.enter_context(
                np.load(self.directory / "bfw.npz", allow_pickle=False)
            )
            self._read()
            self._apply_interfaces(interface_counts or {})
            self._archives = archives.pop_all()

    def _read(self) -> None:
        """Check the shared format contract before interpreting any matrix axes."""
        self.meta = {
            k[9:]: self.channels[k].tolist()
            for k in self.channels.files
            if k.startswith("metadata/") and k.count("/") == 1
        }
        self._validate_metadata()
        text = (
            (self.directory / "slot_config.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        if not text or text[0].split() != [
            "cell_num",
            "slot_num",
            "ue_ind",
            "mcs_ind",
            "layer_ind",
            "prb_st",
            "prb_len",
        ]:
            raise ValueError("invalid schedule header")
        self.grants = tuple(
            Grant(*map(int, line.split())) for line in text[1:] if line.strip()
        )
        by_pair: dict[tuple[int, int], list[Grant]] = {}
        for grant in self.grants:
            by_pair.setdefault((grant.cell, grant.slot), []).append(grant)
        self._grants_by_pair = {pair: tuple(rows) for pair, rows in by_pair.items()}
        # Keep physical slot gaps rather than renumbering only the exported DL slots.
        self.pairs = tuple(
            (c, s) for c in self.meta["cell_indices"] for s in self.meta["slot_indices"]
        )
        self.validate()

    def _validate_metadata(self) -> None:
        """Require matching archive metadata and supported coordinate conventions."""
        beam_keys = {
            k[9:]
            for k in self.beams.files
            if k.startswith("metadata/") and k.count("/") == 1
        }
        if self.meta.keys() != beam_keys:
            raise ValueError("archive metadata keys disagree")
        if "schema_version" in self.meta:
            version = self.meta["schema_version"]
            if type(version) is not int or version != 1:
                raise ValueError("unsupported SLS dump schema_version")
        # Both NPZ files must describe the same run; NaN throughput diagnostics may agree.
        for key, value in self.meta.items():
            other = self.beams[f"metadata/{key}"]
            if other.dtype.kind in "fc":
                same = np.array_equal(np.asarray(value), other, equal_nan=True)
            else:
                same = np.array_equal(np.asarray(value), other)
            if not same:
                raise ValueError(f"archive metadata disagree: {key}")
        expected = {
            "index_base": 1,
            "prb_index_base": 0,
            "mcs_index_base": 0,
            "mcs_table": "3GPP TS 38.214 Table 5.1.3.1-2",
            "csi_row_order": "tx * num_rx + rx (Rx fastest)",
            "bfw_row_order": "prbg * num_tx + tx (Tx fastest)",
            "bfw_column_order": "text row order within each cell/slot, then layer",
        }
        if any(self.meta.get(k) != v for k, v in expected.items()):
            raise ValueError("unsupported SLS dump conventions")

    def _apply_interfaces(self, counts: Mapping[str, int]) -> None:
        """Fill missing interface metadata without overriding producer values."""
        self.interface_overrides = {}
        for direction, value in counts.items():
            if (
                direction not in ("downlink", "uplink", "srs")
                or type(value) is not int
                or value < 1
            ):
                raise ValueError(
                    f"invalid explicit interface count: {direction}={value}"
                )
            key = f"{direction}_fronthaul_ports"
            if key in self.meta and self.meta[key] != value:
                raise ValueError(f"explicit {key} conflicts with SLS dump")
            if key not in self.meta:
                self.interface_overrides[direction] = value
                self.meta[key] = value

    def fronthaul_ports(self, direction: str) -> int:
        """Return an explicit DL, UL or SRS interface count from export metadata.

        Args:
            direction: "downlink", "uplink" or "srs" interface domain.

        Returns:
            Positive interface count configured in the producer's PHY block.

        Raises:
            ValueError: The domain is invalid, missing or not a positive integer.
        """
        if direction not in ("downlink", "uplink", "srs"):
            raise ValueError(f"unknown fronthaul interface domain: {direction}")
        key = f"{direction}_fronthaul_ports"
        value = self.meta.get(key)
        if type(value) is not int or value < 1:
            raise ValueError(
                f"SLS dump requires {key}; set phy.{key} and re-export "
                f"or supply --{key.replace('_', '-')} explicitly"
            )
        return value

    def close(self) -> None:
        """Release both lazy NumPy archives."""
        self._archives.close()

    def allocations(self, cell: int, slot: int) -> tuple[Grant, ...]:
        """Return source-order grants for a cell and physical slot.

        Args:
            cell: Global one-based source cell ID.
            slot: Global one-based physical slot ID.

        Returns:
            tuple[Grant, ...]: Matching allocations in source text order;
            empty when the cell/slot has no grants.
        """
        return self._grants_by_pair.get((cell, slot), ())

    def ul_allocations(self, cell: int, slot: int) -> tuple[Grant, ...]:
        """Select the temporary uplink subset while retaining source ranks.

        Args:
            cell: Global one-based source cell ID.
            slot: Global one-based physical slot ID used as a channel snapshot.

        Returns:
            tuple[Grant, ...]: Source-order grants for the first floor(N/2)
            unique scheduled UEs, with a minimum of one when grants exist.
            All selected layers are retained; idle pairs return an empty tuple.
        """
        rows = self.allocations(cell, slot)
        # Schedule order makes the temporary half-UE selection deterministic across channels.
        users = list(dict.fromkeys(g.ue for g in rows))
        selected = set(users[: max(1, len(users) // 2)])
        return tuple(g for g in rows if g.ue in selected)

    def channel(self, slot: int, ue: int, *, normalize: bool = False) -> np.ndarray:
        """Unpack the physical channel and apply its signed propagation gain once.

        Args:
            slot: Global one-based physical slot ID in the source archive.
            ue: Global one-based source UE ID.
            normalize: If True, divide the scaled channel by its RMS magnitude,
                retaining spatial/frequency structure and discarding absolute gain.

        Returns:
            Complex128 array shaped (num_subcarriers, num_tx, num_rx), with
            BS-port and UE-port axes; unit RMS when normalize is True.

        Raises:
            ValueError: Channel shape, values or gain are invalid, or normalization
                has zero or nonfinite RMS.
        """
        m = self.meta
        key = f"slot_{slot}/ue_{ue}"
        raw = self.channels[key]
        expected = (m["num_tx"] * m["num_rx"], m["num_subcarriers"])
        if raw.shape != expected or not np.isfinite(raw).all():
            raise ValueError(f"invalid channel {key}")
        gain = float(self.channels[f"metadata/{key}/prop_loss_db"])
        if not np.isfinite(gain):
            raise ValueError(f"invalid propagation gain {key}")
        # Unpack Rx-fastest rows, then apply the signed propagation gain exactly once.
        with np.errstate(over="ignore", invalid="ignore"):
            h = raw.reshape(m["num_tx"], m["num_rx"], -1).transpose(2, 0, 1).astype(
                np.complex128
            ) * np.power(10.0, gain / 20)
        if not np.isfinite(h).all():
            raise ValueError(f"nonfinite scaled channel {key}")
        # Unit RMS retains spatial/frequency structure but discards absolute link gain.
        if normalize:
            rms = np.sqrt(np.mean(np.abs(h) ** 2))
            if not np.isfinite(rms) or rms <= 0:
                raise ValueError(f"zero channel {key}")
            h = h / rms
        return h

    def weights(self, cell: int, slot: int) -> np.ndarray:
        """Unpack source beamforming weights without rescaling.

        Args:
            cell: Global one-based source cell ID.
            slot: Global one-based physical slot ID.

        Returns:
            Array shaped (num_prbgs, num_tx, scheduled_layers), preserving the
            archive dtype and source grant order, then layer order within each UE.

        Raises:
            ValueError: Weight shape, values or layer ownership are invalid.
        """
        rows = self.allocations(cell, slot)
        m = self.meta
        key = f"slot_{slot}/cell_{cell}"
        raw = self.beams[key]
        if (
            raw.shape != (m["num_prbgs"] * m["num_tx"], sum(g.rank for g in rows))
            or not np.isfinite(raw).all()
        ):
            raise ValueError(f"invalid weights {key}")
        # Each weight column belongs to one UE layer in scheduling-text order.
        ids = self.beams[f"metadata/{key}/layer_ue_indices"].tolist()
        if ids != [g.ue for g in rows for _ in range(g.rank)]:
            raise ValueError(f"invalid layer ownership {key}")
        return raw.reshape(m["num_prbgs"], m["num_tx"], sum(g.rank for g in rows))

    def validate(self) -> None:
        """Reject inconsistent identities, grants, channel arrays or layer maps."""
        m = self.meta
        for name in ("cell", "slot", "ue"):
            _positive_indices(m[f"{name}_indices"], f"source {name}")
        if (
            m["num_subcarriers"] != m["num_prbs"] * 12
            or m["num_prbgs"] * m["prbs_per_prbg"] != m["num_prbs"]
        ):
            raise ValueError("inconsistent PRB dimensions")
        self._validate_grants()
        for cell, slot in self.pairs:
            self.weights(cell, slot)
        for slot in m["slot_indices"]:
            for ue in m["ue_indices"]:
                self.channel(slot, ue)

    def _validate_grants(self) -> None:
        """Check source identities, MCS, rank and PRB bounds for every grant."""
        m = self.meta
        pairs = set(self.pairs)
        ues = set(m["ue_indices"])
        for g in self.grants:
            if (
                (g.cell, g.slot) not in pairs
                or g.ue not in ues
                or not 0 <= g.mcs <= 27
                or not 1 <= g.rank <= m["num_rx"]
                or not 0 <= g.start < g.start + g.count <= m["num_prbs"]
            ):
                raise ValueError(f"invalid grant {g}")
            key = f"metadata/slot_{g.slot}/ue_{g.ue}/serving_cell"
            if key not in self.channels:
                raise ValueError(f"missing channel serving cell: {key}")
            serving_cell = self.channels[key].tolist()
            if type(serving_cell) is not int or serving_cell != g.cell:
                raise ValueError(f"grant cell disagrees with channel serving cell: {g}")


def _generate_bfw(
    dump: SlsDump,
    cell: int,
    slot: int,
    output: Path,
    policy: ExecutionPolicy,
    placement: Literal["dl", "ul"],
) -> dict[str, Any]:
    """Generate independent classical BFW TVs from perfect source channels.

    Args:
        dump: Validated SLS archives; source final weights are not used here.
        cell: Global one-based source cell ID.
        slot: Global one-based physical slot ID.
        output: New directory populated with a BFW gNB cuPHY H5 file.
        policy: LLS execution settings, typically ExecutionPolicy(device="cuda:0",
            fidelity="exact", precision="fp64", noise_backend="threefry",
            torch_threads=1); fp64 channel tensors use complex128.
        placement: "dl" for all scheduled UEs, or "ul" for the derived subset.

    Returns:
        Manifest fields recording UE ownership and the derived BFW assumptions.

    Raises:
        FileExistsError: The output directory already exists.
        ValueError: The input channel or BFW configuration is invalid.
    """
    rows = (
        dump.allocations(cell, slot)
        if placement == "dl"
        else dump.ul_allocations(cell, slot)
    )
    m = dump.meta
    # These dimensions come directly from the dump; normalization changes gain only.
    p = m["num_prbgs"]
    n = m["num_tx"]
    rx = m["num_rx"]
    size = m["prbs_per_prbg"]
    output.mkdir(parents=True)
    buffers = []
    h = []
    ui = []
    li = []
    for i, g in enumerate(rows):
        buffers.append(
            BfwEstimateBufferConfig(
                ue_index=i,
                start_prb_group=0,
                prb_group_count=p,
                ue_antennas=rx,
                gnb_antennas=n,
                gain_db=0.0,
                prg_size=size,
                start_valid_prg=0,
                valid_prg_count=p,
            )
        )
        # Average complex H over tones, retaining [PRG, BS port, UE port] axes.
        channel = (
            dump.channel(slot, g.ue, normalize=True)
            .reshape(p, size * 12, n, rx)
            .mean(1)
        )
        h.append(
            torch.as_tensor(channel, dtype=policy.complex_dtype, device=policy.device)
        )
        # Each output layer selects a local UE buffer and one of its first rank ports.
        ui.extend([i] * g.rank)
        li.extend(range(g.rank))
    # The full-band group retains the schedule's UE/layer ordering.
    group = BfwGroupConfig(
        group_index=0,
        start_prb=rows[0].start,
        prb_count=rows[0].count,
        receive_antennas=n,
        layer_count=sum(g.rank for g in rows),
        ue_indices=tuple(ui),
        ue_layer_indices=tuple(li),
        regularization=_BFW_REGULARIZATION,
        coefficient_buffer_index=0,
        placement=placement,
        prg_size=size,
        pdu_prg_size=size,
        start_prb_group=0,
        prb_group_count=p,
        rnti_by_ue_index=tuple(_RNTI_BASE + g.ue for g in rows),
    )
    # Explicit consumer defaults avoid inheriting unrelated catalog-case geometry.
    cfg = BfwCaseConfig(
        case_id=0,
        carrier_resource_blocks=m["num_prbs"],
        gnb_antennas=n,
        gnb_srs_antennas=n,
        downlink_fronthaul_ports=dump.fronthaul_ports("downlink"),
        uplink_fronthaul_ports=dump.fronthaul_ports("uplink"),
        # Source cell is one-based; this derived PCI is an identity, not an array index.
        physical_cell_id=_PCI_BASE + cell,
        estimate_buffers=tuple(buffers),
        groups=(group,),
        noise_energy_db=_BFW_NOISE_ENERGY_DB,
        rng_seed=m["seed"],
        power_normalization_algorithm=_BFW_POWER_NORMALIZATION,
        fp16_algorithm=_BFW_FP16_ALGORITHM,
        bfp_for_cuphy=_BFW_BFP_BITS,
        acceptance=AcceptancePolicy(minimum_sinr_db=None),
    )
    plan = BfwCasePlan(cfg, policy, external_estimates=True)
    try:
        # With G[layer, BS port], the classical plan computes G^H (G G^H + lambda I)^-1.
        # Normalization 1 equalizes column norms, then scales peak antenna power to one.
        # The same perfect H supplies both estimator input and quality-reference truth.
        r = plan.run(BfwEstimateInput(tuple(h), tuple(h)))
        write_bfw_gnb_cuphy(output / "ranPerf_gNB_CUPHY.h5", r)
    finally:
        plan.close()
    return {
        "channel": placement + "bfw",
        "fp16_algorithm": cfg.fp16_algorithm,
        "bfp_bit_width": cfg.bfp_for_cuphy,
        "downlink_fronthaul_ports": cfg.downlink_fronthaul_ports,
        "uplink_fronthaul_ports": cfg.uplink_fronthaul_ports,
        "source_ues": [g.ue for g in rows],
        "layers": sum(g.rank for g in rows),
        "estimate_policy": f"perfect channel, per-UE RMS normalized, complex mean over {size} PRBs, first rank receive ports",
        "regularization": group.regularization,
        "normalization_algorithm": cfg.power_normalization_algorithm,
        "source_weights_reproduced": False,
        "reference_policy": "new classical BFW reference from dumped H; not source estimated CSI or original scheduler algorithm",
        "minimum_sinr_gate": None,
        "quality_policy": "native coefficient comparison required; no synthetic-SINR requirement imposed on source geometry",
    }


def interface_map(rows: Sequence[Grant], interface_count: int) -> tuple[int, ...]:
    """Map source layers to DMRS interfaces without splitting a UE across SCIDs.

    Args:
        rows: Scheduled grants in source order; rank is the UE layer count.
        interface_count: Number of available DU transmit interfaces.

    Returns:
        tuple[int, ...]: One zero-based interface index per source layer, in
        grant order. Indices may have gaps at eight-port SCID bank boundaries.

    Raises:
        ValueError: The grants exceed the available interface capacity.
    """
    interface = 0
    mapping = []
    for grant in rows:
        # Each SCID bank has eight DMRS ports; a UE must fit entirely inside one bank.
        if interface % 8 + grant.rank > 8:
            interface = (interface // 8 + 1) * 8
        if interface + grant.rank > interface_count:
            raise ValueError(
                f"DMRS profile exceeds {interface_count} exported DL interfaces"
            )
        mapping.extend(range(interface, interface + grant.rank))
        interface += grant.rank
    return tuple(mapping)


def _flatten_test_inputs(output: Path) -> None:
    """Expose runSim's generated inputs directly in the PDSCH channel directory."""
    nested = output / "GPU_test_input"
    for path in nested.iterdir():
        target = output / path.name
        if target.exists():
            raise FileExistsError(f"refusing to overwrite generated artifact: {target}")
        path.rename(target)
    nested.rmdir()


def _run_pdsch(config: Path, output: Path, policy: ExecutionPolicy) -> None:
    """Isolate runSim's relative artifacts from the caller's working directory."""
    command = [
        sys.executable,
        "-m",
        "aerial_lls.test.runSim",
        str(config.resolve()),
        "--workdir",
        str(output.resolve()),
        "--device",
        str(policy.device),
        "--execution",
        policy.fidelity,
        "--precision",
        policy.precision,
        "--noise-backend",
        policy.noise_backend,
        "--torch-threads",
        str(policy.torch_threads),
    ]
    log = output / "runsim.log"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            command, cwd=output, stdout=stream, stderr=subprocess.STDOUT, check=False
        )
    if result.returncode:
        raise RuntimeError(f"PDSCH generation returned {result.returncode}; see {log}")


def _generate_pdsch(
    dump: SlsDump, cell: int, slot: int, output: Path, policy: ExecutionPolicy
) -> dict[str, Any]:
    """Write one multi-UE PDSCH DU TV from source scheduling grants.

    Args:
        dump: Validated SLS input archives and source-order allocations.
        cell: Global one-based source cell ID.
        slot: Global one-based physical slot ID.
        output: New directory created for the PDSCH gNB H5 input, runSim
            YAML and the runSim log.
        policy: LLS device and precision settings forwarded to runSim.

    Returns:
        Manifest fields describing the source UEs, layers and reference boundary.

    Raises:
        FileExistsError: The output directory already exists.
        ValueError: UE layers cannot fit the declared DMRS interface profile.
        RuntimeError: The reference PDSCH generator reports errors.
    """
    rows = dump.allocations(cell, slot)
    m = dump.meta
    du_ports = dump.fronthaul_ports("downlink")
    output.mkdir(parents=True)
    # Catalog base case 3201 supplies normal-CP, single-codeword PDSCH defaults.
    # Grants and exported interfaces override its bandwidth, MCS, layers and ports.
    c = deepcopy(config_manifest(3201)["configuration"])
    template = deepcopy(c["pdsch"][0])
    c["pdsch"] = []
    # Derive the assumed PCI from the one-based source cell ID and the PCI base.
    pci = _PCI_BASE + cell
    # DU interfaces come from the export; source num_tx describes the separate array.
    c["carrier"].update(
        N_grid_size_mu=m["num_prbs"],
        Nant_gNB=du_ports,
        N_FhPort_DL=du_ports,
        Nant_UE=m["num_rx"],
        N_ID_CELL=pci,
        SFN_start=(slot - 1) // 20,
    )
    c["testAlloc"].update(pdsch=len(rows))
    c["SimCtrl"].update(
        N_UE=len(rows),
        N_slot_run=1,
        enableUeRx=0,
        enableDlTxBf=0,
        enable_dynamic_BF=0,
        enable_static_dynamic_beamforming=0,
    )
    name = "ranPerf"
    c["SimCtrl"]["genTV"].update(
        enable=1,
        cuPHY=1,
        FAPI=0,
        forceSlotIdxFlag=1,
        slotIdx=[(slot - 1) % 20],
        TVname=name,
    )
    # Weight columns follow source layers, while DU interfaces can have DMRS-bank gaps.
    interfaces = interface_map(rows, du_ports)
    source_offset = 0
    # Local UE indices are dense; the synthetic RNTI preserves each global source UE identity.
    for index, g in enumerate(rows):
        interface = interfaces[source_offset]
        p = deepcopy(template)
        p.update(
            mcsTable=1,
            mcsIndex=g.mcs,
            nrOfLayers=g.rank,
            rbStart=g.start,
            rbSize=g.count,
            BWPStart=0,
            BWPSize=m["num_prbs"],
            RNTI=_RNTI_BASE + g.ue,
            idxUE=index,
            idxUeg=0,
            portIdx=list(range(interface % 8, interface % 8 + g.rank)),
            SCID=interface // 8,
            DmrsSymbPos=[0, 0, 1, 1] + [0] * 10,
            dmrsConfigType=0,
            numDmrsCdmGrpsNoData=2,
            prcdBf=0,
            digBFInterfaces=du_ports,
            beamIdx=list(range(1, du_ports + 1)),
            seed=m["seed"] + g.ue,
            dataScramblingId=pci,
            DmrsScramblingId=pci,
        )
        c["pdsch"].append(p)
        source_offset += g.rank
    path = output / "runsim.yaml"
    path.write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
    _run_pdsch(path, output, policy)
    # Keep the shared runSim writer unchanged; flatten only this consumer's output layout.
    _flatten_test_inputs(output)
    inputs = list(output.glob("*_gNB_CUPHY*.h5"))
    if len(inputs) != 1:
        raise ValueError("PDSCH generation must produce exactly one gNB TV")
    inputs[0].rename(output / "ranPerf_gNB_CUPHY.h5")
    return {
        "channel": "pdsch",
        "beamforming_policy": "DU symbols without array precoding; source scheduler weights are not applied",
        "source_ues": [g.ue for g in rows],
        "layers": sum(g.rank for g in rows),
        "physical_tbs_policy": "recomputed; SLS abstract TB size not supplied",
        "du_interfaces": du_ports,
        "array_ports": m["num_tx"],
    }


def _noise(clean: torch.Tensor, seed: int, snr_db: float = 40) -> torch.Tensor:
    """Return seeded circular Gaussian noise at the full-grid average SNR.

    Empty resource elements count toward the signal-power average. The real
    and imaginary components each receive half the requested noise power.
    """
    generator = torch.Generator(device=clean.device).manual_seed(seed)
    re = torch.randn(
        clean.shape, dtype=clean.real.dtype, device=clean.device, generator=generator
    )
    im = torch.randn(
        clean.shape, dtype=clean.real.dtype, device=clean.device, generator=generator
    )
    return (
        (re + 1j * im)
        * clean.abs().square().mean().sqrt()
        * 10 ** (-snr_db / 20)
        / 2**0.5
    )


def _generate_pusch(
    dump: SlsDump, cell: int, slot: int, output: Path, policy: ExecutionPolicy
) -> dict[str, Any]:
    """Generate a temporary multi-UE PUSCH receive case from selected DL grants.

    Args:
        dump: Validated SLS archives; ul_allocations selects the temporary UE subset.
        cell: Global one-based source cell ID.
        slot: Source physical slot ID used as a channel-snapshot label.
        output: New directory created for the PUSCH gNB receive H5 file.
        policy: LLS execution settings; device and complex_dtype select
            the storage and precision of synthesized receive IQ tensors.

    Returns:
        Manifest fields describing the derived grants, receive projection and noise.

    Raises:
        FileExistsError: The output directory already exists.
        ValueError: The derived profile exceeds eight total layers.
        RuntimeError: A payload or CRC check fails in the reference receiver.
    """
    rows = dump.ul_allocations(cell, slot)
    m = dump.meta
    du_ports = dump.fronthaul_ports("uplink")
    configs = []
    layer = 0
    output.mkdir(parents=True)
    # Allocate consecutive DMRS ports across UEs while retaining each source rank and MCS.
    for index, g in enumerate(rows):
        row = replace(
            gentv_cfg_row(7201),
            mcs=g.mcs,
            nl=g.rank,
            Nrb=g.count,
            nBWP=m["num_prbs"],
            rb0=g.start,
            nAnt=du_ports,
            slotIdx=(slot - 1) % 20,
            maxLen=2,
            port0=layer,
            RNTI=_RNTI_BASE + g.ue,
            dataScId=_PCI_BASE + cell,
            dmrsScId=_PCI_BASE + cell,
        )
        # White noise is added after RU projection, so the DU uses non-IRC MMSE.
        patch = {
            "configuration": {
                "simulation": {"alg": {"enableIrc": 0, "enable_nCov_shrinkage": 0}},
                "carrier": {
                    "N_grid_size_mu": m["num_prbs"],
                    "N_sc": m["num_subcarriers"],
                    "N_ID_CELL": _PCI_BASE + cell,
                    "Nant_UE": m["num_rx"],
                },
                "pusch": {
                    "idxUE": index,
                    "idxUeg": 0,
                    "digBFInterfaces": du_ports,
                    "beamIdx": list(range(1, du_ports + 1)),
                },
            }
        }
        cfg = PuschConfigBuilder(gentv_manifest(7201)).resolve(
            row, overrides=[PuschConfigOverride.from_mapping("derived-sls", patch)]
        )
        configs.append(cfg)
        layer += g.rank
    configs = tuple(configs)
    if layer > 8:
        raise ValueError("derived UL DMRS profile supports at most eight layers")
    plan = (
        PuschMultiUePlan(configs, policy)
        if len(configs) > 1
        else PuschCasePlan(configs[0], policy)
    )
    try:
        plan.prepare()
        plans = plan.user_plans if len(configs) > 1 else (plan,)
        stream = ThreefryStream(m["seed"] + slot, device=policy.device)
        tx = tuple(p.transmit_with_stream(stream) for p in plans)
        clean = torch.zeros(
            (m["num_subcarriers"], 14, m["num_tx"]),
            dtype=policy.complex_dtype,
            device=policy.device,
        )
        # Physical receive grid: [subcarrier, OFDM symbol, BS port], shared by all UEs.
        effective = []
        for value, g, cfg in zip(tx, rows, configs, strict=True):
            h = torch.as_tensor(
                dump.channel(slot, g.ue, normalize=True), device=policy.device
            )
            # Reciprocity uses the BS-by-UE channel orientation without extra conjugation.
            clean += torch.einsum("fst,fat->fsa", value.transmit.resource_grid, h)
            pm = precoding_matrix(cfg, torch.device(policy.device))
            effective.append(h @ pm if pm is not None else h[:, :, : g.rank])
        # A genie per-tone RU projection isolates DU PUSCH from unavailable 64-RX kernels.
        # H_eff is [tone, 64 BS ports, total layers]; its pseudoinverse separates layers.
        coefficients = torch.linalg.pinv(torch.cat(effective, dim=2)).transpose(1, 2)
        projected = torch.einsum("fsa,fal->fsl", clean, coefficients)
        # Pad separated streams to the UL data-interface count exported by SLS.
        logical = torch.nn.functional.pad(
            projected, (0, du_ports - projected.shape[-1])
        )
        raw = logical + _noise(logical, m["seed"] + 1000 + slot, snr_db=25)
        kwargs = {
            "clean": logical,
            "raw": raw,
            "raw_prach": torch.zeros(
                (1668, du_ports), dtype=policy.complex_dtype, device=policy.device
            ),
            "rng_final_offset": stream.offset,
        }
        if len(configs) > 1:
            r = plan.receive_shared(tx, **kwargs)
        else:
            value = plan.receive_shared(tx[0], **kwargs)
            r = PuschMultiUeResult(
                (value,),
                value.clean_receive_grid,
                value.channel_noise,
                value.raw_receive_grid,
                value.raw_prach_grid,
                value.rng_final_offset,
            )
        # Refuse to serialize a PUSCH reference unless every generated payload decodes exactly.
        if any(
            bool(v.receiver.transport_block_error)
            or not torch.equal(v.payload, v.receiver.decoded_transport_block)
            for v in r.users
        ):
            raise RuntimeError("derived PUSCH payload/CRC validation failed")
        write_pusch_gnb_core_multi(output / "ranPerf_gNB_CUPHY.h5", configs, r)
    finally:
        plan.close()
    return {
        "channel": "pusch",
        "source_ues": [g.ue for g in rows],
        "layers": layer,
        "derived": True,
        "du_interfaces": du_ports,
        "channel_policy": "reciprocal source H, per-UE unit RMS, no conjugation",
        "ru_projection": "genie per-subcarrier ZF to exported UL data interfaces; not the PRG-wide ULBFW test coefficients",
        "noise": "25 dB aggregate logical-grid SNR; deterministic Torch generator; source UL power/noise absent",
        "payload_checked": True,
        "receiver_policy": "non-IRC MMSE for derived white-noise DU grid",
    }


def _generate_srs(
    dump: SlsDump, cell: int, slot: int, output: Path, policy: ExecutionPolicy
) -> dict[str, Any]:
    """Synthesize SRS receive IQ using source H and the temporary UL UE subset.

    Args:
        dump: Validated SLS source channels and selected UE allocations.
        cell: Global one-based source cell ID.
        slot: Source physical slot ID used as a channel-snapshot label.
        output: New directory created for the SRS gNB cuPHY H5 file.
        policy: LLS execution settings; device and complex_dtype select
            the storage and precision of synthesized receive IQ tensors.

    Returns:
        Manifest fields identifying sounding resources and synthetic noise settings.

    Raises:
        FileExistsError: The output directory already exists.
        ValueError: More than four UEs require distinct sounding comb offsets.
        RuntimeError: The reference receiver fails SRS detection.

    """
    rows = dump.ul_allocations(cell, slot)
    m = dump.meta
    srs_ports = dump.fronthaul_ports("srs")
    base = resolve_gentv_case(8512)
    if len(rows) > 4:
        raise ValueError("derived SRS profile supports at most four UEs")
    output.mkdir(parents=True)
    carrier = replace(
        base.carrier,
        grid_resource_blocks=m["num_prbs"],
        gnb_antennas=m["num_tx"],
        gnb_srs_antennas=m["num_tx"],
        ue_antennas=m["num_rx"],
        cell_identity=_PCI_BASE + cell,
        downlink_fronthaul_ports=dump.fronthaul_ports("downlink"),
        uplink_fronthaul_ports=srs_ports,
        sfn_start=(slot - 1) // 20,
    )
    # Case 8512 uses comb 4; separate offsets accommodate up to four UEs on symbol 13.
    pdus = tuple(
        replace(
            base.pdus[0],
            ue_index=i,
            rnti=_RNTI_BASE + g.ue,
            bwp_size=m["num_prbs"],
            antenna_ports=m["num_rx"],
            total_ue_antennas=m["num_rx"],
            resource_set_ue_antennas=m["num_rx"],
            sampled_ue_antennas=m["num_rx"],
            start_symbol=13,
            configuration_index=63,
            comb_offset=i,
            cyclic_shift=0,
            frequency_position=0,
            frequency_shift=0,
            sequence_id=_PCI_BASE + cell,
            estimate_buffer_index=i,
            digital_bf_interfaces=m["num_tx"],
            beam_indices=tuple(range(1, m["num_tx"] + 1)),
        )
        for i, g in enumerate(rows)
    )
    channels = tuple(
        replace(
            base.channels[0],
            snr_db=40,
            input_antennas=m["num_rx"],
            output_antennas=m["num_tx"],
            gain=1,
        )
        for _ in rows
    )
    cfg = replace(
        base,
        carrier=carrier,
        pdus=pdus,
        channels=channels,
        scheduled_ue_count=None,
        slot_index=(slot - 1) % 20,
        dynamic_beamforming=True,
        artifact_reference_requested=True,
    )
    # Supply our own receive grid so the plan does not synthesize an unrelated channel.
    plan = SrsCasePlan(cfg, policy, external_receive_only=True)
    try:
        plan.prepare()
        tx = plan.transmit_shared()
        clean = torch.zeros(
            (m["num_subcarriers"], 14, m["num_tx"]),
            dtype=policy.complex_dtype,
            device=policy.device,
        )
        actual = []
        for t, g in zip(tx, rows, strict=True):
            h = torch.as_tensor(
                dump.channel(slot, g.ue, normalize=True), device=policy.device
            )
            actual.append(h)
            # Sum UE-port contributions: Y[tone, symbol, BS] += X[tone, symbol, UE] H[tone, BS, UE].
            clean += torch.einsum("fst,fat->fsa", t.grid, h)
        r = plan.receive_shared(
            tx,
            clean=clean,
            raw=clean + _noise(clean, m["seed"] + 2000 + slot),
            raw_prach=torch.zeros(
                (1668, m["num_tx"]), dtype=policy.complex_dtype, device=policy.device
            ),
            rng_final_offset=torch.tensor(0, device=policy.device),
        )
        if not r.passed:
            raise RuntimeError("derived SRS detection failed")
        # Preserve the actual source H as metadata; expected estimates come from the receiver.
        r = replace(r, channel_matrices=tuple(actual))
        write_srs_gnb_cuphy(output / "ranPerf_gNB_CUPHY.h5", r)
    finally:
        plan.close()
    return {
        "channel": "srs",
        "source_ues": [g.ue for g in rows],
        "derived": True,
        "sounding_ports_per_ue": m["num_rx"],
        "channel_policy": "reciprocal source H, per-UE unit RMS, no conjugation",
        "profile": "SRS resource scaffold; configIndex63/272 PRBs, symbol13, comb4, distinct UE comb offsets, no hopping",
        "noise_snr_db": 40,
        "uses_real_srs_measurements": False,
    }


def _file_sha256(path: Path) -> str:
    """Hash archives and H5 artifacts with bounded memory regardless of file size."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _select_pairs(dump: SlsDump, slots: list[int] | None) -> list[tuple[int, int]]:
    """Map public zero-based slots to the dump's one-based keys at the boundary."""
    _positive_indices(dump.meta["slot_indices"], "source slot")
    available = {slot - 1 for slot in dump.meta["slot_indices"]}
    if slots is not None:
        missing = set(slots) - available
        if missing:
            raise ValueError(
                f"requested zero-based slots absent from dump: {sorted(missing)}; "
                f"available DL slots: {sorted(available)}"
            )
    return [(c, s) for c, s in dump.pairs if slots is None or s - 1 in slots]


def _validate_interfaces(dump: SlsDump, channels: list[str]) -> dict[str, int]:
    """Validate only interface domains consumed by the selected generators."""
    domains = {
        "downlink": bool(set(channels) & {"pdsch", "dlbfw", "ulbfw", "srs"}),
        "uplink": bool(set(channels) & {"pusch", "ulbfw", "dlbfw"}),
        "srs": "srs" in channels,
    }
    ports = {
        name: dump.fronthaul_ports(name) for name, needed in domains.items() if needed
    }
    if "downlink" in ports and not 1 <= ports["downlink"] <= 16:
        raise ValueError("DL profile supports one to sixteen exported interfaces")
    if "uplink" in ports and ports["uplink"] not in (4, 8, 16):
        raise ValueError("UL profile supports 4, 8 or 16 exported interfaces")
    if "srs" in ports and ports["srs"] != dump.meta["num_tx"]:
        raise ValueError("SRS profile requires unprojected interfaces matching num_tx")
    return ports


def _interface_overrides(args: argparse.Namespace) -> dict[str, int]:
    """Collect explicitly supplied target interface counts."""
    return {
        name: value
        for name in ("downlink", "uplink", "srs")
        if (value := getattr(args, f"{name}_fronthaul_ports", None)) is not None
    }


def _validate_selected_grants(rows: tuple) -> None:
    """Apply converter scheduling limits only to selected cell/slot pairs."""
    if not rows:
        raise ValueError("empty selected cell/slot not yet supported")
    if len({g.ue for g in rows}) != len(rows):
        raise ValueError("multiple TB rows per UE/slot require explicit grouping")
    if len({(g.start, g.count) for g in rows}) != 1:
        raise ValueError("only one co-scheduled frequency group supported")
    if any((g.start, g.count) != (0, 272) for g in rows):
        raise ValueError("profile requires the source full-band group")


def _validate_profile(dump: SlsDump, args: argparse.Namespace) -> list[tuple[int, int]]:
    """Reject unsupported geometry and schedules before creating output artifacts."""
    m = dump.meta
    if (
        m["num_tx"],
        m["num_rx"],
        m["num_prbs"],
        m["num_prbgs"],
        m["prbs_per_prbg"],
        m["subcarrier_spacing_khz"],
    ) != (64, 4, 272, 17, 16, 30):
        raise ValueError(
            "ranPerf requires 64 BS ports, 4 UE ports, 272 PRBs, PRG16, 30kHz"
        )
    ports = _validate_interfaces(dump, args.channels)
    pairs = _select_pairs(dump, args.slots)
    for cell, slot in pairs:
        rows = dump.allocations(cell, slot)
        _validate_selected_grants(rows)
        if "pdsch" in args.channels:
            interface_map(rows, ports["downlink"])
        ul = dump.ul_allocations(cell, slot)
        if "pusch" in args.channels and sum(g.rank for g in ul) > min(
            8, ports["uplink"]
        ):
            raise ValueError(
                "derived UL layers exceed DMRS capacity or exported interfaces"
            )
        if "srs" in args.channels and len(ul) > 4:
            raise ValueError("derived SRS profile exceeds four UEs")
    return pairs


def _initial_summary(dump: SlsDump, args: argparse.Namespace) -> dict[str, Any]:
    """Record source provenance separately from the consumer's assumed PHY settings."""
    m = dump.meta
    warnings = []
    if not all(torch.isfinite(torch.tensor(m["cell_delivered_bits"]))):
        warnings.append(
            "Source cell_delivered_bits contains NaN; median-cell selection cannot be verified. Signal arrays were validated separately."
        )
    summary = {
        "schema": "ranPerf.tv-generation",
        "workload": "ranPerf",
        "input_files": {
            p.name: _file_sha256(p)
            for p in dump.directory.iterdir()
            if p.name in ["channel.npz", "bfw.npz", "slot_config.txt"]
        },
        "source_cells": m["cell_indices"],
        "source_interface_counts": {
            name: (
                None
                if name in getattr(dump, "interface_overrides", {})
                else m.get(f"{name}_fronthaul_ports")
            )
            for name in ("downlink", "uplink", "srs")
        },
        "interface_count_overrides": getattr(dump, "interface_overrides", {}),
        "selected_channels": args.channels,
        "selected_cell_slots": [
            {"source_cell": cell, "absolute_slot": slot - 1}
            for cell, slot in _select_pairs(dump, args.slots)
        ],
        "status": "running",
        "slot_index_base": 0,
        "slot_indices": [slot - 1 for slot in m["slot_indices"]],
        "source_slot_index_base": 1,
        "source_slots": m["slot_indices"],
        "source_grants": len(dump.grants),
        "warnings": warnings,
        "ul_selection": "first floor(N/2) unique scheduled UEs in source text order, minimum one; keep all their layers",
        "timing": "Each source DL slot is an independent scenario; derived UL scenarios share its channel snapshot label and are not inserted into the source TDD timeline.",
        "composition": "independent channel vectors; not a combined launch pattern",
        "profile_defaults": {
            "pci": f"{_PCI_BASE} + one-based global SLS cell ID",
            "pdsch": "PDSCH template scaffold, source grants and exported DL interfaces, two DMRS symbols2/3, ports+SCID banked within exported interfaces, seeded synthetic payload, RV0; source final W is not applied",
            "pusch": "PUSCH template scaffold, source half-UE MCS/ranks/PRBs, 4 UE ports and exported UL interfaces, two DMRS symbols2/3, no UCI/HARQ, reciprocal unit-RMS H with per-subcarrier genie RU projection, 25dB logical-grid noise, non-IRC MMSE receiver",
            "srs": "SRS resource scaffold adapted to source ports and272 PRBs; reciprocal unit-RMS H, source half-UE IDs, 40dB noise",
            "bfw": (
                f"explicit configuration: FP16 algorithm{_BFW_FP16_ALGORITHM}, BFP{_BFW_BFP_BITS}; "
                f"classical calculation from unit-RMS source H averaged per{m['prbs_per_prbg']} PRBs, "
                f"regularization{_BFW_REGULARIZATION}, normalization{_BFW_POWER_NORMALIZATION}; "
                "source final W is not reproduced"
            ),
        },
        "records": [],
    }
    return summary


def _generate_record(
    dump: SlsDump,
    cell: int,
    slot: int,
    channel: str,
    output: Path,
    policy: ExecutionPolicy,
) -> dict[str, Any]:
    """Generate one independent component case and record its artifact hashes."""
    # Paths and public slot indices are zero-based; channel readers still use raw SLS keys.
    target = output / f"cell_{cell}" / f"slot_{slot - 1}" / channel
    started = time.perf_counter()
    if channel == "pdsch":
        record = _generate_pdsch(dump, cell, slot, target, policy)
    elif channel in ("dlbfw", "ulbfw"):
        record = _generate_bfw(dump, cell, slot, target, policy, channel[:2])
    else:
        record = {"pusch": _generate_pusch, "srs": _generate_srs}[channel](
            dump, cell, slot, target, policy
        )
    record.update(
        source_cell=cell,
        source_slot=slot,
        absolute_slot=slot - 1,
        seconds=time.perf_counter() - started,
        source_grants=[
            asdict(g)
            for g in (
                dump.allocations(cell, slot)
                if channel in ("pdsch", "dlbfw")
                else dump.ul_allocations(cell, slot)
            )
        ],
    )
    record["artifacts"] = [
        {
            "path": str(p.relative_to(output)),
            "sha256": _file_sha256(p),
        }
        for p in sorted(target.rglob("*.h5"))
    ]
    return record


def _run_generation(dump: SlsDump, args: argparse.Namespace) -> int:
    """Generate requested cell/slot/channel cases, saving progress after each case."""
    pairs = _validate_profile(dump, args)
    output = args.output_root.resolve()
    if output.exists():
        raise FileExistsError("choose a fresh output root")
    output.mkdir(parents=True)
    policy = ExecutionPolicy(
        device=args.device,
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
    )
    summary = _initial_summary(dump, args)
    manifest = output / "summary.json"
    manifest.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    try:
        # Channels share source identities but are independent tests, not one combined waveform.
        for cell, slot in pairs:
            for channel in args.channels:
                record = _generate_record(dump, cell, slot, channel, output, policy)
                summary["records"].append(record)
                (output / "summary.json").write_text(
                    json.dumps(summary, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                print(
                    f"{channel} cell={cell} slot={slot - 1}: {len(record['artifacts'])} H5 files",
                    flush=True,
                )
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        with suppress(OSError):
            manifest.write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        raise
    summary["status"] = "complete"
    manifest.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return 0


_ZERO_PATTERNS = {
    "pdsch": (
        r"CRC Error Count:\s*(\d+)",
        r"LDPC Error Count:\s*(\d+)",
        r"Fused Rate Matching and Modulation Mapper: Found\s+(\d+) mismatched",
        r"PDSCH: Found\s+(\d+) mismatched symbols",
    ),
    "pusch": (
        r"Error CBs (\d+)",
        r"Mismatched CBs (\d+)",
        r"MismatchedCRC CBs (\d+)",
        r"MismatchedCRC TBs (\d+)",
    ),
}


def _binaries(build_root: Path) -> dict[str, Path]:
    examples = build_root.resolve() / "cuPHY/examples"
    return {
        "pdsch": examples / "pdsch_tx_multi_cell/cuphy_ex_pdsch_tx_multi_cell",
        "pusch": examples / "pusch_rx_multi_pipe/cuphy_ex_pusch_rx_multi_pipe",
        "srs": examples / "srs_bfw/cuphy_ex_srs_bfw",
        "bfw": examples / "srs_bfw/cuphy_ex_srs_bfw",
    }


def _command(binary: Path, path: Path, family: str, mode: int) -> list[str]:
    """Build a standalone invocation; mode 0 uses streams and mode 1 uses graphs."""
    # The shared executable supports independent inputs; paired chaining needs paired references.
    input_flag = {"srs": "--srs", "bfw": "--bfw"}.get(family, "-i")
    command = [str(binary), input_flag, str(path), "-r", "1", "-m", str(mode)]
    if family == "pdsch":
        command += ["-k", "-d", "0"]
    if family == "pusch":
        command += ["-w", "0", "-c", str(min(os.sched_getaffinity(0))), "-g", "0"]
    return command


def _reference_passed(family: str, text: str) -> bool:
    """Require explicit reference success; absence of an error message is insufficient."""
    if family in _ZERO_PATTERNS:
        values = [re.findall(pattern, text) for pattern in _ZERO_PATTERNS[family]]
        return all(v and all(int(x) == 0 for x in v) for v in values)
    marker = "SRS reference check: PASSED!" if family == "srs" else "Test PASS: BFW"
    return (
        marker in text and "Test FAIL" not in text and "mismatch detected" not in text
    )


def _output_text(value: str | bytes | None) -> str:
    """TimeoutExpired can retain bytes even when subprocess text mode is enabled."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def _execute(command: list[str], target: Path) -> tuple[int, str, bool]:
    """Turn native timeouts and launch failures into inspectable failed results."""
    try:
        run = subprocess.run(
            command,
            cwd=target,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as error:
        text = _output_text(error.stdout) + _output_text(error.stderr)
        return 124, text + "\ncuPHY validation timed out after 180 seconds\n", True
    except OSError as error:
        return 127, f"cuPHY process could not start: {error}\n", False
    return run.returncode, run.stdout + run.stderr, False


def _validate_native(tv_root: Path, build_root: Path) -> None:
    """Require stream and graph reference agreement for every generated channel."""
    _, cases = prepare_cubb_gpu_test_bench._cases(tv_root, None)
    binaries = _binaries(build_root)
    results = []
    for (cell, slot), channels in sorted(cases.items()):
        for channel, path in channels.items():
            family = "bfw" if channel.endswith("BFW") else channel.lower()
            input_path = Path(path)
            for mode in (0, 1):
                target = input_path.parent / f"native_m{mode}"
                target.mkdir()
                command = _command(binaries[family], input_path, family, mode)
                returncode, text, timed_out = _execute(command, target)
                (target / "console.log").write_text(text, encoding="utf-8")
                passed = returncode == 0 and _reference_passed(family, text)
                results.append(
                    {
                        "channel": channel.lower(),
                        "source_cell": cell,
                        "absolute_slot": slot,
                        "mode": mode,
                        "passed": passed,
                        "returncode": returncode,
                        "timed_out": timed_out,
                        "command": command,
                        "log": str(target / "console.log"),
                    }
                )
                (tv_root / "native_checks.json").write_text(
                    json.dumps(results, indent=2) + "\n", encoding="utf-8"
                )
                print(
                    f"{channel} mode={mode}: {'PASS' if passed else 'FAIL'}", flush=True
                )
    if any(not result["passed"] for result in results):
        raise RuntimeError(
            f"native reference validation failed; see {tv_root / 'native_checks.json'}"
        )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dump-dir",
        type=Path,
        required=True,
        help="Existing SLS directory containing slot_config.txt, channel.npz and bfw.npz",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Parent for a new ranPerf workload directory",
    )
    parser.add_argument(
        "--slots",
        type=int,
        nargs="+",
        help="Zero-based absolute DL slots; omit to use all exported slots",
    )
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument(
        "--benchmark-template",
        type=Path,
        default=Path(__file__).resolve().parent
        / "cubb_gpu_test_config_sls_tvs_f14.yaml",
    )
    parser.add_argument(
        "--cuphy-build",
        type=Path,
        help="Optional cuPHY build directory for five-channel native reference checks",
    )
    for direction in ("downlink", "uplink", "srs"):
        parser.add_argument(
            f"--{direction}-fronthaul-ports",
            type=int,
            help="Target interface count for the workload; must agree with any archived value",
        )
    args = parser.parse_args(argv)
    args.channels = ["pdsch", "pusch", "srs", "dlbfw", "ulbfw"]
    args.output_root = args.output_dir.resolve() / "ranPerf"
    return args


def main(argv: list[str] | None = None) -> int:
    """Convert an exported SLS dump, prepare benchmark YAML and optionally check cuPHY.

    Args:
        argv: Command-line arguments, or None to read sys.argv.

    Returns:
        Zero after all five channel types and the benchmark configuration are written.

    Raises:
        ValueError: The dump, schedule, interface counts or benchmark template is invalid.
        FileExistsError: The ranPerf output directory already exists.
        RuntimeError: Generation or an optional native reference check fails.
    """
    args = _parse_args(argv)
    # Validate the template before starting expensive PHY generation.
    _, config = prepare_cubb_gpu_test_bench._template(args.benchmark_template.resolve())
    if (
        config["usecase"] != "F14"
        or config.get("rec_bf") is not True
        or config.get("no_pdsch", False)
        or config.get("no_pusch", False)
    ):
        raise ValueError(
            "benchmark template must enable F14 reciprocal BF and both data directions"
        )
    torch.set_num_threads(1)
    dump = SlsDump(args.dump_dir.resolve(), interface_counts=_interface_overrides(args))
    try:
        _run_generation(dump, args)
    finally:
        dump.close()
    prepare_cubb_gpu_test_bench.main(
        [
            "--template",
            str(args.benchmark_template.resolve()),
            "--tv-root",
            str(args.output_root),
            "--output-root",
            str(args.output_root / "benchmark"),
        ]
    )
    if args.cuphy_build:
        _validate_native(args.output_root, args.cuphy_build)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
