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

"""Native LDPC/QAM curve measurement on one caller-selected device."""

import hashlib
import json
import math
import os
import platform
import re
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from aerial_lls.common.modulation import modulate
from aerial_lls.common.pxsch.soft_demapper import _simplified_soft_demap_torch
from aerial_lls.common.scrambling import build_gold_sequence
from aerial_lls.fec.crc import add_crc_batch
from aerial_lls.fec.ldpc import (
    decode_ldpc,
    derate_match,
    encode_ldpc,
    ldpc_parity_nodes,
    prepare_ldpc_decoder,
    rate_match,
)
from aerial_lls.pusch.config import CodingConfig, _derive_coding
from aerial_lls.runtime import CudaGraphRunner, RuntimeTelemetry, ThreefryStream
from aerial_lls.runtime.batch import BatchAxes
from aerial_lls.runtime.numerical_policy import RuntimeConfig
from aerial_lls.runtime.sweep import DeviceCounterAccumulator

from .tables import CurveKey, _digest, _json_value, awgn_document, read_awgn, write_json


def _positive_integer(value, name) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive built-in integer")


@dataclass(frozen=True, slots=True)
class _AccountingBudget:
    # Native host coding derivation only needs these three budget coordinates.
    # This is deliberately NOT a ResourceAllocation or a physical RE mask.
    rb_size: int
    data_resource_elements: int
    layers: int


@dataclass(frozen=True, slots=True)
class AwgnCodingSpec:
    """One Table-2 grant, its native coding budget and bounded sampling settings.

    Construct through ``make_awgn_specs`` for ordinary curve generation. The
    explicit fields support controlled coding/overhead comparisons; neither
    metadata digests nor execution mode change the coordinate-based RNG seeds.
    """

    coding: CodingConfig
    key: CurveKey
    rb_size: int
    data_resource_elements: int
    layers: int
    profile_id: str
    snr_db: tuple[float, ...]
    seed_epoch: int
    replicas_per_batch: int
    target_errors: int
    max_trials: int
    timeout_seconds: float
    source_digest: str
    bundle_digest: str
    numerical_mode: str = "eager"
    precision: str = "fp64"
    noise_backend: str = "threefry"
    decoder_iterations: int = 8
    rnti: int = 0
    data_scrambling_identity: int = 0
    # PDSCH CSI-RS reservation can reduce G without reselecting its authored
    # transport size. This explicit nominal budget is not a waveform RE mask.
    tbs_resource_elements: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.coding, CodingConfig) or not isinstance(
            self.key, CurveKey
        ):
            raise TypeError(
                "QAM measurement needs native coding and an exact typed key"
            )
        for name in (
            "rb_size",
            "data_resource_elements",
            "layers",
            "replicas_per_batch",
            "target_errors",
            "max_trials",
            "decoder_iterations",
        ):
            _positive_integer(getattr(self, name), name)
        if not 1 <= self.layers <= 4 or not 1 <= self.rb_size <= 273:
            raise ValueError("QAM budget lies outside the Table-2 rank/PRB contract")
        if self.tbs_resource_elements is not None:
            _positive_integer(self.tbs_resource_elements, "tbs_resource_elements")
            if self.tbs_resource_elements < self.data_resource_elements:
                raise ValueError("nominal TBS budget cannot be below transmitted RE")
        if not isinstance(self.profile_id, str) or not self.profile_id:
            raise ValueError("QAM accounting profile must have an explicit identity")
        self._validate_sampling_controls()
        snr = tuple(self.snr_db)
        if (
            not snr
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in snr)
            or any(a >= b for a, b in zip(snr, snr[1:]))
        ):
            raise ValueError("SNR points must be finite and strictly increasing")
        object.__setattr__(self, "snr_db", tuple(float(v) for v in snr))
        self.verify_structure()
        self.digest

    def _validate_sampling_controls(self) -> None:
        """Validate sampling provenance, RNG controls, execution mode, and timeout."""
        for name in ("source_digest", "bundle_digest"):
            if (
                not isinstance(getattr(self, name), str)
                or re.fullmatch("[0-9a-f]{64}", getattr(self, name)) is None
            ):
                raise ValueError(f"{name} must be a SHA256 digest")
        if type(self.seed_epoch) is not int or not 0 <= self.seed_epoch < 2**63:
            raise ValueError("seed epoch must be a nonnegative signed-64-bit integer")
        for name, maximum in (("rnti", 65535), ("data_scrambling_identity", 1023)):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= maximum:
                raise ValueError(f"invalid QAM scrambling {name}")
        if self.numerical_mode not in ("eager", "graph"):
            raise ValueError("measurement requires explicit eager or graph execution")
        if self.precision != "fp64" or self.noise_backend != "threefry":
            raise ValueError("QAM measurements require frozen fp64/Threefry")
        if (
            type(self.timeout_seconds) not in (int, float)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout must be finite and positive")

    def verify_structure(self) -> None:
        coding = self.coding
        for name in coding.__dataclass_fields__:
            value = getattr(coding, name)
            if name in (
                "modulation",
                "transport_crc",
                "target_code_rate",
                "lbrm_enabled",
            ):
                continue
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"coding {name} must be a nonnegative built-in integer"
                )
        if coding.mcs_table != 1 or not 0 <= coding.mcs_index <= 27:
            raise ValueError("QAM measurement supports standardized Table2 only")
        if (
            coding.lbrm_enabled
            or coding.nref
            or coding.redundancy_version not in range(4)
        ):
            raise ValueError(
                "LBRM or invalid RV needs a separately supported coding profile"
            )
        expected = _derive_coding(
            {
                "mcsTable": coding.mcs_table,
                "mcsIndex": coding.mcs_index,
                "rvIndex": coding.redundancy_version,
            },
            _AccountingBudget(
                self.rb_size,
                self.data_resource_elements
                if self.tbs_resource_elements is None
                else self.tbs_resource_elements,
                self.layers,
            ),
        )
        # Independently derive TBS/segmentation/lifting from nominal RE and G
        # from transmitted RE. Reserved-RE profiles bind both, rather than
        # forcing a smaller TBS or mislabelling the resulting CBS.
        expected = replace(
            expected,
            rate_matched_bits=(
                self.data_resource_elements * self.layers * expected.modulation_order
            ),
        )
        if expected != coding:
            raise ValueError(
                "coding is not independently reproducible from the QAM budget"
            )
        key = CurveKey(
            mcs_table=2,
            mcs=coding.mcs_index,
            layers=self.layers,
            base_graph=coding.base_graph,
            cbs=coding.code_block_payload_size,
        )
        if key != self.key:
            raise ValueError("QAM coding does not derive the requested exact key")
        crc = 24 if coding.transport_block_size > 3824 else 16
        segmented = coding.transport_block_size + crc
        if coding.code_blocks > 1:
            segmented += 24 * coding.code_blocks
        if segmented != coding.code_blocks * coding.code_block_payload_size:
            raise ValueError("fractional CBS or inconsistent segmentation is forbidden")
        unit = self.layers * coding.modulation_order
        if (
            coding.rate_matched_bits % unit
            or coding.rate_matched_bits // unit < coding.code_blocks
        ):
            raise ValueError("invalid per-CB rate-match partition")
        if self.max_trials < coding.code_blocks:
            raise ValueError("trial budget cannot hold even one physical transport")

    @property
    def measurement_path(self):
        return "qam_accounting"

    @property
    def rate_matched_lengths(self):
        unit = self.layers * self.coding.modulation_order
        short, remainder = divmod(
            self.coding.rate_matched_bits // unit, self.coding.code_blocks
        )
        return (unit * short,) * (self.coding.code_blocks - remainder) + (
            unit * (short + 1),
        ) * remainder

    @property
    def rate_match_signature(self):
        lengths = self.rate_matched_lengths
        return min(lengths), max(lengths)

    @property
    def code_blocks_per_transport(self):
        return self.coding.code_blocks

    @property
    def batch_trial_capacity(self):
        return self.replicas_per_batch * self.code_blocks_per_transport

    @property
    def batch_axes(self):
        return BatchAxes((("replica", self.replicas_per_batch),))

    @property
    def digest(self):
        payload = {
            name: _json_value(getattr(self, name))
            for name in self.__dataclass_fields__
            if name != "tbs_resource_elements" or self.tbs_resource_elements is not None
        }
        return hashlib.sha256(
            json.dumps(
                payload, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()


def _device(device, *, allow_gpu5_overflow=False):
    """Use the caller\'s single visible GPU or CPU; no host-specific admission."""
    target = torch.device(device)
    if target.type == "cpu":
        return target, None
    if target.type != "cuda" or target.index not in (None, 0):
        raise ValueError("measurement worker must use CPU or local cuda:0")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and (not visible or "," in visible):
        raise ValueError(
            "measurement requires one visible GPU; set CUDA_VISIBLE_DEVICES"
        )
    if torch.cuda.device_count() != 1:
        raise ValueError(
            "measurement requires one visible GPU; set CUDA_VISIBLE_DEVICES"
        )
    actual = "GPU-" + str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    return torch.device("cuda:0"), actual


def _batch_seed(spec, snr, batch_index):
    # Exclude numerical mode and E: controlled eager/graph and E-variant
    # comparisons share payload seeds. Noise draw lengths remain explicit.
    digest = _digest(
        (
            "coordinate-sha256-v1",
            spec.seed_epoch,
            asdict(spec.key),
            float(snr).hex(),
            batch_index,
        )
    )
    return int(digest[:16], 16) % (2**63)


class _QamBatch:
    """One fixed replica shape; native primitives inside native graph runner."""

    def __init__(self, spec, replicas, device, telemetry) -> None:
        self.spec, self.replicas, self.device = spec, replicas, device
        self.stream = ThreefryStream(0, device=device)
        self.counters = DeviceCounterAccumulator(
            ("trials", "errors", "transport_trials", "transport_errors"), device=device
        )
        self.inputs = {
            "seed": torch.zeros((), device=device, dtype=torch.int64),
            "variance": torch.ones((), device=device, dtype=torch.float64),
        }
        self.inputs["payload"] = torch.empty(
            (spec.coding.transport_block_size, replicas),
            device=device,
            dtype=torch.uint8,
        )
        self.inputs["normal"] = torch.empty(
            2
            * replicas
            * spec.coding.rate_matched_bits
            // spec.coding.modulation_order,
            device=device,
            dtype=torch.float64,
        )
        self.ones = torch.ones((), device=device, dtype=torch.float64)
        self.trial_count = torch.tensor(
            replicas * spec.coding.code_blocks, device=device, dtype=torch.int64
        )
        self.transport_count = torch.tensor(replicas, device=device, dtype=torch.int64)
        qm = spec.coding.modulation_order
        self.amplitude = torch.tensor(
            {
                2: 1 / math.sqrt(2),
                4: 1 / math.sqrt(10),
                6: 1 / math.sqrt(42),
                8: 1 / math.sqrt(170),
            }[qm],
            device=device,
            dtype=torch.float64,
        )
        self.two = torch.tensor(2.0, device=device, dtype=torch.float64)
        self.levels = tuple(
            torch.tensor(float(level), device=device, dtype=torch.float64)
            for level in {2: (), 4: (2,), 6: (4, 2), 8: (8, 4, 2)}[qm]
        )
        c = spec.coding
        gold = build_gold_sequence(
            spec.rnti * 2**15 + spec.data_scrambling_identity,
            c.rate_matched_bits,
            device,
        ).reshape(-1)
        self.scrambling = []
        start = 0
        for length in spec.rate_matched_lengths:
            self.scrambling.append(
                gold[start : start + length].repeat(replicas).reshape(-1, 1)
            )
            start += length
        self.scrambling_signs = tuple(
            1 - 2 * bits.reshape(-1).to(torch.float64) for bits in self.scrambling
        )
        self.decoders = tuple(
            prepare_ldpc_decoder(
                base_graph=c.base_graph,
                lifting_set_index=c.lifting_set_index,
                lifting_size=c.lifting_size,
                parity_nodes=ldpc_parity_nodes(
                    blocks=replicas,
                    base_graph=c.base_graph,
                    block_size=c.code_block_size,
                    filler_bits=c.filler_bits,
                    lifting_size=c.lifting_size,
                    redundancy_version=c.redundancy_version,
                    nref=c.nref,
                    output_length=replicas * length,
                ),
                device=device,
            )
            for length in spec.rate_matched_lengths
        )
        self.runner = (
            CudaGraphRunner(
                self._numerics,
                telemetry=telemetry,
                warmup=2,
                stable_inputs=True,
                allow_fallback=False,
            )
            if spec.numerical_mode == "graph"
            else None
        )

    def _numerics(self, inputs):
        c, r = self.spec.coding, self.replicas
        physical = c.code_blocks
        self.counters.reset()
        payload = inputs["payload"]
        attached = add_crc_batch(payload, c.transport_crc)
        if physical == 1:
            blocks = attached
            crc = c.transport_crc
        else:
            payload_size = c.code_block_payload_size - 24
            blocks = (
                attached.reshape(physical, payload_size, r)
                .permute(1, 0, 2)
                .reshape(payload_size, physical * r)
            )
            blocks = add_crc_batch(blocks, "24B")
            crc = "24B"
        segments = torch.full(
            (c.code_block_size, physical * r), -1, device=self.device, dtype=torch.int16
        )
        segments[: c.code_block_payload_size] = blocks
        encoded = encode_ldpc(
            segments,
            blocks=physical * r,
            block_size=c.code_block_size,
            filler_bits=c.filler_bits,
            base_graph=c.base_graph,
            lifting_set_index=c.lifting_set_index,
            lifting_size=c.lifting_size,
        )
        errors = []
        variance = inputs["variance"]
        # Explicit zero-noise reference is supported by this numerical batch;
        # finite-SNR curve measurements never select this denominator branch.
        denominator = torch.where(variance > 0, variance, self.ones)
        noise_start = 0
        for index, (length, decoder) in enumerate(
            zip(self.spec.rate_matched_lengths, self.decoders, strict=True)
        ):
            # Rate-match each physical CB across its independent replicas.
            # Packing all replicas into one physical transport would distribute
            # short/long E across the wrong code blocks when G/C is unequal.
            coded = encoded[:, index * r : (index + 1) * r]
            matched = rate_match(
                coded,
                blocks=r,
                modulation_order=c.modulation_order,
                layers=self.spec.layers,
                redundancy_version=c.redundancy_version,
                base_graph=c.base_graph,
                lifting_size=c.lifting_size,
                nref=c.nref,
                output_length=r * length,
                filler_range=(
                    c.code_block_payload_size - 2 * c.lifting_size,
                    c.code_block_size - 2 * c.lifting_size,
                ),
            )
            scrambled = torch.bitwise_xor(
                matched.to(torch.uint8), self.scrambling[index]
            )
            symbols = modulate(scrambled, c.modulation)
            noise_stop = noise_start + symbols.numel() * 2
            normal = inputs["normal"][noise_start:noise_stop].reshape(-1, 2)
            noise_start = noise_stop
            received = symbols.reshape(-1) + torch.complex(
                normal[:, 0], normal[:, 1]
            ) * torch.sqrt(variance / 2)
            noise = denominator.expand(received.numel())
            llrs = _simplified_soft_demap_torch(
                values=received,
                qam=c.modulation_order,
                noise=noise,
                fp_flag=0,
                fp_flag_out=0,
                amplitude=self.amplitude,
                two=self.two,
                levels=self.levels,
            )
            llrs.mul_(self.scrambling_signs[index])
            recovered, _, _, _ = derate_match(
                llrs,
                blocks=r,
                modulation_order=c.modulation_order,
                layers=self.spec.layers,
                base_graph=c.base_graph,
                block_size=c.code_block_size,
                filler_bits=c.filler_bits,
                block_payload_size=c.code_block_payload_size,
                lifting_size=c.lifting_size,
                redundancy_version=c.redundancy_version,
                nref=c.nref,
                output_length=r * length,
            )
            decoded, _ = decode_ldpc(
                recovered,
                decoder,
                maximum_iterations=self.spec.decoder_iterations,
                base_graph=c.base_graph,
                fast=False,
            )
            width = 24 if crc.startswith("24") else 16
            payload_size = c.code_block_payload_size - width
            expected = add_crc_batch(decoded[:payload_size], crc)
            errors.append(
                torch.any(
                    expected[payload_size:]
                    != decoded[payload_size : c.code_block_payload_size],
                    dim=0,
                )
            )
        failed = torch.stack(errors)
        self.counters.add(
            {
                "trials": self.trial_count,
                "errors": failed.sum(),
                "transport_trials": self.transport_count,
                "transport_errors": failed.any(dim=0).sum(),
            }
        )
        return {name: self.counters.tensor(name) for name in self.counters.names} | {
            "rng_offset": self.stream.offset
        }

    def run(self, seed, variance):
        # Native AS241 uses data-dependent boolean compaction and cannot be
        # captured. Draw with unmodified Threefry on the device, then stage
        # fixed-address inputs. Warmup/capture cannot consume scientific RNG.
        self.stream.reset(seed)
        self.inputs["payload"].copy_(
            self.stream.payload_bits(self.inputs["payload"].numel()).reshape_as(
                self.inputs["payload"]
            )
        )
        self.inputs["normal"].copy_(self.stream.randn(self.inputs["normal"].numel()))
        self.inputs["seed"].fill_(seed)
        self.inputs["variance"].fill_(variance)
        result = (
            self.runner(self.inputs)
            if self.runner is not None
            else self._numerics(self.inputs)
        )
        return {name: int(value.item()) for name, value in result.items()}

    def close(self) -> None:
        if self.runner is not None:
            self.runner.reset()


def _validate_awgn_coordinate(
    value: object, minimum: int, maximum: int, message: str
) -> None:
    """Validate one bounded integer radio coordinate with its original diagnostic."""
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(message)


def _validate_awgn_batch_counts(
    counts: dict[str, int], replicas: int, spec: AwgnCodingSpec
) -> None:
    """Validate whole-transport and code-block counts from a native QAM batch."""
    if (
        counts["trials"] != replicas * spec.code_blocks_per_transport
        or counts["transport_trials"] != replicas
        or any(type(counts[name]) is not int or counts[name] < 0 for name in counts)
        or counts["errors"] > counts["trials"]
        or counts["transport_errors"] > replicas
        or counts["transport_errors"] > counts["errors"]
        or (
            counts["errors"]
            > counts["transport_errors"] * spec.code_blocks_per_transport
        )
    ):
        raise ValueError("invalid native measurement counts")


def _measure_awgn_snr_point(
    spec: AwgnCodingSpec,
    snr: float,
    point_index: int,
    *,
    device: torch.device,
    telemetry: RuntimeTelemetry,
    engines: dict[int, _QamBatch],
    elapsed_seconds: float,
    incomplete: bool,
    rng_batches: list[dict[str, int]],
) -> tuple[int, int, int, float, bool]:
    """Measure one SNR point with shared engines, elapsed budget, and RNG audit."""
    trials = errors = batch_index = 0
    while trials < spec.max_trials and errors < spec.target_errors:
        replicas = min(
            spec.replicas_per_batch,
            (spec.max_trials - trials) // spec.code_blocks_per_transport,
        )
        if not replicas:
            break
        if elapsed_seconds >= spec.timeout_seconds:
            incomplete = True
            break
        seed = _batch_seed(spec, snr, batch_index)
        started = time.monotonic()
        if replicas not in engines:
            engines[replicas] = _QamBatch(
                spec=spec, replicas=replicas, device=device, telemetry=telemetry
            )
        counts = engines[replicas].run(seed, 10.0 ** (-snr / 10.0))
        _validate_awgn_batch_counts(counts, replicas, spec)
        elapsed_seconds += time.monotonic() - started
        trials += counts["trials"]
        errors += counts["errors"]
        rng_batches.append(
            dict(
                point=point_index,
                batch=batch_index,
                seed=seed,
                replicas=replicas,
                final_offset=counts["rng_offset"],
            )
        )
        batch_index += 1
    return (trials, errors, batch_index, elapsed_seconds, incomplete)


@torch.inference_mode()
def measure_curve(spec, device: str) -> dict:
    """Measure native QAM batches; each replica contains whole physical transports."""
    if not isinstance(spec, AwgnCodingSpec):
        raise TypeError("measurement requires a native QAM coding specification")
    spec.verify_structure()
    for snr in spec.snr_db:
        try:
            variance = 10.0 ** (-snr / 10.0)
        except OverflowError as error:
            raise ValueError("SNR has unrepresentable noise power") from error
        if not math.isfinite(variance) or variance <= 0:
            raise ValueError("SNR has unrepresentable noise power")
    (target, uuid) = _device(device)
    if target.type == "cpu" and spec.numerical_mode == "graph":
        raise ValueError("graph measurement requires CUDA")
    telemetry = RuntimeTelemetry()
    (engines, points, rng_batches) = ({}, [], [])
    elapsed = 0.0
    incomplete = False
    runtime = RuntimeConfig.create(
        device=target,
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        backend="graph" if spec.numerical_mode == "graph" else "prepared",
        require_graph=spec.numerical_mode == "graph",
        graph_warmup=1,
    )
    try:
        with runtime.activated():
            for point_index, snr in enumerate(spec.snr_db):
                (trials, errors, batch_index, elapsed, incomplete) = (
                    _measure_awgn_snr_point(
                        spec,
                        snr,
                        point_index,
                        device=target,
                        telemetry=telemetry,
                        engines=engines,
                        elapsed_seconds=elapsed,
                        incomplete=incomplete,
                        rng_batches=rng_batches,
                    )
                )
                reason = (
                    "timeout"
                    if incomplete
                    else "target_errors"
                    if errors >= spec.target_errors
                    else "max_trials"
                )
                points.append(
                    dict(
                        snr_db=snr,
                        n_errors=errors,
                        n_trials=trials,
                        batches=batch_index,
                        stopping_reason=reason,
                    )
                )
                if incomplete:
                    break
    finally:
        for engine in engines.values():
            engine.close()
    return dict(
        status="incomplete" if incomplete else "complete",
        curve={
            name: [p[name] for p in points]
            for name in ("snr_db", "n_errors", "n_trials")
        },
        points=points,
        rng_batches=rng_batches,
        telemetry=dict(telemetry.snapshot().counters),
        provenance=dict(
            source_digest=spec.source_digest,
            device_uuid=uuid,
            precision="fp64",
            noise_backend="threefry",
            rng_algorithm="lls-threefry4x64",
            seed_coordinate_rule="coordinate-sha256-v1",
            decoder="lls-layered-normalized-min-sum",
            decoder_iterations=spec.decoder_iterations,
            scrambling=dict(
                rnti=spec.rnti, data_scrambling_identity=spec.data_scrambling_identity
            ),
            demapper="lls-simplified-QAM",
            gaussian_rng_scope="device_eager_pre_stage",
            transport_error_rule="any_code_block_crc_failure",
            torch_version=torch.__version__,
            cuda_version=torch.version.cuda,
            elapsed_seconds=elapsed,
        ),
    )


def sampling_source_digest():
    """Bind actual native sources and numerical runtime, with portable paths."""
    root = Path(__file__).resolve().parents[1]
    files = tuple(
        (str(path.relative_to(root)), hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(root.rglob("*.py"))
    )
    return _digest(
        (
            "native-calibration-eager-source-v1",
            files,
            platform.python_version(),
            torch.__version__,
            torch.version.cuda,
        )
    )


def awgn_numerical_source_digest():
    """Reproduce the frozen AWGN native numerical closure from actual bytes.

    Matching an artifact's self-reported digest is insufficient: native
    coding/runtime sources used for channel sampling must be those which
    generated its AWGN parent. Channel-specific sources are bound separately.
    """
    root = Path(__file__).resolve().parents[1]
    paths = {Path(__file__)}
    paths.update(
        path
        for family in ("fec", "pusch", "runtime", "common")
        for path in (root / family).rglob("*.py")
    )
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("native AWGN source closure must contain actual regular files")
    return _digest(
        {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        }
    )


def make_awgn_specs(
    *,
    mcs,
    prbs,
    layers,
    snr_db,
    max_trials=4096,
    replicas=16,
    target_errors=100,
    seed=20261003,
    data_re_per_prb=142,
    device="cuda:0",
):
    """Derive native coding from coordinates; users never author SHA fields."""
    from aerial_lls.pusch.config import _derive_coding

    _validate_awgn_coordinate(
        value=data_re_per_prb,
        minimum=1,
        maximum=156,
        message="data RE per PRB must be an integer from 1 to 156",
    )
    source = awgn_numerical_source_digest()
    mode = "eager" if torch.device(device).type == "cpu" else "graph"
    specs = {}
    for prb in sorted(set(prbs)):
        _validate_awgn_coordinate(
            value=prb,
            minimum=1,
            maximum=273,
            message="PRB widths must be integers from 1 to 273",
        )
        for rank in sorted(set(layers)):
            _validate_awgn_coordinate(
                value=rank,
                minimum=1,
                maximum=4,
                message="layers must be integers from 1 to 4",
            )
            for index in sorted(set(mcs)):
                _validate_awgn_coordinate(
                    value=index,
                    minimum=0,
                    maximum=27,
                    message="MCS indices must be Table-2 indices 0--27",
                )
                budget = _AccountingBudget(prb, data_re_per_prb * prb, rank)
                coding = _derive_coding(
                    {"mcsTable": 1, "mcsIndex": index, "rvIndex": 0}, budget
                )
                key = CurveKey(
                    mcs_table=2,
                    mcs=index,
                    layers=rank,
                    base_graph=coding.base_graph,
                    cbs=coding.code_block_payload_size,
                )
                # The identity is five-dimensional. Keep the smallest requested
                # PRB representative when several grants collapse to one key.
                if key in specs:
                    continue
                specs[key] = AwgnCodingSpec(
                    coding=coding,
                    key=key,
                    rb_size=prb,
                    data_resource_elements=budget.data_resource_elements,
                    layers=rank,
                    profile_id="lls-public-awgn-v1",
                    snr_db=tuple(snr_db),
                    seed_epoch=seed,
                    replicas_per_batch=replicas,
                    target_errors=target_errors,
                    max_trials=max_trials,
                    timeout_seconds=3600.0,
                    source_digest=source,
                    bundle_digest=_digest(("user-radio-coordinates", data_re_per_prb)),
                    numerical_mode=mode,
                )
    if not specs:
        raise ValueError("at least one MCS, PRB and layer configuration is required")
    return tuple(specs[key] for key in sorted(specs))


def generate_awgn(output, *, base=None, **settings):
    """Measure requested keys and publish a flat file, optionally updating a bank.

    ``base`` is read-only. Existing keys are replaced only in the NEW output;
    other measurements, including higher ranks, are retained verbatim.
    """
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"use a new output path: {output}")
    specs = make_awgn_specs(**settings)
    rows = {}
    if base is not None:
        encoded = json.loads(Path(base).read_text())
        read_awgn(Path(base))
        rows = {CurveKey.from_mapping(row["key"]): row for row in encoded["curves"]}
    for spec in specs:
        report = measure_curve(spec, settings.get("device", "cuda:0"))
        if report["status"] != "complete":
            raise RuntimeError(
                f"measurement incomplete for {spec.key}; no table published"
            )
        c = spec.coding
        provenance = dict(
            report["provenance"],
            measurement_channel="PUSCH",
            n_prb=spec.rb_size,
            layers=spec.layers,
            data_resource_elements=spec.data_resource_elements,
            qm=c.modulation_order,
            target_code_rate=c.target_code_rate / 1024,
            tbs=c.transport_block_size,
            n_code_blocks=c.code_blocks,
            rate_matched_lengths=list(spec.rate_matched_lengths),
            seed_epoch=spec.seed_epoch,
            measurement_path="qam_accounting",
            representative_policy="smallest_requested_prb",
        )
        rows[spec.key] = dict(
            key=asdict(spec.key), curve=report["curve"], provenance=provenance
        )
        print(
            f"measured {spec.key}: {sum(report['curve']['n_trials'])} CB trials",
            flush=True,
        )
    document = awgn_document(rows.values())
    write_json(output, document)
    return document
