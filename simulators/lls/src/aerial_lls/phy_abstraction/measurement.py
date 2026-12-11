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

"""Native whole-transport fading trials and post-equalizer SINR extraction."""

import hashlib
import math
from dataclasses import replace

import torch

from aerial_lls.channel.awgn import draw_awgn_standard
from aerial_lls.fec.ldpc import decode_ldpc, derate_match, prepare_ldpc_decoder
from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.pusch.equalizer import equalize_pusch_mmse
from aerial_lls.pusch.receiver_performance import (
    _soft_demap,
    prepare_pusch_performance_decode_input,
)
from aerial_lls.pusch.transmitter import transmit_eager
from aerial_lls.runtime import ThreefryStream
from aerial_lls.runtime.cuda_graph import CudaGraphRunner
from aerial_lls.runtime.numerical_policy import RuntimeConfig

from .awgn import _device, sampling_source_digest
from .tables import _digest, _json_value, key_from_pusch


def post_equalizer_rb_sinr(
    residual_errors: torch.Tensor,
    *,
    first_subcarrier: int,
    rb_count: int,
    layers: int,
    layout: str,
) -> torch.Tensor:
    """Return (layer, allocated PRB) mean linear SINR.

    Accept native TDI0 ``layer_frequency`` or explicitly per-symbol TDI2
    ``layer_frequency_symbol`` residuals. DMRS-page/cumulative TDI1 residuals
    must not be relabeled as symbols by a caller. This is offline extraction,
    not a CUDA-graph kernel; validation deliberately observes device values.
    """
    if (
        not isinstance(residual_errors, torch.Tensor)
        or not residual_errors.is_floating_point()
    ):
        raise ValueError("residual variance must be a real floating tensor")
    for name, value, minimum in (
        ("first_subcarrier", first_subcarrier, 0),
        ("rb_count", rb_count, 1),
        ("layers", layers, 1),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} is outside its integer domain")
    dimensions = {"layer_frequency": 2, "layer_frequency_symbol": 3}
    if layout not in dimensions or residual_errors.ndim != dimensions[layout]:
        raise ValueError("native residual layout must be explicit and unambiguous")
    end = first_subcarrier + 12 * rb_count
    if residual_errors.shape[0] != layers or end > residual_errors.shape[1]:
        raise ValueError("residual grid does not cover the declared layers/allocation")
    selected = residual_errors[:, first_subcarrier:end]
    if selected.numel() == 0 or not bool(
        torch.all(torch.isfinite(selected) & (selected > 0))
    ):
        raise ValueError("allocated residual variances must be finite and positive")
    sinr = selected.reciprocal()
    if not bool(torch.all(torch.isfinite(sinr))):
        raise ValueError("post-equalizer linear SINR overflow")
    if sinr.ndim == 3:
        sinr = sinr.mean(dim=-1)
    return sinr.reshape(layers, rb_count, 12).mean(dim=-1)


def _tensor_hash(value):
    return hashlib.sha256(
        value.detach().contiguous().cpu().numpy().tobytes()
    ).hexdigest()


def _validate_tdl_inputs(
    config, cfr, channel, matrix, noise_variance, trial_seed
) -> None:
    from aerial_lls.channel.config import TdlChannelConfig
    from aerial_lls.channel.tdl import tdl_frequency_response_for_slot

    carrier = config.carrier
    if not isinstance(channel, TdlChannelConfig):
        raise ValueError("waveform path requires typed native TDL channel")
    if (
        channel.sample_rate_hz != carrier.sample_rate_hz
        or channel.sample_period_seconds != carrier.sample_period_seconds
        or channel.cfo_hz
        or channel.delay_seconds
        or channel.rng_seed != trial_seed
        or not math.isclose(
            noise_variance, 10 ** (-channel.snr_db / 10.0), rel_tol=1e-12
        )
    ):
        raise ValueError(
            "waveform channel sampling/noise/seed differs from declared trial"
        )
    if (
        not isinstance(matrix, torch.Tensor)
        or matrix.dtype != torch.complex128
        or matrix.device != cfr.device
        or matrix.ndim != 4
        or tuple(matrix.shape[:3])
        != (channel.input_antennas, channel.output_antennas, channel.fir_length)
        or channel.input_antennas != config.allocation.layers
        or channel.output_antennas != config.channel.output_antennas
        or not bool(torch.isfinite(matrix).all())
    ):
        raise ValueError("native FIR matrix layout/values disagree with channel")
    start = math.floor(
        carrier.slot_index
        * 1e-3
        / (2**carrier.numerology)
        / (channel.sample_period_seconds * channel.batch_samples)
    )
    if (
        matrix.shape[-1]
        < start + math.ceil(carrier.samples_per_slot / channel.batch_samples) + 1
    ):
        raise ValueError(
            "native FIR realization is shorter than the slot/genie interpolation"
        )
    if cfr.device.type == "cuda":
        expected = tdl_frequency_response_for_slot(
            matrix, channel, carrier, slot_index=carrier.slot_index
        )
    else:
        if channel.fir_length != 1 or not torch.equal(
            matrix, matrix[..., :1].expand_as(matrix)
        ):
            raise ValueError(
                "CPU waveform diagnostic requires static zero-delay single-tap FIR"
            )
        expected = (channel.gain * matrix[:, :, 0, 0].transpose(0, 1))[
            :, :, None, None
        ].expand_as(cfr)
    if not torch.equal(cfr, expected):
        raise ValueError("supplied CFR differs from native FIR genie response")


class NativeTrialInputStager:
    """Stage unchanged native Threefry draws into owned stable tensor buffers."""

    def __init__(self, config, *, noise_variance, domain, device="cpu") -> None:
        if not isinstance(config, PuschCaseConfig):
            raise ValueError("native input staging requires typed PUSCH configuration")
        if (
            type(noise_variance) not in (int, float)
            or not math.isfinite(noise_variance)
            or noise_variance <= 0
        ):
            raise ValueError(
                "staged analytic noise variance must be finite and positive"
            )
        if domain not in ("frequency_grid", "time_waveform"):
            raise ValueError("native noise staging domain must be explicit")
        coding = config.coding
        if (
            coding.mcs_table != 1
            or coding.redundancy_version
            or coding.lbrm_enabled
            or coding.nref
            or config.harq.enabled
            or config.harq_ack_bit_length
            or config.csi_part1_bit_length
            or config.csi_part2_bit_length
            or config.transform_precoding
            or config.precoding_enabled
            or config.normalize_power_over_layers
            or config.carrier.tx_antennas != config.allocation.layers
            or config.channel.input_antennas != config.allocation.layers
            or config.dmrs.cdm_groups_without_data != 2
        ):
            raise ValueError(
                "staged native profile is outside declared RV0/data-only scope"
            )
        self.config = config
        self.domain = domain
        self.noise_variance = float(noise_variance)
        self.device, self.device_uuid = _device(device)
        carrier = config.carrier
        noise_shape = (
            (
                carrier.subcarriers,
                carrier.symbols_per_slot,
                config.channel.output_antennas,
            )
            if domain == "frequency_grid"
            else (carrier.samples_per_slot, config.channel.output_antennas)
        )
        self.inputs = {
            "payload": torch.empty(
                coding.transport_block_size, dtype=torch.uint8, device=self.device
            ),
            "noise": torch.empty(
                noise_shape, dtype=torch.complex128, device=self.device
            ),
        }
        self.stream = ThreefryStream(0, device=self.device)
        self.runtime = RuntimeConfig.create(
            device=self.device,
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
            backend="prepared",
        )
        self.source_digest = sampling_source_digest()
        self._contract = self._contract_digest()
        self._layout = tuple(
            (name, self._signature(value)) for name, value in self.inputs.items()
        )

    @staticmethod
    def _signature(tensor):
        if not isinstance(tensor, torch.Tensor):
            raise ValueError("staged input must remain a tensor")
        return (
            tuple(tensor.shape),
            tensor.dtype,
            str(tensor.device),
            tensor.data_ptr(),
        )

    def _contract_digest(self):
        return _digest(
            (
                self.config,
                self.domain,
                self.noise_variance,
                str(self.device),
                self.device_uuid,
            )
        )

    def stage(self, seed):
        """Fill buffers for exactly one trial, retaining its consumed offset.

        Bad source/contracts/addresses fail before reset or new RNG draws.
        Host receipt hashes are outside the future numerical graph body.
        """
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError(
                "native transport seed must be nonnegative signed-64-bit integer"
            )
        if (
            self._contract_digest() != self._contract
            or tuple(
                (name, self._signature(value)) for name, value in self.inputs.items()
            )
            != self._layout
        ):
            raise ValueError("staged source/configuration/input addresses changed")
        with self.runtime.activated(), torch.no_grad():
            self.stream.reset(seed)
            self.inputs["payload"].copy_(
                (self.stream.rand(self.config.coding.transport_block_size) > 0.5).to(
                    torch.uint8
                )
            )
            noise = draw_awgn_standard(self.inputs["noise"], stream=self.stream)
            self.inputs["noise"].copy_(noise * math.sqrt(self.noise_variance / 2.0))
            snapshot = self.stream.snapshot()
        return dict(
            configuration_sha256=_digest(self.config),
            source_digest=self.source_digest,
            domain=self.domain,
            noise_variance=self.noise_variance,
            device_uuid=self.device_uuid,
            payload_sha256=_tensor_hash(self.inputs["payload"]),
            noise_sha256=_tensor_hash(self.inputs["noise"]),
            rng=dict(seed=seed, final_offset=snapshot.logical_offset),
            precision="fp64",
            noise_backend="threefry",
            graph_qualification="not_performed",
            runtime_eligibility="not_granted",
        )


class PreparedNativeTrial:
    """One fixed configuration/channel/SNR, many independently seeded trials.

    Per-trial TDL payload/noise seed stamps are separate from the fixed fading
    matrix. The FIR primitive consumes only fixed physical parameters; it
    never draws payload or noise. Graph replay has no eager/CPU fallback.
    """

    def __init__(
        self,
        config,
        cfr,
        *,
        noise_variance,
        numerical_mode="graph",
        tdl_config=None,
        tdl_matrix=None,
    ) -> None:
        if numerical_mode not in ("eager", "graph"):
            raise ValueError("native numerical mode must be explicit")
        if not isinstance(cfr, torch.Tensor) or cfr.dtype != torch.complex128:
            raise ValueError("prepared native CFR must be complex128")
        if numerical_mode == "graph" and cfr.device.type != "cuda":
            raise ValueError("native graph replay requires CUDA; no CPU fallback")
        self.stager = NativeTrialInputStager(
            config,
            noise_variance=noise_variance,
            domain="frequency_grid" if tdl_config is None else "time_waveform",
            device=cfr.device,
        )
        shape = (
            config.channel.output_antennas,
            config.allocation.layers,
            config.carrier.subcarriers,
            config.carrier.symbols_per_slot,
        )
        if tuple(cfr.shape) != shape or not bool(torch.isfinite(cfr).all()):
            raise ValueError("prepared native CFR layout differs from configuration")
        if (tdl_config is None) != (tdl_matrix is None):
            raise ValueError("prepared FIR config/matrix must be paired")
        if tdl_config is not None:
            _validate_tdl_inputs(
                config=config,
                cfr=cfr,
                channel=tdl_config,
                matrix=tdl_matrix,
                noise_variance=noise_variance,
                trial_seed=tdl_config.rng_seed,
            )
        self.config = config
        self.cfr = cfr.detach().clone()
        self.tdl_config = tdl_config
        self.tdl_matrix = (
            tdl_matrix.detach().clone() if tdl_matrix is not None else None
        )
        self.numerical_mode = numerical_mode
        self.noise_variance = float(noise_variance)
        self._closed = False
        self._configuration_hash = _digest(config)
        self._cfr_hash = _tensor_hash(self.cfr)
        self._channel_hash = _digest(tdl_config)
        self._matrix_hash = (
            _tensor_hash(self.tdl_matrix) if self.tdl_matrix is not None else None
        )
        self.inputs = dict(self.stager.inputs, cfr=self.cfr)
        if self.tdl_matrix is not None:
            self.inputs["matrix"] = self.tdl_matrix
        target = self.stager.device
        with self.stager.runtime.activated(), torch.no_grad():
            zero_payload = torch.zeros(
                config.coding.transport_block_size, dtype=torch.uint8, device=target
            )
            reference_tx = transmit_eager(
                config, zero_payload, device=target, complex_dtype=torch.complex128
            )
            self.dmrs = reference_tx.trace["dmrs_sequence"].detach().clone()
            _, nodes, _, _ = self._derate(
                torch.zeros(
                    config.coding.rate_matched_bits, dtype=torch.float64, device=target
                )
            )
            coding = config.coding
            self.decoder = prepare_ldpc_decoder(
                base_graph=coding.base_graph,
                lifting_set_index=coding.lifting_set_index,
                lifting_size=coding.lifting_size,
                parity_nodes=nodes,
                device=target,
            )
            self.covariance = torch.eye(
                config.channel.output_antennas, dtype=torch.complex128, device=target
            )
            self.variance = torch.tensor(
                self.noise_variance, dtype=torch.float64, device=target
            )
        self.locals = tuple(
            replace(
                config,
                allocation=replace(config.allocation, data_symbols=(symbol,)),
                receiver=replace(config.receiver, irc_enabled=False),
            )
            for symbol in config.allocation.data_symbols
        )
        self.runner = (
            CudaGraphRunner(
                self._numerics, warmup=2, stable_inputs=True, allow_fallback=False
            )
            if numerical_mode == "graph"
            else None
        )
        self._input_layout = self._input_signature()
        self._fixed_numerics = self._fixed_signature()

    @staticmethod
    def _tensor_signature(tensor, *, content=False):
        if not isinstance(tensor, torch.Tensor):
            raise ValueError("prepared numerical state must remain a tensor")
        layout = (
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            str(tensor.device),
            tensor.data_ptr(),
        )
        return (*layout, _tensor_hash(tensor)) if content else layout

    def _input_signature(self):
        # Payload/noise contents intentionally change; their addresses do not.
        return tuple(
            (name, self._tensor_signature(value)) for name, value in self.inputs.items()
        )

    def _fixed_signature(self):
        decoder = self.decoder
        tensors = (
            self.dmrs,
            self.covariance,
            self.variance,
            *decoder.neighbor_indices,
            *decoder.roll_forward,
            *decoder.roll_backward,
        )
        return (
            _digest(
                (
                    self.locals,
                    self.noise_variance,
                    self.numerical_mode,
                    decoder.lifting_size,
                    decoder.check_count,
                )
            ),
            id(self.runner),
            tuple(self._tensor_signature(value, content=True) for value in tensors),
        )

    def _derate(self, descrambled):
        coding = self.config.coding
        return derate_match(
            descrambled,
            blocks=coding.code_blocks,
            modulation_order=coding.modulation_order,
            layers=self.config.allocation.layers,
            base_graph=coding.base_graph,
            block_size=coding.code_block_size,
            filler_bits=coding.filler_bits,
            block_payload_size=coding.code_block_payload_size,
            lifting_size=coding.lifting_size,
            redundancy_version=0,
            nref=0,
            output_length=coding.rate_matched_bits,
        )

    def _demodulate(self, samples):
        from aerial_lls.common.resource_grid import ofdm_demodulate

        carrier = self.config.carrier
        return ofdm_demodulate(
            samples,
            subcarriers=carrier.subcarriers,
            symbols_per_slot=carrier.symbols_per_slot,
            fft_size=carrier.fft_size,
            cp_long=carrier.cp_long,
            cp_short=carrier.cp_short,
            numerology=carrier.numerology,
            slot_index=carrier.slot_index,
        )

    def _numerics(self, inputs):
        config = self.config
        coding = config.coding
        transmit = transmit_eager(
            config,
            inputs["payload"],
            device=self.stager.device,
            prepared_dmrs=self.dmrs,
            complex_dtype=torch.complex128,
        )
        clean = torch.einsum(
            "rtfs,fst->fsr", inputs["cfr"], transmit.resource_grid.to(torch.complex128)
        )
        if self.tdl_config is None:
            received = clean + inputs["noise"]
            waveform_error = torch.zeros((), dtype=torch.float64, device=clean.device)
        else:
            from aerial_lls.channel.tdl import apply_tdl_channel

            propagated = apply_tdl_channel(
                transmit.time_waveform,
                inputs["matrix"],
                self.tdl_config,
                slot_index=config.carrier.slot_index,
                numerology=config.carrier.numerology,
                fast=False,
            )
            clean_grid = self._demodulate(propagated)
            waveform_error = torch.linalg.vector_norm(
                clean_grid - clean
            ) / torch.linalg.vector_norm(clean).clamp_min(
                torch.finfo(torch.float64).tiny
            )
            received = self._demodulate(propagated + inputs["noise"])
        llrs = []
        residuals = []
        for symbol, local in zip(
            config.allocation.data_symbols, self.locals, strict=True
        ):
            _, residual, equalized = equalize_pusch_mmse(
                config=local,
                receive_grid=received,
                channel_estimate=inputs["cfr"][..., symbol - 1],
                covariance=self.covariance,
                noise_variance=self.variance,
            )
            llrs.append(_soft_demap(local, equalized, residual).reshape(-1))
            residuals.append(residual)
        scrambled = torch.cat(llrs)
        if scrambled.numel() != coding.rate_matched_bits:
            raise ValueError("prepared native demapped G differs from frozen coding")
        descrambled = prepare_pusch_performance_decode_input(
            config, scrambled
        ).descrambled_llrs
        derated, _, _, _ = self._derate(descrambled)
        decoded, _ = decode_ldpc(
            derated,
            self.decoder,
            maximum_iterations=8,
            base_graph=coding.base_graph,
            fast=False,
        )
        expected = transmit.trace["code_block_segments"][
            : coding.code_block_payload_size
        ]
        errors = torch.any(
            decoded[: coding.code_block_payload_size] != expected, dim=0
        ).sum()
        data_bits = coding.code_block_payload_size - (
            24 if coding.code_blocks > 1 else 0
        )
        recovered = (
            decoded[:data_bits]
            .transpose(0, 1)
            .reshape(-1)[: coding.transport_block_size]
        )
        return dict(
            decoded=decoded,
            errors=errors,
            transport_errors=torch.any(recovered != inputs["payload"]).to(torch.int64),
            residuals=torch.stack(residuals, dim=-1),
            waveform_error=waveform_error,
        )

    def run(self, seed):
        if self._closed:
            raise RuntimeError("prepared native trial is closed")
        if (
            self._input_signature() != self._input_layout
            or self._fixed_signature() != self._fixed_numerics
        ):
            raise ValueError(
                "prepared native input addresses or fixed numerical state changed"
            )
        if (
            _digest(self.config) != self._configuration_hash
            or _tensor_hash(self.cfr) != self._cfr_hash
            or _digest(self.tdl_config) != self._channel_hash
            or (
                self.tdl_matrix is not None
                and _tensor_hash(self.tdl_matrix) != self._matrix_hash
            )
        ):
            raise ValueError("prepared native configuration/channel parent changed")
        staged = self.stager.stage(seed)
        with self.stager.runtime.activated(), torch.no_grad():
            result = (
                self.runner(self.inputs)
                if self.runner is not None
                else self._numerics(self.inputs)
            )
            allocation = self.config.allocation
            sinr = post_equalizer_rb_sinr(
                result["residuals"],
                first_subcarrier=12 * (allocation.start_prb_one_based - 1),
                rb_count=allocation.rb_size,
                layers=allocation.layers,
                layout="layer_frequency_symbol",
            )
        if (
            self.stager.stream.snapshot().logical_offset
            != staged["rng"]["final_offset"]
        ):
            raise RuntimeError(
                "native numerical replay consumed unstaged scientific RNG"
            )
        graph_stats = (
            dict(self.runner.telemetry.snapshot().counters)
            if self.runner is not None
            else {}
        )
        if self.runner is not None and (
            not self.runner.captured or graph_stats.get("graph_fallback_count", 0)
        ):
            raise RuntimeError("prepared native graph did not execute without fallback")
        channel = (
            replace(self.tdl_config, rng_seed=seed)
            if self.tdl_config is not None
            else None
        )
        coding = self.config.coding
        return dict(
            measurement_path="native_pusch_time_domain_fir_genie"
            if channel is not None
            else "native_pusch_frequency_grid_genie",
            key=_json_key(key_from_pusch(self.config)),
            configuration_sha256=self._configuration_hash,
            cfr_sha256=self._cfr_hash,
            noise_sha256=staged["noise_sha256"],
            payload_sha256=staged["payload_sha256"],
            decoded_sha256=_tensor_hash(result["decoded"]),
            rate_matched_bits=coding.rate_matched_bits,
            noise_variance=self.noise_variance,
            post_eq_rb_sinr_linear=sinr.cpu().tolist(),
            counts=dict(
                trials=coding.code_blocks,
                errors=int(result["errors"].item()),
                transport_trials=1,
                transport_errors=int(result["transport_errors"].item()),
            ),
            rng=staged["rng"],
            precision="fp64",
            noise_backend="threefry",
            decoder_iterations=8,
            device_uuid=self.stager.device_uuid,
            receiver_policy="per-symbol native non-IRC MMSE with analytic covariance",
            time_domain_waveform_validation="native_fir_ofdm_measured"
            if channel is not None
            else "not_performed",
            channel_config_sha256=_digest(channel) if channel is not None else None,
            channel_matrix_sha256=self._matrix_hash,
            clean_waveform_vs_genie_grid_relative_error=float(
                result["waveform_error"].item()
            )
            if channel is not None
            else None,
            execution_mode=self.numerical_mode,
            graph_stats=graph_stats,
            graph_qualification="not_performed",
            runtime_eligibility="not_granted",
        )

    def close(self) -> None:
        if self.runner is not None:
            self.runner.reset()
        self._closed = True


def _json_key(key):
    return _json_value(key)


def measure_known_channel_trial(
    config, cfr, *, noise_variance, trial_seed, tdl_config=None, tdl_matrix=None
):
    """Run one eager trial through the same native numerical implementation."""
    trial = PreparedNativeTrial(
        config,
        cfr,
        noise_variance=noise_variance,
        numerical_mode="eager",
        tdl_config=tdl_config,
        tdl_matrix=tdl_matrix,
    )
    try:
        return trial.run(trial_seed)
    finally:
        trial.close()
