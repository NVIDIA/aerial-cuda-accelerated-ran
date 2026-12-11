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

"""MATLAB-compatible payload helpers for ``round(rand(...))`` streams."""

from __future__ import annotations

from functools import wraps
from typing import Any

_GLOBAL_RNG_STREAM: "MatlabRngStream | None" = None


class MatlabRngStream:
    """Small stateful stream mirroring MATLAB ``rng(seed, generator); rand(...)``."""

    def __init__(self, seed: int, *, generator: str = "twister") -> None:
        self.seed = int(seed)
        self.generator = generator
        self.offset = 0
        self._twister_stream = None
        self._twister_seed = None
        self._twister_offset = 0

    def rand(self, n_values: int) -> Any:
        return self._next_uniforms(n_values)

    def randn(self, n_values: int) -> Any:
        return _normal_from_uniform(self._next_uniforms(n_values))

    def payload_bits(self, n_bits: int) -> Any:
        np = _import_numpy()
        return (self.rand(n_bits) >= 0.5).astype(np.uint8)

    def _next_uniforms(self, n_values: int) -> Any:
        n_values = int(n_values)
        if n_values < 0:
            raise ValueError("n_values must be nonnegative")

        generator = self.generator.lower()
        if generator == "twister":
            values = self._next_twister_uniforms(n_values)
        elif generator == "threefry":
            values = _matlab_threefry_uniforms(self.seed, self.offset, n_values)
        else:
            raise NotImplementedError(
                f"MATLAB RNG generator {self.generator!r} is not implemented"
            )
        self.offset += n_values
        return values

    def _next_twister_uniforms(self, n_values: int) -> Any:
        np = _import_numpy()
        seed = _twister_seed(self.seed)
        # Some translated MATLAB paths reset ``seed`` and ``offset`` directly.
        # Rebuild only for those explicit seeks; ordinary sequential draws keep
        # and advance the native MT19937 state.
        if (
            self._twister_stream is None
            or self._twister_seed != seed
            or self._twister_offset != self.offset
        ):
            self._twister_stream = np.random.RandomState(seed)
            if self.offset:
                self._twister_stream.rand(int(self.offset))
            self._twister_seed = seed
            self._twister_offset = int(self.offset)
        values = self._twister_stream.rand(n_values)
        self._twister_offset += n_values
        return values


def matlab_global_rng() -> MatlabRngStream:
    """Return the process-global stream used by MATLAB's bare ``rand`` calls.

    A fresh MATLAB session starts with the Twister family.  MATLAB's
    ``rng(seed)`` resets the current family, whereas ``rng(seed, family)`` also
    changes the family for later calls.  The runSim orchestration relies on
    that persistent family transition when a Threefry run is followed by
    ``genCfgTemplate``.
    """

    global _GLOBAL_RNG_STREAM
    if _GLOBAL_RNG_STREAM is None:
        _GLOBAL_RNG_STREAM = MatlabRngStream(0, generator="twister")
    return _GLOBAL_RNG_STREAM


def reset_matlab_global_rng(
    seed: int,
    *,
    generator: str | None = None,
) -> MatlabRngStream:
    """Mirror ``rng(seed)`` or ``rng(seed, generator)`` for global paths."""

    global _GLOBAL_RNG_STREAM
    selected = generator or matlab_global_rng().generator
    _GLOBAL_RNG_STREAM = MatlabRngStream(seed, generator=selected)
    return _GLOBAL_RNG_STREAM


def publish_matlab_global_rng(stream: MatlabRngStream) -> MatlabRngStream:
    """Publish the stream that actually completed a translated simulation.

    MATLAB has one process-global RNG.  LLS carries SimCtrl through multiple
    MAC/PHY structures, some of which are copied to reproduce MATLAB value
    semantics.  Publishing the surviving control stream at the simulator
    boundary preserves MATLAB's state for the next top-level generator call.
    """

    global _GLOBAL_RNG_STREAM
    _GLOBAL_RNG_STREAM = stream
    return stream


def clone_matlab_rng_stream(stream: Any) -> Any:
    """Copy a stream by its MATLAB-visible seed, family, and draw position."""

    clone_method = getattr(stream, "clone", None)
    if clone_method is not None:
        return clone_method()
    clone = MatlabRngStream(stream.seed, generator=stream.generator)
    clone.offset = int(stream.offset)
    return clone


def matlab_parfor_client_isolated(function):
    """Keep worker-side RNG activity from advancing MATLAB's client stream."""

    @wraps(function)
    def wrapper(*args, **kwargs):
        client_stream = clone_matlab_rng_stream(matlab_global_rng())
        try:
            return function(*args, **kwargs)
        finally:
            publish_matlab_global_rng(client_stream)

    return wrapper


def matlab_payload_bits(seed: int, n_bits: int, *, generator: str = "twister") -> Any:
    np = _import_numpy()
    values = matlab_rand(seed, n_bits, generator=generator)
    return (values >= 0.5).astype(np.uint8)


def matlab_threefry_payload_bits(
    seed: int,
    n_bits: int,
    *,
    control: Any | None = None,
) -> list[int]:
    """Generate a translated DL payload with MATLAB's explicit RNG reset.

    The DL MAC-to-PHY builders execute ``rng(seed, 'threefry')`` before every
    generated payload.  When a simulation control object is supplied, retain
    the reset stream on that object and publish its final position so later
    channel/noise draws observe the same process-global state as MATLAB.
    """

    if control is None:
        return (
            matlab_payload_bits(seed, n_bits, generator="threefry").astype(int).tolist()
        )
    stream = getattr(control, "matlabRngStream", None)
    if stream is None:
        stream = MatlabRngStream(seed, generator="threefry")
        control.matlabRngStream = stream
    else:
        stream.seed = int(seed)
        stream.generator = "threefry"
        stream.offset = 0
    publish_matlab_global_rng(stream)
    return stream.payload_bits(n_bits).astype(int).tolist()


def matlab_rand(seed: int, n_values: int, *, generator: str = "twister") -> Any:
    generator = generator.lower()
    if generator == "twister":
        np = _import_numpy()
        # MATLAB's twister stream uses the original MT19937 default seed for rng(0).
        return np.random.RandomState(_twister_seed(seed)).rand(int(n_values))
    if generator != "threefry":
        raise NotImplementedError(
            f"MATLAB RNG generator {generator!r} is not implemented"
        )

    np = _import_numpy()
    raw = _matlab_threefry_raw(seed, n_values)
    return (raw >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def matlab_randn(seed: int, n_values: int, *, generator: str = "twister") -> Any:
    values = matlab_rand(seed, n_values, generator=generator)
    return _normal_from_uniform(values)


def _normal_from_uniform(values: Any) -> Any:
    """Vectorized Wichura AS241 inverse normal transform.

    This is the same rational approximation used by
    ``statistics.NormalDist.inv_cdf``.  Keeping the operation order identical
    preserves the MATLAB-compatible stream while avoiding one Python call per
    noise sample.
    """

    np = _import_numpy()
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return np.empty(values.shape, dtype=np.float64)
    if np.any((values <= 0.0) | (values >= 1.0)):
        raise ValueError("normal probabilities must be in the range 0.0 < p < 1.0")

    result = np.empty_like(values)
    q = values - 0.5
    central = np.abs(q) <= 0.425

    def horner(argument, coefficients):
        polynomial = np.full_like(argument, coefficients[0])
        for coefficient in coefficients[1:]:
            polynomial = polynomial * argument + coefficient
        return polynomial

    q_central = q[central]
    r = 0.180625 - q_central * q_central
    numerator = (
        horner(
            r,
            (
                2.5090809287301226727e3,
                3.3430575583588128105e4,
                6.7265770927008700853e4,
                4.5921953931549871457e4,
                1.3731693765509461125e4,
                1.9715909503065514427e3,
                1.3314166789178437745e2,
                3.3871328727963666080,
            ),
        )
        * q_central
    )
    denominator = horner(
        r,
        (
            5.2264952788528545610e3,
            2.8729085735721942674e4,
            3.9307895800092710610e4,
            2.1213794301586595867e4,
            5.3941960214247511077e3,
            6.8718700749205790830e2,
            4.2313330701600911252e1,
            1.0,
        ),
    )
    result[central] = numerator / denominator

    tail = ~central
    q_tail = q[tail]
    p_tail = values[tail]
    r = np.where(q_tail <= 0.0, p_tail, 1.0 - p_tail)
    r = np.sqrt(-np.log(r))
    near = r <= 5.0
    tail_result = np.empty_like(r)

    r_near = r[near] - 1.6
    numerator = horner(
        r_near,
        (
            7.74545014278341407640e-4,
            2.27238449892691845833e-2,
            2.41780725177450611770e-1,
            1.27045825245236838258,
            3.64784832476320460504,
            5.76949722146069140550,
            4.63033784615654529590,
            1.42343711074968357734,
        ),
    )
    denominator = horner(
        r_near,
        (
            1.05075007164441684324e-9,
            5.47593808499534494600e-4,
            1.51986665636164571966e-2,
            1.48103976427480074590e-1,
            6.89767334985100004550e-1,
            1.67638483018380384940,
            2.05319162663775882187,
            1.0,
        ),
    )
    tail_result[near] = numerator / denominator

    r_far = r[~near] - 5.0
    numerator = horner(
        r_far,
        (
            2.01033439929228813265e-7,
            2.71155556874348757815e-5,
            1.24266094738807843860e-3,
            2.65321895265761230930e-2,
            2.96560571828504891230e-1,
            1.78482653991729133580,
            5.46378491116411436990,
            6.65790464350110377720,
        ),
    )
    denominator = horner(
        r_far,
        (
            2.04426310338993978564e-15,
            1.42151175831644588870e-7,
            1.84631831751005468180e-5,
            7.86869131145613259100e-4,
            1.48753612908506148525e-2,
            1.36929880922735805310e-1,
            5.99832206555887937690e-1,
            1.0,
        ),
    )
    tail_result[~near] = numerator / denominator
    tail_result[q_tail < 0.0] *= -1.0
    result[tail] = tail_result
    return result


def _twister_seed(seed: int) -> int:
    return 5489 if int(seed) == 0 else int(seed)


def _matlab_threefry_raw(seed: int, n_values: int) -> Any:
    return _matlab_threefry_raw_range(seed, 0, n_values)


def _matlab_threefry_uniforms(seed: int, offset: int, n_values: int) -> Any:
    np = _import_numpy()
    raw = _matlab_threefry_raw_range(seed, offset, n_values)
    return (raw >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def _matlab_threefry_raw_range(seed: int, offset: int, n_values: int) -> Any:
    np = _import_numpy()
    try:
        from randomgen import ThreeFry  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install randomgen to generate MATLAB-compatible ThreeFry streams"
        ) from exc

    seed = int(seed)
    offset = int(offset)
    n_values = int(n_values)
    if offset < 0 or n_values < 0:
        raise ValueError("offset and n_values must be nonnegative")
    if n_values == 0:
        return np.empty(0, dtype=np.uint64)

    block_offset, value_offset = divmod(offset, 4)
    n_blocks = (value_offset + n_values + 3) // 4
    base_counter = np.array(
        [
            seed + ((seed + 1) << 32),
            seed + 2 + ((seed + 3) << 32),
            seed + 4 + ((seed + 5) << 32),
            seed + 6 + ((seed + 7) << 32),
        ],
        dtype=np.uint64,
    )
    base_counter[0] = np.uint64(int(base_counter[0]) - 1 + block_offset)
    bitgen = ThreeFry(seed=0)
    state = bitgen.state
    state["state"]["key"] = np.zeros(4, dtype=np.uint64)
    state["state"]["counter"] = base_counter
    state["buffer"] = np.zeros(4, dtype=np.uint64)
    state["buffer_pos"] = 4
    state["has_uint32"] = 0
    state["uinteger"] = 0
    bitgen.state = state
    out = bitgen.random_raw(n_blocks * 4)
    return out[value_offset : value_offset + n_values]


def _import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install numpy to generate MATLAB-compatible payloads"
        ) from exc
    return np
