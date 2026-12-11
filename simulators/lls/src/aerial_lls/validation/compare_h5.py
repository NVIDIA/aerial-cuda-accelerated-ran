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

"""Compare MATLAB and LLS H5 TVs using relative-RMS numeric tolerance."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CompareStats:
    datasets: int = 0
    exact: int = 0
    tolerant: int = 0
    semantic: int = 0
    failures: int = 0


@dataclass
class CompareIssue:
    path: str
    reason: str


@dataclass
class CompareOptions:
    rms_rtol: float = 1e-4
    zero_ref_atol: float = 0.0
    absolute_rms_tolerances: tuple[tuple[str, float], ...] = (
        (".rsrpdB", 1e-4),
        (".rsrpdB_ehq", 1e-4),
        ("re:reference_taEst\\d+", 1e-8),
        ("re:reference_taEstMicroSec(?:\\d+|PerUe)", 1e-6),
        ("re:reference_taEstSec\\d+", 1e-12),
        ("re:PDU\\d+\\.toEstMicroSec", 1e-6),
        # Near-zero CFO estimates can have a large relative error even when
        # the absolute MATLAB/LLS residual is only a few microhertz.
        ("re:reference_cfoAngle\\d*", 1e-9),
        ("re:reference_cfoEstHz(?:\\d+|PerUe)", 1e-5),
        ("re:PDU\\d+\\.cfoEstHz", 1e-5),
        ("re:reference_rsrpdB(?:_ehq)?", 1e-7),
        # PUCCH F2/F3/F4 RSRP is accumulated in a different order by MATLAB
        # and NumPy before both sides serialize the buffer as single. Keep
        # this exception field-specific and bounded by RMS absolute error.
        ("pucchF234_refRsrpBuffer", 2e-5),
    )
    # Derived FP16 buffers are judged through their companion floating source:
    # both files must contain valid source projections and the sources must
    # satisfy the normal relative-RMS contract.  This narrowly handles
    # MATLAB/HDF5's known power-boundary serialization artifact without
    # relaxing unrelated FP16 datasets.
    fp16_projection_pairs: tuple[tuple[str, str], ...] = (
        ("X_ULPIA_input_fp16", "X_ULPIA_input"),
    )
    matlab_hdf5_fp16_datasets: tuple[str, ...] = ()
    adjacent_fp16_dataset_patterns: tuple[str, ...] = ()
    numerically_real_complex_patterns: tuple[str, ...] = ()
    numeric_integer_tolerances: tuple[tuple[str, float], ...] = ()
    integer_absolute_tolerances: tuple[tuple[str, int], ...] = ()
    allow_failed_decode_output_variance: bool = False
    allow_rkhs_basis_equivalence: bool = False
    allow_srs_hest_projection_equivalence: bool = False
    allow_bfw_compression_projection_equivalence: bool = False
    strict_dtype: bool = False
    ignore_extra: bool = False
    max_issues: int = 25


def _compare_h5_dataset_with_projections(
    options, stats, ref_h5, path, cand_h5, np, ref_paths, cand_paths, issues
) -> None:
    """Compare one shared HDF5 dataset using the existing ordered projection and tolerance rules."""
    stats.datasets += 1
    ref_dtype, cand_dtype = ref_h5[path].dtype, cand_h5[path].dtype
    if options.strict_dtype and not _storage_dtypes_match(ref_dtype, cand_dtype):
        _fail(
            stats,
            issues,
            options,
            path,
            f"dtype mismatch {ref_dtype} != {cand_dtype}",
        )
        return
    ref_data = ref_h5[path][()]
    cand_data = cand_h5[path][()]
    if _h5_decoder_evidence_invalid(
        options, np, ref_h5, cand_h5, path, ref_data, cand_data, stats, issues
    ):
        return
    if _h5_failed_decode_aggregate_variance_allowed(
        options=options,
        np=np,
        ref_h5=ref_h5,
        cand_h5=cand_h5,
        path=path,
        ref_data=ref_data,
        cand_data=cand_data,
    ):
        stats.semantic += 1
        return
    if _h5_failed_decode_output_variance_allowed(
        options=options,
        np=np,
        ref_h5=ref_h5,
        cand_h5=cand_h5,
        path=path,
        ref_data=ref_data,
        cand_data=cand_data,
    ):
        stats.semantic += 1
        return
    source_path = next(
        (
            source
            for (fp16_path, source) in options.fp16_projection_pairs
            if path == fp16_path
        ),
        None,
    )
    if _h5_fp16_source_projection_matches(
        source_path=source_path,
        ref_paths=ref_paths,
        cand_paths=cand_paths,
        np=np,
        ref_h5=ref_h5,
        cand_h5=cand_h5,
        path=path,
        options=options,
    ):
        stats.tolerant += 1
        return
    if _h5_fp16_projection_without_source_matches(
        source_path=source_path,
        ref_paths=ref_paths,
        cand_paths=cand_paths,
        np=np,
        ref_data=ref_data,
        cand_data=cand_data,
    ):
        stats.semantic += 1
        return
    if _h5_semantic_projection_matches(
        options, np, ref_h5, cand_h5, path, ref_data, cand_data
    ):
        stats.semantic += 1
        return
    if _fixed_point_compressed_equivalent(
        np=np,
        ref_h5=ref_h5,
        cand_h5=cand_h5,
        path=path,
        reference=ref_data,
        candidate=cand_data,
        rms_rtol=options.rms_rtol,
    ):
        stats.tolerant += 1
        return
    if _bfp_compressed_equivalent(
        np=np,
        ref_h5=ref_h5,
        cand_h5=cand_h5,
        path=path,
        reference=ref_data,
        candidate=cand_data,
        rms_rtol=options.rms_rtol,
    ):
        stats.tolerant += 1
        return
    _compare_dataset(
        np=np,
        ref_data=ref_data,
        cand_data=cand_data,
        path=path,
        stats=stats,
        issues=issues,
        options=options,
    )


def _h5_semantic_projection_matches(
    options: CompareOptions,
    np: Any,
    ref_h5: Any,
    cand_h5: Any,
    path: str,
    ref_data: Any,
    cand_data: Any,
) -> bool:
    """Try the configured semantic projections in their accepted comparison order."""
    if options.allow_rkhs_basis_equivalence and _rkhs_basis_equivalent(
        np=np, path=path, reference=ref_data, candidate=cand_data
    ):
        return True
    if (
        options.allow_srs_hest_projection_equivalence
        and _srs_hest_projection_equivalent(
            np=np,
            ref_h5=ref_h5,
            cand_h5=cand_h5,
            path=path,
            reference=ref_data,
            candidate=cand_data,
            rms_rtol=options.rms_rtol,
        )
    ):
        return True
    if (
        options.allow_bfw_compression_projection_equivalence
        and _bfw_compression_projection_equivalent(
            np=np,
            ref_h5=ref_h5,
            cand_h5=cand_h5,
            path=path,
            reference=ref_data,
            candidate=cand_data,
            rms_rtol=options.rms_rtol,
        )
    ):
        return True
    if _h5_matlab_fp16_matches(options, np, ref_data, cand_data, path):
        return True
    if any(
        (
            re.fullmatch(pattern, path)
            for pattern in options.adjacent_fp16_dataset_patterns
        )
    ) and _adjacent_fp16_stored_equivalent(np, ref_data, cand_data):
        return True
    if any(
        (
            re.fullmatch(pattern, path)
            for pattern in options.numerically_real_complex_patterns
        )
    ) and _numerically_real_complex_equivalent(
        np=np, reference=ref_data, candidate=cand_data, rms_rtol=options.rms_rtol
    ):
        return True
    return False


def _h5_matlab_fp16_matches(
    options: CompareOptions,
    np: Any,
    reference: Any,
    candidate: Any,
    path: str,
) -> bool:
    """Apply the existing stored-FP16 projection only to configured datasets."""
    return (
        path in options.matlab_hdf5_fp16_datasets
        and _matlab_hdf5_fp16_stored_equivalent(np, reference, candidate)
    )


def _compare_h5_integer_absolute_tolerance(
    np, ref_arr, cand_arr, stats, issues, options, path, integer_atol
) -> None:
    """Compare integer arrays with the selected absolute tolerance and exact-first accounting."""
    if _array_equal(np, ref_arr, cand_arr):
        stats.exact += 1
        return
    differences = np.abs(
        cand_arr.astype(object, copy=False) - ref_arr.astype(object, copy=False)
    )
    max_abs = max((int(value) for value in differences.reshape(-1)), default=0)
    if max_abs <= integer_atol:
        stats.tolerant += 1
    else:
        _fail(
            stats=stats,
            issues=issues,
            options=options,
            path=path,
            reason=f"integer mismatch max_abs={max_abs} atol={integer_atol}",
        )


def _numeric_absolute_rms_tolerance(options, path):
    """Select the existing path-specific absolute RMS tolerance in authored order."""
    absolute_rms_atol = next(
        (
            tolerance
            for (pattern, tolerance) in options.absolute_rms_tolerances
            if (
                re.fullmatch(pattern[3:], path)
                if pattern.startswith("re:")
                else path.endswith(pattern)
            )
        ),
        None,
    )
    return absolute_rms_atol


def _project_h5_bfw_compression(np, source, packed, scale):
    """Project stored beam weights with the existing compression width, scale and layout rules."""
    if scale is None:
        return None
    source = np.asarray(source)
    packed = np.asarray(packed)
    if source.ndim == 3:
        internal = np.transpose(source, (2, 1, 0))
    elif source.ndim == 2:
        internal = np.transpose(source, (1, 0))[:, :, None]
    else:
        return None
    (n_rx, n_layers, n_prg) = internal.shape
    batch_size = packed.shape[-1]
    numerator = (batch_size - 1) * 8
    if numerator % (2 * n_rx):
        return None
    width = numerator // (2 * n_rx)
    from aerial_lls.fronthaul.compression import bfw_bfp_compress

    projected = bfw_bfp_compress(
        beam_weights=internal,
        width=width,
        beta=scale,
        receive_antennas=n_rx,
        layers=n_layers,
        prg_count=n_prg,
    )
    projected = (
        projected[:, :, 0]
        if projected.ndim == 3 and projected.shape[-1] == 1
        else projected
    )
    return np.transpose(projected, tuple(reversed(range(projected.ndim))))


def _compare_h5_compound_fields(
    ref_arr, cand_arr, np, path, stats, issues, options
) -> None:
    """Compare complex compounds or recursively compare named fields with the existing issue order."""
    if _is_complex_compound(ref_arr.dtype) and _is_complex_compound(cand_arr.dtype):
        _compare_numeric(
            np=np,
            ref_arr=_compound_to_complex(ref_arr),
            cand_arr=_compound_to_complex(cand_arr),
            path=path,
            stats=stats,
            issues=issues,
            options=options,
        )
        return
    ref_fields = set(ref_arr.dtype.fields or {})
    cand_fields = set(cand_arr.dtype.fields or {})
    for field in sorted(ref_fields - cand_fields):
        _fail(
            stats=stats,
            issues=issues,
            options=options,
            path=f"{path}.{field}",
            reason="missing compound field in candidate",
        )
    for field in sorted(cand_fields - ref_fields):
        _fail(
            stats=stats,
            issues=issues,
            options=options,
            path=f"{path}.{field}",
            reason="extra compound field in candidate",
        )
    for field in sorted(ref_fields & cand_fields):
        _compare_array(
            np=np,
            ref_arr=ref_arr[field],
            cand_arr=cand_arr[field],
            path=f"{path}.{field}",
            stats=stats,
            issues=issues,
            options=options,
        )


def _numeric_rms_acceptance(
    np: Any,
    options: CompareOptions,
    ref_rms: float,
    rms_abs: float,
    rms_rtol: float,
    absolute_rms_atol: float | None,
) -> tuple[float, bool]:
    if ref_rms > np.finfo(np.float64).tiny:
        rms_rel = rms_abs / ref_rms
        passed = (
            rms_rel < rms_rtol
            or rms_abs <= options.zero_ref_atol
            or (absolute_rms_atol is not None and rms_abs <= absolute_rms_atol)
        )
    else:
        rms_rel = 0.0 if rms_abs == 0.0 else float("inf")
        passed = rms_abs <= options.zero_ref_atol or (
            absolute_rms_atol is not None and rms_abs <= absolute_rms_atol
        )
    return rms_rel, passed


def _h5_fp16_source_projection_matches(
    source_path, ref_paths, cand_paths, np, ref_h5, cand_h5, path, options
) -> bool:
    """Check source presence and the existing source-backed FP16 projection contract."""
    return (
        source_path is not None
        and source_path in ref_paths
        and (source_path in cand_paths)
        and _fp16_projection_equivalent(
            np=np,
            ref_source=ref_h5[source_path][()],
            cand_source=cand_h5[source_path][()],
            ref_fp16=ref_h5[path][()],
            cand_fp16=cand_h5[path][()],
            rms_rtol=options.rms_rtol,
        )
    )


def _h5_fp16_projection_without_source_matches(
    source_path, ref_paths, cand_paths, np, ref_data, cand_data
) -> bool:
    """Check absent sources and the existing configured source-less FP16 projection contract."""
    return (
        source_path is not None
        and source_path not in ref_paths
        and (source_path not in cand_paths)
        and _source_less_fp16_projection_equivalent(np, ref_data, cand_data)
    )


def _failed_decode_codeblock_slice_lengths(
    np, ref_h5, cand_h5, ref_err
) -> list[int] | None:
    """Resolve matching per-PDU codeblock lengths, or signal the original invalid-layout rejection."""
    lengths = []
    for index in range(ref_err.size):
        dataset = f"reference_TbCbs_est{index}"
        if dataset not in ref_h5 or dataset not in cand_h5:
            return None
        ref_size = np.asarray(ref_h5[dataset][()]).size
        cand_size = np.asarray(cand_h5[dataset][()]).size
        if ref_size != cand_size:
            return None
        lengths.append(ref_size)
    return lengths


def _failed_decode_transport_slice_lengths(
    np, ref_h5, cand_h5, path
) -> list[int] | None:
    """Resolve matching padded transport payload lengths, or signal the original invalid-layout rejection."""
    ref_bytes = _tb_byte_lengths(np, ref_h5)
    cand_bytes = _tb_byte_lengths(np, cand_h5)
    if (
        ref_bytes is None
        or cand_bytes is None
        or not _valid_transport_byte_lengths(np, ref_bytes)
        or not _valid_transport_byte_lengths(np, cand_bytes)
        or (not np.array_equal(ref_bytes, cand_bytes))
    ):
        return None
    if path == "tb_payload":
        lengths = [(int(n_bytes) + 3) // 4 * 4 for n_bytes in ref_bytes]
    else:
        lengths = []
        for n_bytes in ref_bytes:
            n_bits = int(n_bytes) * 8
            crc_bits = 24 if n_bits > 3824 else 16
            lengths.append((n_bits + crc_bits + 31) // 32 * 4)
    return lengths


def _h5_failed_decode_aggregate_variance_allowed(
    options, np, ref_h5, cand_h5, path, ref_data, cand_data
) -> bool:
    """Check the existing aggregate failed-decode variance allowance and exact-value exclusion."""
    return (
        options.allow_failed_decode_output_variance
        and _failed_decode_aggregate_equivalent(
            np=np,
            ref_h5=ref_h5,
            cand_h5=cand_h5,
            path=path,
            reference=ref_data,
            candidate=cand_data,
        )
        and (
            not (
                np.asarray(ref_data).shape == np.asarray(cand_data).shape
                and _array_equal(np, np.asarray(ref_data), np.asarray(cand_data))
            )
        )
    )


def _h5_failed_decode_output_variance_allowed(
    options, np, ref_h5, cand_h5, path, ref_data, cand_data
) -> bool:
    """Check the existing per-output failed-decode variance allowance and exact-value exclusion."""
    return (
        options.allow_failed_decode_output_variance
        and _failed_decode_output_on_both_sides(
            np=np, ref_h5=ref_h5, cand_h5=cand_h5, path=path
        )
        and (
            not (
                np.asarray(ref_data).shape == np.asarray(cand_data).shape
                and _array_equal(np, np.asarray(ref_data), np.asarray(cand_data))
            )
        )
    )


def compare_h5_files(
    reference: str | Path, candidate: str | Path, options: CompareOptions | None = None
) -> tuple[CompareStats, list[CompareIssue]]:
    h5py, np = _import_dependencies()
    options = options or CompareOptions()
    stats = CompareStats()
    issues: list[CompareIssue] = []

    with h5py.File(reference, "r") as ref_h5, h5py.File(candidate, "r") as cand_h5:
        ref_paths = _dataset_paths(ref_h5)
        cand_paths = _dataset_paths(cand_h5)

        for path in sorted(ref_paths - cand_paths):
            _add_issue(
                issues=issues, options=options, path=path, reason="missing in candidate"
            )
            stats.failures += 1
        if not options.ignore_extra:
            for path in sorted(cand_paths - ref_paths):
                _add_issue(
                    issues=issues,
                    options=options,
                    path=path,
                    reason="extra in candidate",
                )
                stats.failures += 1

        for path in sorted(ref_paths & cand_paths):
            _compare_h5_dataset_with_projections(
                options=options,
                stats=stats,
                ref_h5=ref_h5,
                path=path,
                cand_h5=cand_h5,
                np=np,
                ref_paths=ref_paths,
                cand_paths=cand_paths,
                issues=issues,
            )

    return stats, issues


def _h5_decoder_evidence_invalid(
    options, np, ref_h5, cand_h5, path, ref_data, cand_data, stats, issues
) -> bool:
    """Check exemption metadata and decoder storage before comparing values."""
    return _h5_decoder_metadata_invalid(
        options, np, ref_h5, cand_h5, path, stats, issues
    ) or _h5_decoder_layout_invalid(
        options, np, ref_h5, cand_h5, path, ref_data, cand_data, stats, issues
    )


def _h5_decoder_layout_invalid(
    options, np, ref_h5, cand_h5, path, ref_data, cand_data, stats, issues
) -> bool:
    """Reject malformed decoder storage before applying failed-value allowances."""
    failed_output = (
        options.allow_failed_decode_output_variance
        and _failed_decode_output_on_both_sides(np, ref_h5, cand_h5, path)
    )
    return (
        options.allow_failed_decode_output_variance
        and (failed_output or path in {"reference_TbCbs_est", "tb_data", "tb_payload"})
        and not _decoder_layout_matches(
            np, ref_data, cand_data, path, stats, issues, options
        )
    )


def _valid_crc_status_values(np: Any, values: Any) -> bool:
    """CRC_decode and TV writers encode pass/fail as numeric zero/one."""
    values = np.asarray(values)
    return bool(
        values.size
        and values.dtype.kind in "biuf"
        and np.all((values == 0) | (values == 1))
    )


def _decoder_metadata_error(np: Any, h5_file: Any, path: str) -> str | None:
    """Describe malformed evidence without granting any failed-value allowance."""
    if not hasattr(h5_file[path], "shape"):
        kind = "transport" if path == "tb_pars" else "CRC"
        return f"invalid {kind} metadata: expected an HDF5 dataset"
    if path == "tbErr" or re.fullmatch(r"tb\d+_tbErr", path):
        if not _valid_crc_status_values(np, h5_file[path][()]):
            return "invalid CRC metadata: expected nonempty numeric zero/one statuses"
    elif re.fullmatch(r"PDU\d+", path):
        values = np.asarray(h5_file[path][()])
        if values.dtype.fields and "tbErr" in values.dtype.fields:
            if not _valid_crc_status_values(np, values["tbErr"]):
                return (
                    "invalid CRC metadata: expected nonempty numeric zero/one statuses"
                )
    elif path == "tb_pars" and "tbErr" in h5_file:
        return _transport_metadata_error(np, h5_file)
    return None


def _transport_metadata_error(np: Any, h5_file: Any) -> str | None:
    """Validate transport partitions before constructing failed-PDU masks."""
    lengths = _tb_byte_lengths(np, h5_file)
    if lengths is None:
        return "invalid transport metadata: missing nTbByte field"
    if not _valid_transport_byte_lengths(np, lengths):
        return "invalid transport metadata: expected nonnegative integer byte lengths"
    if not hasattr(h5_file["tbErr"], "shape"):
        return "invalid CRC metadata: expected an HDF5 dataset"
    if lengths.size != _tb_error_vector(np, h5_file).size:
        return "invalid transport metadata: transport/CRC counts differ"
    return _transport_aggregate_size_error(np, h5_file)


def _transport_aggregate_size_error(np: Any, h5_file: Any) -> str | None:
    """Check coverage before whole-buffer exemptions for all-failed transports."""
    # UCI-only PDUs report a successful CRC and may omit transport storage.
    # Mixed success/failure buffers retain the existing slice-mask admission.
    if not _all_tb_failed(np, h5_file):
        return None
    for path in ("tb_payload", "tb_data"):
        if path not in h5_file:
            continue
        if not hasattr(h5_file[path], "shape"):
            return f"invalid transport metadata: {path} must be an HDF5 dataset"
        lengths = _failed_decode_transport_slice_lengths(np, h5_file, h5_file, path)
        if lengths is not None and sum(lengths) != h5_file[path].size:
            return f"invalid transport metadata: padded lengths do not cover {path}"
    return None


def _valid_transport_byte_lengths(np: Any, lengths: Any) -> bool:
    """Permit numeric integral lengths, including zero for an empty transport."""
    return bool(
        lengths.size
        and lengths.dtype.kind in "biuf"
        and np.all(np.isfinite(lengths))
        and np.all(lengths >= 0)
        and np.all(lengths == np.floor(lengths))
    )


def _h5_decoder_metadata_invalid(
    options, np, ref_h5, cand_h5, path, stats, issues
) -> bool:
    """Reject malformed CRC exemption evidence even when both files agree."""
    if not options.allow_failed_decode_output_variance:
        return False
    invalid = False
    for side, h5_file in (("reference", ref_h5), ("candidate", cand_h5)):
        for metadata_path in _decoder_evidence_paths(path):
            if metadata_path not in h5_file:
                continue
            reason = _decoder_metadata_error(np, h5_file, metadata_path)
            if reason is not None:
                _fail(
                    stats,
                    issues,
                    options,
                    path,
                    f"{side} {metadata_path}: {reason}",
                )
                invalid = True
    return invalid


def _decoder_evidence_paths(path: str) -> tuple[str, ...]:
    """Identify metadata to validate before granting a payload allowance."""
    if path in {"reference_TbCbs_est", "tb_data", "tb_payload"}:
        return "tbErr", "tb_pars"
    if re.fullmatch(r"reference_TbCbs_est\d+", path):
        return ("tbErr",)
    if re.fullmatch(r"PDU\d+_payload", path):
        return (path.removesuffix("_payload"),)
    if re.fullmatch(r"tb\d+_payload", path):
        return (path.removesuffix("_payload") + "_tbErr",)
    return (path,)


def _decoder_layout_matches(
    np: Any,
    reference: Any,
    candidate: Any,
    path: str,
    stats: CompareStats,
    issues: list[CompareIssue],
    options: CompareOptions,
) -> bool:
    """Check decoder-buffer storage before any failed-value exemption."""
    ref, cand = np.asarray(reference), np.asarray(candidate)
    if ref.shape != cand.shape:
        _fail(
            stats, issues, options, path, f"shape mismatch {ref.shape} != {cand.shape}"
        )
        return False
    if options.strict_dtype and not _storage_dtypes_match(ref.dtype, cand.dtype):
        _fail(
            stats, issues, options, path, f"dtype mismatch {ref.dtype} != {cand.dtype}"
        )
        return False
    ref_fields, cand_fields = set(ref.dtype.fields or {}), set(cand.dtype.fields or {})
    if ref_fields != cand_fields:
        _fail(stats, issues, options, path, "compound decoder field layout differs")
        return False
    if ref_fields:
        return all(
            _decoder_layout_matches(
                np, ref[field], cand[field], f"{path}.{field}", stats, issues, options
            )
            for field in sorted(ref_fields)
        )
    if ref.dtype.kind not in "biufc" or cand.dtype.kind not in "biufc":
        _fail(stats, issues, options, path, "decoder payload requires numeric storage")
        return False
    return True


def _storage_dtypes_match(reference: Any, candidate: Any) -> bool:
    """Match storage types exactly, pairing compound members by name, not offset."""
    if reference.metadata != candidate.metadata:
        return False
    if reference.subdtype is not None or candidate.subdtype is not None:
        if reference.subdtype is None or candidate.subdtype is None:
            return False
        ref_base, ref_shape = reference.subdtype
        cand_base, cand_shape = candidate.subdtype
        return ref_shape == cand_shape and _storage_dtypes_match(ref_base, cand_base)
    ref_fields, cand_fields = reference.fields, candidate.fields
    if ref_fields is None or cand_fields is None:
        return reference == candidate
    return ref_fields.keys() == cand_fields.keys() and all(
        _storage_dtypes_match(ref_fields[name][0], cand_fields[name][0])
        for name in ref_fields
    )


def _failed_decode_output_on_both_sides(
    np: Any, ref_h5: Any, cand_h5: Any, path: str
) -> bool:
    """Identify hard decoder outputs that have no payload contract after CRC failure."""
    ue_cuphy_match = re.fullmatch(r"tb(\d+)_payload", path)
    if ue_cuphy_match:
        error_path = f"tb{ue_cuphy_match.group(1)}_tbErr"
        return _scalar_dataset_failed(
            np, ref_h5, error_path
        ) and _scalar_dataset_failed(np, cand_h5, error_path)

    fapi_match = re.fullmatch(r"PDU(\d+)_payload", path)
    if fapi_match:
        pdu_path = f"PDU{fapi_match.group(1)}"
        return _compound_tb_failed(np, ref_h5, pdu_path) and _compound_tb_failed(
            np, cand_h5, pdu_path
        )

    indexed_match = re.fullmatch(r"reference_TbCbs_est(\d+)", path)
    if indexed_match:
        index = int(indexed_match.group(1))
        return _tb_failed_at(np, ref_h5, index) and _tb_failed_at(np, cand_h5, index)

    if path in {"reference_TbCbs_est", "tb_data", "tb_payload"}:
        return _all_tb_failed(np, ref_h5) and _all_tb_failed(np, cand_h5)
    return False


def _scalar_dataset_failed(np: Any, h5_file: Any, path: str) -> bool:
    if path not in h5_file:
        return False
    values = np.asarray(h5_file[path][()]).reshape(-1)
    return _valid_crc_status_values(np, values) and bool(np.all(values == 1))


def _failed_decode_aggregate_equivalent(
    np: Any, ref_h5: Any, cand_h5: Any, path: str, reference: Any, candidate: Any
) -> bool:
    """Compare aggregate decoder buffers while masking only failed-PDU slices."""
    if path not in {"reference_TbCbs_est", "tb_data", "tb_payload"}:
        return False
    ref = np.asarray(reference)
    cand = np.asarray(candidate)
    if ref.shape != cand.shape:
        return False
    ref_err = _tb_error_vector(np, ref_h5)
    cand_err = _tb_error_vector(np, cand_h5)
    if (
        ref_err.shape != cand_err.shape
        or not _valid_crc_status_values(np, ref_err)
        or not _valid_crc_status_values(np, cand_err)
    ):
        return False
    failed_both = (ref_err != 0) & (cand_err != 0)
    if not np.any(failed_both):
        return False
    if path == "reference_TbCbs_est":
        lengths = _failed_decode_codeblock_slice_lengths(
            np=np, ref_h5=ref_h5, cand_h5=cand_h5, ref_err=ref_err
        )
    else:
        lengths = _failed_decode_transport_slice_lengths(
            np=np, ref_h5=ref_h5, cand_h5=cand_h5, path=path
        )
    if lengths is None:
        return False
    if len(lengths) != ref_err.size or sum(lengths) != ref.size:
        return False
    mask = np.zeros(ref.size, dtype=bool)
    offset = 0
    for index, length in enumerate(lengths):
        if failed_both[index]:
            mask[offset : offset + length] = True
        offset += length
    return _array_equal(np, ref.reshape(-1)[~mask], cand.reshape(-1)[~mask])


def _tb_error_vector(np: Any, h5_file: Any) -> Any:
    if "tbErr" not in h5_file:
        return np.asarray([], dtype=np.uint8)
    return np.asarray(h5_file["tbErr"][()]).reshape(-1)


def _tb_byte_lengths(np: Any, h5_file: Any) -> Any | None:
    if "tb_pars" not in h5_file:
        return None
    values = np.asarray(h5_file["tb_pars"][()])
    if values.dtype.fields is None or "nTbByte" not in values.dtype.fields:
        return None
    return np.asarray(values["nTbByte"]).reshape(-1)


def _compound_tb_failed(np: Any, h5_file: Any, path: str) -> bool:
    if path not in h5_file:
        return False
    values = np.asarray(h5_file[path][()])
    return (
        values.dtype.fields is not None
        and "tbErr" in values.dtype.fields
        and _valid_crc_status_values(np, values["tbErr"])
        and bool(np.all(values["tbErr"] == 1))
    )


def _tb_failed_at(np: Any, h5_file: Any, index: int) -> bool:
    if "tbErr" not in h5_file:
        return False
    values = np.asarray(h5_file["tbErr"][()]).reshape(-1)
    return (
        _valid_crc_status_values(np, values)
        and index < values.size
        and bool(values[index] == 1)
    )


def _all_tb_failed(np: Any, h5_file: Any) -> bool:
    if "tbErr" not in h5_file:
        return False
    values = np.asarray(h5_file["tbErr"][()]).reshape(-1)
    return _valid_crc_status_values(np, values) and bool(np.all(values == 1))


def _fp16_projection_equivalent(
    np: Any,
    ref_source: Any,
    cand_source: Any,
    ref_fp16: Any,
    cand_fp16: Any,
    rms_rtol: float,
) -> bool:
    ref_source = _numeric_array(np, ref_source)
    cand_source = _numeric_array(np, cand_source)
    ref_stored = _numeric_array(np, ref_fp16)
    cand_stored = _numeric_array(np, cand_fp16)
    if not (
        ref_source.shape == cand_source.shape == ref_stored.shape == cand_stored.shape
    ):
        return False
    source_diff = np.abs(
        cand_source.astype(np.complex128) - ref_source.astype(np.complex128)
    )
    ref_rms = float(np.sqrt(np.mean(np.abs(ref_source.astype(np.complex128)) ** 2)))
    diff_rms = float(np.sqrt(np.mean(source_diff**2)))
    if ref_rms == 0.0 or diff_rms / ref_rms >= rms_rtol:
        return False
    cand_expected = _quantize_fp16(np, cand_source)
    if not np.array_equal(cand_stored, cand_expected):
        return False
    return _valid_matlab_hdf5_fp16(np, ref_source, ref_stored)


def _numeric_array(np: Any, values: Any) -> Any:
    values = np.asarray(values)
    return (
        _compound_to_complex(values) if _is_complex_compound(values.dtype) else values
    )


def _quantize_fp16(np: Any, values: Any) -> Any:
    values = np.asarray(values)
    if np.iscomplexobj(values):
        return values.real.astype(np.float16).astype(
            np.float32
        ) + 1j * values.imag.astype(np.float16).astype(np.float32)
    return values.astype(np.float16).astype(np.float32)


def _valid_matlab_hdf5_fp16(np: Any, source: Any, stored: Any) -> bool:
    components = (
        ((np.real(source), np.real(stored)), (np.imag(source), np.imag(stored)))
        if np.iscomplexobj(source) or np.iscomplexobj(stored)
        else ((source, stored),)
    )
    for source_part, stored_part in components:
        expected_half = np.asarray(source_part).astype(np.float16)
        expected = expected_half.astype(np.float32)
        stored_part = np.asarray(stored_part, dtype=np.float32)
        valid = stored_part == expected

        # MATLAB's custom HDF5 FP16 conversion occasionally halves values
        # immediately below an exact power-of-two boundary. This is a golden
        # serialization artifact; the companion FP32 dataset remains correct.
        mantissa, _exponent = np.frexp(np.abs(expected))
        power_boundary_bug = (
            (expected != 0) & (mantissa == 0.5) & (stored_part == expected / 2)
        )
        valid |= power_boundary_bug

        # HDF5 and NumPy choose opposite neighbors for exact halfway values:
        # HDF5 rounds away from zero while NumPy float16 uses ties-to-even.
        lower = np.nextafter(expected_half, np.float16(-np.inf)).astype(np.float32)
        upper = np.nextafter(expected_half, np.float16(np.inf)).astype(np.float32)
        lower_midpoint = (expected.astype(np.float64) + lower.astype(np.float64)) / 2
        upper_midpoint = (expected.astype(np.float64) + upper.astype(np.float64)) / 2
        source_float = np.asarray(source_part, dtype=np.float64)
        valid |= (stored_part == lower) & (source_float == lower_midpoint)
        valid |= (stored_part == upper) & (source_float == upper_midpoint)
        if not np.all(valid):
            return False
    return True


def _matlab_hdf5_fp16_stored_equivalent(
    np: Any, reference: Any, candidate: Any
) -> bool:
    """Accept only MATLAB's known power-boundary FP16 serialization artifact."""
    ref = _numeric_array(np, reference)
    cand = _numeric_array(np, candidate)
    if ref.shape != cand.shape or not _nonfinite_layout_matches(np, ref, cand):
        return False
    components = (
        ((np.real(ref), np.real(cand)), (np.imag(ref), np.imag(cand)))
        if np.iscomplexobj(ref) or np.iscomplexobj(cand)
        else ((ref, cand),)
    )
    for ref_part, cand_part in components:
        ref_part = np.asarray(ref_part, dtype=np.float32)
        cand_part = np.asarray(cand_part, dtype=np.float32)
        equal = ref_part == cand_part
        mantissa, _exponent = np.frexp(np.abs(cand_part))
        boundary_halving = (
            (cand_part != 0) & (mantissa == 0.5) & (ref_part == cand_part / 2)
        )
        if not np.all(equal | boundary_halving):
            return False
    return True


def _source_less_fp16_projection_equivalent(
    np: Any, reference: Any, candidate: Any
) -> bool:
    """Validate sparse MATLAB/IEEE FP16 differences without a source dataset.

    Some legacy cuPHY artifacts store only the FP16 projection. MATLAB's
    custom HDF5 conversion can halve values near an exact power boundary and
    selects the opposite neighbor at a rounding tie. Keep this fallback
    restricted to configured projection pairs whose source is absent from
    both files and exact FP16 values.  After correcting MATLAB's power-boundary
    halving signature, at most one percent of components may differ and their
    relative RMS must remain below the normal FP16 projection floor of 1e-3.
    """

    ref = _numeric_array(np, reference)
    cand = _numeric_array(np, candidate)
    if ref.shape != cand.shape or not _nonfinite_layout_matches(np, ref, cand):
        return False
    components = (
        ((np.real(ref), np.real(cand)), (np.imag(ref), np.imag(cand)))
        if np.iscomplexobj(ref) or np.iscomplexobj(cand)
        else ((ref, cand),)
    )
    changed = 0
    component_count = 0
    for ref_part, cand_part in components:
        ref_part = np.asarray(ref_part, dtype=np.float32)
        cand_part = np.asarray(cand_part, dtype=np.float32)
        if not (
            np.array_equal(ref_part, ref_part.astype(np.float16).astype(np.float32))
            and np.array_equal(
                cand_part, cand_part.astype(np.float16).astype(np.float32)
            )
        ):
            return False
        different = ref_part != cand_part
        changed += int(np.count_nonzero(different))
        component_count += ref_part.size
    if changed > max(2, int(np.ceil(component_count * 0.01))):
        return False

    ref_corrected = ref.astype(np.complex128 if np.iscomplexobj(ref) else np.float64)
    cand_numeric = cand.astype(np.complex128 if np.iscomplexobj(cand) else np.float64)
    if np.iscomplexobj(ref_corrected):
        corrected_real = ref_corrected.real.copy()
        corrected_imag = ref_corrected.imag.copy()
        real_mantissa, _ = np.frexp(np.abs(cand_numeric.real))
        imag_mantissa, _ = np.frexp(np.abs(cand_numeric.imag))
        real_boundary = (
            (cand_numeric.real != 0)
            & (real_mantissa == 0.5)
            & (corrected_real == cand_numeric.real / 2)
        )
        imag_boundary = (
            (cand_numeric.imag != 0)
            & (imag_mantissa == 0.5)
            & (corrected_imag == cand_numeric.imag / 2)
        )
        corrected_real[real_boundary] = cand_numeric.real[real_boundary]
        corrected_imag[imag_boundary] = cand_numeric.imag[imag_boundary]
        ref_corrected = corrected_real + 1j * corrected_imag
    else:
        mantissa, _ = np.frexp(np.abs(cand_numeric))
        boundary_halving = (
            (cand_numeric != 0)
            & (mantissa == 0.5)
            & (ref_corrected == cand_numeric / 2)
        )
        ref_corrected[boundary_halving] = cand_numeric[boundary_halving]
    diff_rms = float(np.sqrt(np.mean(np.abs(cand_numeric - ref_corrected) ** 2)))
    ref_rms = float(np.sqrt(np.mean(np.abs(ref_corrected) ** 2)))
    relative_rms = (
        0.0
        if diff_rms == 0.0
        else float("inf")
        if ref_rms == 0.0
        else diff_rms / ref_rms
    )
    return relative_rms < 1e-3


def _adjacent_fp16_stored_equivalent(np: Any, reference: Any, candidate: Any) -> bool:
    """Accept a sparse set of one-bin FP16 projection differences.

    Extracted UCI LLR vectors are short, so three harmless source-grid
    residuals can exceed the normal relative-RMS threshold even though every
    changed value is exactly one adjacent FP16 value.  Keep this exception
    narrow: no more than ten percent of samples may differ and the aggregate
    relative RMS must remain below ``1e-3``.
    """
    ref = np.asarray(reference, dtype=np.float32)
    cand = np.asarray(candidate, dtype=np.float32)
    if ref.shape != cand.shape or not _nonfinite_layout_matches(np, ref, cand):
        return False
    different = ref != cand
    different_count = int(np.count_nonzero(different))
    if different_count > max(2, int(np.ceil(ref.size * 0.1))):
        return False
    if not np.any(different):
        return True
    ref_half = ref[different].astype(np.float16)
    cand_half = cand[different].astype(np.float16)
    if not (
        np.array_equal(ref[different], ref_half.astype(np.float32))
        and np.array_equal(cand[different], cand_half.astype(np.float32))
    ):
        return False
    adjacent = np.all(
        (np.nextafter(ref_half, np.float16(np.inf)) == cand_half)
        | (np.nextafter(ref_half, np.float16(-np.inf)) == cand_half)
    )
    diff_rms = float(np.sqrt(np.mean((cand.astype(np.float64) - ref) ** 2)))
    ref_rms = float(np.sqrt(np.mean(ref.astype(np.float64) ** 2)))
    relative_rms = (
        0.0
        if diff_rms == 0.0
        else float("inf")
        if ref_rms == 0.0
        else diff_rms / ref_rms
    )
    return bool(adjacent and relative_rms < 1e-3)


def _numerically_real_complex_equivalent(
    np: Any, reference: Any, candidate: Any, rms_rtol: float
) -> bool:
    """Treat a complex storage type as real only when its imaginary residue is negligible."""
    ref = _numeric_array(np, reference)
    cand = _numeric_array(np, candidate)
    if ref.shape != cand.shape or np.iscomplexobj(ref) == np.iscomplexobj(cand):
        return False
    complex_values = ref if np.iscomplexobj(ref) else cand
    real_values = cand if np.iscomplexobj(ref) else ref
    real_scale = max(float(np.sqrt(np.mean(np.abs(np.real(complex_values)) ** 2))), 1.0)
    if float(np.max(np.abs(np.imag(complex_values)))) > 1e-15 * real_scale:
        return False
    diff_rms = float(np.sqrt(np.mean((np.real(complex_values) - real_values) ** 2)))
    ref_rms = max(
        float(np.sqrt(np.mean(np.abs(real_values) ** 2))), np.finfo(np.float64).tiny
    )
    return diff_rms / ref_rms < rms_rtol


def _bfp_compressed_equivalent(
    np: Any,
    ref_h5: Any,
    cand_h5: Any,
    path: str,
    reference: Any,
    candidate: Any,
    rms_rtol: float,
) -> bool:
    """Apply the numeric TV tolerance to packed O-RAN BFP sample buffers.

    A sub-ULP source-grid difference can cross an FP16/BFP rounding boundary,
    so byte equality is too strict for this derived cuPHY representation.  The
    exponent and signed IQ values are decoded without beta scaling (which
    cancels in relative RMS) and compared using the normal waveform threshold.
    """

    match = re.fullmatch(r"(.+)_cSamples_bfp(9|14)", path)
    if match is None:
        return False
    ref = np.asarray(reference)
    cand = np.asarray(candidate)
    if (
        ref.shape != cand.shape
        or ref.dtype.kind not in "iu"
        or cand.dtype.kind not in "iu"
    ):
        return False
    if np.array_equal(ref, cand):
        return False
    iq_width = int(match.group(2))
    ref_decoded = _decode_bfp_samples(np, ref, iq_width)
    cand_decoded = _decode_bfp_samples(np, cand, iq_width)
    if ref_decoded is None or cand_decoded is None:
        return False
    diff_rms = float(np.sqrt(np.mean((cand_decoded - ref_decoded) ** 2)))
    ref_rms = float(np.sqrt(np.mean(ref_decoded**2)))
    bfp_rtol = max(rms_rtol, 2e-4)
    if diff_rms == 0.0 if ref_rms == 0.0 else diff_rms / ref_rms < bfp_rtol:
        return True

    source_path = f"{match.group(1)}_fp16"
    if source_path not in ref_h5 or source_path not in cand_h5:
        return False
    return _bfp_matches_stored_source(
        np=np,
        handle=ref_h5,
        source_path=source_path,
        packed=reference,
        iq_width=iq_width,
    ) and _bfp_matches_stored_source(
        np=np,
        handle=cand_h5,
        source_path=source_path,
        packed=candidate,
        iq_width=iq_width,
    )


def _bfp_matches_stored_source(
    np: Any, handle: Any, source_path: str, packed: Any, iq_width: int
) -> bool:
    """Validate packed BFP bytes through the serialized FP16 waveform."""

    source = _numeric_array(np, handle[source_path][()])
    original = np.transpose(source, tuple(reversed(range(source.ndim))))
    from aerial_lls.fronthaul.compression import oran_compress

    target = np.asarray(packed)
    for is_uplink in (0, 1):
        candidates, _ = oran_compress(original, is_uplink)
        widths = (14, 9)
        if iq_width not in widths:
            return False
        projected = np.asarray(candidates[widths.index(iq_width)])
        if projected.shape == target.shape and np.array_equal(projected, target):
            return True
        if projected.T.shape == target.shape and np.array_equal(projected.T, target):
            return True
    return False


def _fixed_point_compressed_equivalent(
    np: Any,
    ref_h5: Any,
    cand_h5: Any,
    path: str,
    reference: Any,
    candidate: Any,
    rms_rtol: float,
) -> bool:
    """Apply the waveform RMS policy to derived fixed-point IQ buffers."""

    match = re.fullmatch(r"(.+)_fx", path)
    if match is None or reference.shape != candidate.shape:
        return False
    source_base = match.group(1)
    source_path = next(
        (
            value
            for value in (source_base, f"{source_base}_fp16")
            if value in ref_h5 and value in cand_h5
        ),
        None,
    )
    if source_path is None:
        return False
    ref_source = _numeric_array(np, ref_h5[source_path][()]).astype(np.complex128)
    cand_source = _numeric_array(np, cand_h5[source_path][()]).astype(np.complex128)
    if ref_source.shape != cand_source.shape:
        return False
    source_diff_rms = float(np.sqrt(np.mean(np.abs(cand_source - ref_source) ** 2)))
    source_ref_rms = float(np.sqrt(np.mean(np.abs(ref_source) ** 2)))
    if source_ref_rms == 0.0:
        if source_diff_rms != 0.0:
            return False
    elif source_diff_rms / source_ref_rms >= rms_rtol:
        return False

    ref_decoded = _decode_fixed_iq(np, reference, ref_source.size)
    cand_decoded = _decode_fixed_iq(np, candidate, cand_source.size)
    if ref_decoded is None or cand_decoded is None:
        return False
    return _fixed_iq_matches_stored_source(
        np, ref_source, ref_decoded
    ) and _fixed_iq_matches_stored_source(np, cand_source, cand_decoded)


def _fixed_iq_matches_stored_source(np: Any, stored_source: Any, decoded: Any) -> bool:
    """Verify that packed IQ is the exact projection of its floating source.

    HDF5 stores ``X_tf`` with reversed dimensions while ``X_tf_fx`` preserves
    the MATLAB column-major serialization.  The configured UL/DL fixed-point
    beta is currently 2**11; checking the projection on both sides prevents a
    source-tolerant comparison from masking corrupt or stale packed bytes.
    """

    source = np.asarray(stored_source, dtype=np.complex128)
    original = np.transpose(source, tuple(reversed(range(source.ndim))))
    flattened = original.reshape(-1, order="F")
    projected = np.empty(flattened.size * 2, dtype=np.float64)
    beta = 2**11
    for offset, component in ((0, flattened.real), (1, flattened.imag)):
        scaled = component * beta
        rounded = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)
        projected[offset::2] = np.clip(rounded, -(2**15), 2**15 - 1)
    decoded_values = np.asarray(decoded)
    if projected.shape != decoded_values.shape:
        return False
    # X_tf is serialized as complex64 after the fixed-point bytes have already
    # been formed from the live complex128 grid.  Reconstructing from the
    # stored companion can therefore move a value across at most one integer
    # rounding boundary.  Anything larger is not a valid projection.
    return bool(np.all(np.abs(projected - decoded_values) <= 1.0))


def _decode_fixed_iq(np: Any, packed: Any, complex_sample_count: int) -> Any | None:
    raw = np.asarray(packed)
    if raw.dtype.kind not in "iu" or complex_sample_count <= 0:
        return None
    bit_count = raw.size * 8
    value_count = 2 * int(complex_sample_count)
    if bit_count % value_count:
        return None
    width = bit_count // value_count
    if width < 2 or width > 32:
        return None
    bits = np.unpackbits(raw.astype(np.uint8).reshape(-1), bitorder="big")
    weights = 1 << np.arange(width - 1, -1, -1, dtype=np.int64)
    values = (bits.reshape(-1, width) * weights).sum(axis=1)
    sign_limit = 1 << (width - 1)
    return np.where(values >= sign_limit, values - (1 << width), values).astype(
        np.float64
    )


def _decode_bfp_samples(np: Any, packed: Any, iq_width: int) -> Any | None:
    raw = np.asarray(packed, dtype=np.uint8).reshape(-1)
    block_size = 1 + 3 * iq_width
    if raw.size % block_size:
        return None
    blocks = raw.reshape(-1, block_size)
    payload_bits = np.unpackbits(blocks[:, 1:], axis=1, bitorder="big")
    bit_weights = 1 << np.arange(iq_width - 1, -1, -1, dtype=np.int64)
    values = (payload_bits.reshape(-1, 24, iq_width) * bit_weights).sum(axis=2)
    sign_limit = 1 << (iq_width - 1)
    values = np.where(values >= sign_limit, values - (1 << iq_width), values)
    scales = np.exp2(blocks[:, 0].astype(np.float64))[:, None]
    return (values * scales).reshape(-1)


def _rkhs_basis_equivalent(np: Any, path: str, reference: Any, candidate: Any) -> bool:
    """Compare RKHS bases through sign/subspace invariants.

    Eigenvectors returned by MATLAB ``eigs`` and NumPy's symmetric solver are
    defined only up to column sign and, for clustered eigenvalues, orthogonal
    rotation.  The serialized coefficient tables therefore need an invariant
    comparison while their consuming channel-estimator output remains under
    the normal relative-RMS gate.
    """

    sign_only = re.fullmatch(r"(?:zpDmrsScEigenVec|zpInterpVec)\d+", path)
    subspace = re.fullmatch(
        r"(?:eigVecCob|interpCob|corr_half_nZpDmrsSc|corr)\d+", path
    )
    if sign_only is None and subspace is None:
        return False
    ref = _numeric_array(np, reference)
    cand = _numeric_array(np, candidate)
    if ref.shape != cand.shape or not _nonfinite_layout_matches(np, ref, cand):
        return False
    if sign_only is not None:
        ref_invariant = np.abs(ref.astype(np.complex128))
        cand_invariant = np.abs(cand.astype(np.complex128))
        threshold = 1e-4
    else:
        ref_invariant = np.linalg.svd(ref.astype(np.complex128), compute_uv=False)
        cand_invariant = np.linalg.svd(cand.astype(np.complex128), compute_uv=False)
        threshold = 5e-3 if path.startswith("corr") else 1e-4
    diff_rms = float(np.sqrt(np.mean(np.abs(cand_invariant - ref_invariant) ** 2)))
    ref_rms = float(np.sqrt(np.mean(np.abs(ref_invariant) ** 2)))
    return diff_rms == 0.0 if ref_rms == 0.0 else diff_rms / ref_rms < threshold


def _srs_hest_projection_equivalent(
    np: Any,
    ref_h5: Any,
    cand_h5: Any,
    path: str,
    reference: Any,
    candidate: Any,
    rms_rtol: float,
) -> bool:
    """Validate SRS fixed-point Hest through its floating source projection."""

    match = re.fullmatch(r"Hest_(16|32)bit([RI])_Ue(\d+)", path)
    if match is None:
        return False
    source_path = f"HestUe{match.group(3)}"
    if source_path not in ref_h5 or source_path not in cand_h5:
        return False
    ref_source = _numeric_array(np, ref_h5[source_path][()])
    cand_source = _numeric_array(np, cand_h5[source_path][()])
    if ref_source.shape != cand_source.shape or not _nonfinite_layout_matches(
        np, ref_source, cand_source
    ):
        return False
    if not np.all(np.isfinite(ref_source)) or not np.all(np.isfinite(cand_source)):
        return False
    diff_rms = float(
        np.sqrt(
            np.mean(
                np.abs(
                    cand_source.astype(np.complex128) - ref_source.astype(np.complex128)
                )
                ** 2
            )
        )
    )
    ref_rms = float(np.sqrt(np.mean(np.abs(ref_source.astype(np.complex128)) ** 2)))
    if diff_rms != 0.0 if ref_rms == 0.0 else diff_rms / ref_rms >= rms_rtol:
        return False
    bits = int(match.group(1))
    component = match.group(2)
    dtype = np.int8 if bits == 16 else np.int16
    scale = 128 if bits == 16 else 32768

    def project(source):
        maximum = np.max(np.abs(source))
        normalized = source / maximum if maximum else source
        values = (normalized.real if component == "R" else normalized.imag) * scale
        rounded = np.sign(values) * np.floor(np.abs(values) + 0.5)
        return np.clip(rounded, np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)

    return _array_equal(
        np, np.asarray(reference), project(ref_source)
    ) and _array_equal(np, np.asarray(candidate), project(cand_source))


def _bfw_compression_projection_equivalent(
    np: Any,
    ref_h5: Any,
    cand_h5: Any,
    path: str,
    reference: Any,
    candidate: Any,
    rms_rtol: float,
) -> bool:
    """Validate packed BFW bytes through each file's floating BFW source.

    LAPACK differences can move an FP16 beam weight across a compressor floor
    boundary even when the floating weights pass the normal cuPHY RMS gate.
    Accept that boundary only when both packed buffers are exact projections
    of their own stored weights.
    """

    match = re.fullmatch(r"bfwComp(?:Buf|UeGrp)(\d+)", path)
    if match is None:
        return False
    group = int(match.group(1))
    source_path = f"bfwBuf{group}" if "Buf" in path else f"bfwUeGrp{group}"
    if source_path not in ref_h5 or source_path not in cand_h5:
        return False
    ref_source = _numeric_array(np, ref_h5[source_path][()])
    cand_source = _numeric_array(np, cand_h5[source_path][()])
    if ref_source.shape != cand_source.shape or not _nonfinite_layout_matches(
        np, ref_source, cand_source
    ):
        return False
    diff_rms = float(
        np.sqrt(
            np.mean(
                np.abs(
                    cand_source.astype(np.complex128) - ref_source.astype(np.complex128)
                )
                ** 2
            )
        )
    )
    ref_rms = float(np.sqrt(np.mean(np.abs(ref_source.astype(np.complex128)) ** 2)))
    if diff_rms != 0.0 if ref_rms == 0.0 else diff_rms / ref_rms >= rms_rtol:
        return False

    def beta(handle):
        if "bfwStatParms" in handle:
            return float(np.asarray(handle["bfwStatParms"][()]["beta"]).reshape(-1)[0])
        pdu = f"PDU{group + 1}"
        if pdu in handle and "beta" in handle[pdu].dtype.fields:
            return float(np.asarray(handle[pdu][()]["beta"]).reshape(-1)[0])
        return None

    def project(source, packed, scale):
        return _project_h5_bfw_compression(
            np=np, source=source, packed=packed, scale=scale
        )

    ref_expected = project(ref_source, reference, beta(ref_h5))
    cand_expected = project(cand_source, candidate, beta(cand_h5))
    return (
        ref_expected is not None
        and cand_expected is not None
        and _array_equal(np, np.asarray(reference), ref_expected)
        and _array_equal(np, np.asarray(candidate), cand_expected)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="MATLAB golden H5 file")
    parser.add_argument("candidate", type=Path, help="LLS generated H5 file")
    parser.add_argument(
        "--rms-rtol",
        type=float,
        default=1e-4,
        help="Pass floating/complex datasets when relative RMS is below this value",
    )
    parser.add_argument(
        "--zero-ref-atol",
        type=float,
        default=0.0,
        help="Optional absolute RMS allowance when the reference dataset RMS is zero",
    )
    parser.add_argument("--strict-dtype", action="store_true")
    parser.add_argument("--ignore-extra", action="store_true")
    parser.add_argument("--max-issues", type=int, default=25)
    args = parser.parse_args(argv)

    options = CompareOptions(
        rms_rtol=args.rms_rtol,
        zero_ref_atol=args.zero_ref_atol,
        strict_dtype=args.strict_dtype,
        ignore_extra=args.ignore_extra,
        max_issues=args.max_issues,
    )
    stats, issues = compare_h5_files(args.reference, args.candidate, options)
    print(
        f"datasets={stats.datasets} exact={stats.exact} "
        f"tolerant={stats.tolerant} semantic={stats.semantic} failures={stats.failures}"
    )
    for issue in issues:
        print(f"{issue.path}: {issue.reason}")
    return 1 if stats.failures else 0


def _compare_dataset(
    np: Any,
    ref_data: Any,
    cand_data: Any,
    path: str,
    stats: CompareStats,
    issues: list[CompareIssue],
    options: CompareOptions,
) -> None:
    ref_arr = np.asarray(ref_data)
    cand_arr = np.asarray(cand_data)
    if ref_arr.shape != cand_arr.shape:
        _fail(
            stats=stats,
            issues=issues,
            options=options,
            path=path,
            reason=f"shape mismatch {ref_arr.shape} != {cand_arr.shape}",
        )
        return
    if options.strict_dtype and not _storage_dtypes_match(
        ref_arr.dtype, cand_arr.dtype
    ):
        _fail(
            stats=stats,
            issues=issues,
            options=options,
            path=path,
            reason=f"dtype mismatch {ref_arr.dtype} != {cand_arr.dtype}",
        )
        return
    _compare_array(
        np=np,
        ref_arr=ref_arr,
        cand_arr=cand_arr,
        path=path,
        stats=stats,
        issues=issues,
        options=options,
    )


def _compare_array(
    np: Any,
    ref_arr: Any,
    cand_arr: Any,
    path: str,
    stats: CompareStats,
    issues: list[CompareIssue],
    options: CompareOptions,
) -> None:
    if ref_arr.shape != cand_arr.shape:
        _fail(
            stats=stats,
            issues=issues,
            options=options,
            path=path,
            reason=f"shape mismatch {ref_arr.shape} != {cand_arr.shape}",
        )
        return
    if ref_arr.dtype.fields is not None or cand_arr.dtype.fields is not None:
        _compare_h5_compound_fields(
            ref_arr=ref_arr,
            cand_arr=cand_arr,
            np=np,
            path=path,
            stats=stats,
            issues=issues,
            options=options,
        )
        return

    integer_atol = next(
        (
            tolerance
            for pattern, tolerance in options.integer_absolute_tolerances
            if re.fullmatch(pattern, path)
        ),
        None,
    )
    if (
        integer_atol is not None
        and ref_arr.dtype.kind in "iu"
        and cand_arr.dtype.kind in "iu"
    ):
        _compare_h5_integer_absolute_tolerance(
            np=np,
            ref_arr=ref_arr,
            cand_arr=cand_arr,
            stats=stats,
            issues=issues,
            options=options,
            path=path,
            integer_atol=integer_atol,
        )
        return

    integer_rms_rtol = next(
        (
            tolerance
            for pattern, tolerance in options.numeric_integer_tolerances
            if re.fullmatch(pattern, path)
        ),
        None,
    )
    if (
        ref_arr.dtype.kind in "fc"
        or cand_arr.dtype.kind in "fc"
        or integer_rms_rtol is not None
    ):
        _compare_numeric(
            np=np,
            ref_arr=ref_arr,
            cand_arr=cand_arr,
            path=path,
            stats=stats,
            issues=issues,
            options=options,
            rms_rtol_override=integer_rms_rtol,
        )
        return

    if _array_equal(np, ref_arr, cand_arr):
        stats.exact += 1
    else:
        mismatch_count = _mismatch_count(np, ref_arr, cand_arr)
        _fail(
            stats=stats,
            issues=issues,
            options=options,
            path=path,
            reason=f"exact mismatch count={mismatch_count}",
        )


def _compare_numeric(
    np: Any,
    ref_arr: Any,
    cand_arr: Any,
    path: str,
    stats: CompareStats,
    issues: list[CompareIssue],
    options: CompareOptions,
    rms_rtol_override: float | None = None,
) -> None:
    ref_num = np.asarray(ref_arr)
    cand_num = np.asarray(cand_arr)
    all_finite = bool(np.all(np.isfinite(ref_num))) and bool(
        np.all(np.isfinite(cand_num))
    )
    if not all_finite and not _nonfinite_layout_matches(np, ref_num, cand_num):
        _fail(stats, issues, options, path, "non-finite value placement mismatch")
        return
    if _numeric_components_equal(np, ref_num, cand_num):
        stats.exact += 1
        return

    ref_finite, cand_finite = _numeric_finite_components(
        np, ref_num, cand_num, all_finite
    )
    diff = np.abs(cand_finite - ref_finite)
    rms_abs = float(np.sqrt(np.nanmean(diff**2))) if diff.size else 0.0
    ref_rms = (
        float(np.sqrt(np.nanmean(np.abs(ref_finite) ** 2))) if ref_finite.size else 0.0
    )
    absolute_rms_atol = _numeric_absolute_rms_tolerance(options, path)
    rms_rtol = options.rms_rtol if rms_rtol_override is None else rms_rtol_override
    rms_rel, passed = _numeric_rms_acceptance(
        np=np,
        options=options,
        ref_rms=ref_rms,
        rms_abs=rms_abs,
        rms_rtol=rms_rtol,
        absolute_rms_atol=absolute_rms_atol,
    )
    if passed:
        stats.tolerant += 1
        return
    # Max-error diagnostics are only observable for a failed dataset.  Delay
    # their two full-array passes and temporary arrays until they are needed.
    max_abs = float(np.nanmax(diff)) if diff.size else 0.0
    denom = np.maximum(np.abs(ref_finite), np.finfo(np.float64).tiny)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rel = diff / denom
    finite_rel = rel[np.isfinite(rel)]
    max_rel = float(np.max(finite_rel)) if finite_rel.size else float("inf")
    _fail(
        stats=stats,
        issues=issues,
        options=options,
        path=path,
        reason=f"numeric mismatch max_abs={max_abs:.6g} max_rel={max_rel:.6g} "
        f"rms_abs={rms_abs:.6g} rms_rel={rms_rel:.6g} "
        f"rms_rtol={rms_rtol:.6g} zero_ref_atol={options.zero_ref_atol:.6g} "
        f"absolute_rms_atol={absolute_rms_atol}",
    )


def _numeric_components_equal(np: Any, reference: Any, candidate: Any) -> bool:
    # NumPy's complex equal_nan treats either NaN component as a match for the
    # entire element, including an unequal finite partner or signed infinity.
    return bool(
        np.array_equal(np.real(reference), np.real(candidate), equal_nan=True)
        and np.array_equal(np.imag(reference), np.imag(candidate), equal_nan=True)
    )


def _numeric_finite_components(
    np: Any, reference: Any, candidate: Any, all_finite: bool
) -> tuple[Any, Any]:
    """Retain finite partners without changing the fully finite RMS path.

    For nonfinite complex data, use one scalar per finite real/imaginary
    component. Both RMS error and reference RMS use that same population;
    configured relative, zero-reference and absolute RMS tolerances still apply.
    Nonfinite placement must already match, including infinity signs.
    """
    is_complex = np.iscomplexobj(reference) or np.iscomplexobj(candidate)
    if all_finite:
        work_dtype = np.complex128 if is_complex else np.float64
        return reference.astype(work_dtype, copy=False), candidate.astype(
            work_dtype, copy=False
        )
    if is_complex:
        reference = np.stack((np.real(reference), np.imag(reference)), axis=-1)
        candidate = np.stack((np.real(candidate), np.imag(candidate)), axis=-1)
    finite = np.isfinite(reference)
    return reference[finite].astype(np.float64, copy=False), candidate[finite].astype(
        np.float64, copy=False
    )


def _nonfinite_layout_matches(np: Any, reference: Any, candidate: Any) -> bool:
    for ref_part, cand_part in (
        (np.real(reference), np.real(candidate)),
        (np.imag(reference), np.imag(candidate)),
    ):
        if not (
            np.array_equal(np.isnan(ref_part), np.isnan(cand_part))
            and np.array_equal(np.isposinf(ref_part), np.isposinf(cand_part))
            and np.array_equal(np.isneginf(ref_part), np.isneginf(cand_part))
        ):
            return False
    return True


def _dataset_paths(h5_file: Any) -> set[str]:
    paths: set[str] = set()

    def visit(name: str, obj: Any) -> None:
        if hasattr(obj, "shape") and hasattr(obj, "dtype"):
            paths.add(name)

    h5_file.visititems(visit)
    return paths


def _is_complex_compound(dtype: Any) -> bool:
    return dtype.fields is not None and set(dtype.fields) == {"re", "im"}


def _compound_to_complex(arr: Any) -> Any:
    # Arithmetic construction (real + 1j * imag) can contaminate a finite real
    # component with NaN when imag is infinite. Assign each component directly.
    result = arr["re"].astype("complex128")
    result.imag = arr["im"]
    return result


def _array_equal(np: Any, ref_arr: Any, cand_arr: Any) -> bool:
    try:
        return bool(np.array_equal(ref_arr, cand_arr))
    except ValueError:
        return all(
            np.array_equal(np.asarray(ref_item), np.asarray(cand_item))
            for ref_item, cand_item in zip(
                np.ravel(ref_arr), np.ravel(cand_arr), strict=True
            )
        )


def _mismatch_count(np: Any, ref_arr: Any, cand_arr: Any) -> int:
    try:
        return int(np.size(ref_arr) - np.count_nonzero(ref_arr == cand_arr))
    except ValueError:
        return sum(
            0 if np.array_equal(np.asarray(ref_item), np.asarray(cand_item)) else 1
            for ref_item, cand_item in zip(
                np.ravel(ref_arr), np.ravel(cand_arr), strict=True
            )
        )


def _fail(
    stats: CompareStats,
    issues: list[CompareIssue],
    options: CompareOptions,
    path: str,
    reason: str,
) -> None:
    stats.failures += 1
    _add_issue(issues=issues, options=options, path=path, reason=reason)


def _add_issue(
    issues: list[CompareIssue], options: CompareOptions, path: str, reason: str
) -> None:
    if len(issues) < options.max_issues:
        issues.append(CompareIssue(path, reason))


def _import_dependencies() -> tuple[Any, Any]:
    try:
        import h5py  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install h5py and numpy to compare H5 TVs") from exc
    return h5py, np


if __name__ == "__main__":
    raise SystemExit(main())
