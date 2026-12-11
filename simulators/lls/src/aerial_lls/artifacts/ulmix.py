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

"""Artifact composition for native uplink mixed slots."""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np

from aerial_lls.artifacts import (
    write_prach_fapi,
    write_pucch_fapi,
    write_pusch_fapi_core_multi,
    write_pusch_gnb_core,
    write_pusch_gnb_core_multi,
    write_srs_fapi,
)
from aerial_lls.artifacts import (
    write_prach_gnb_cuphy as write_prach_cuphy,
)
from aerial_lls.artifacts import (
    write_pucch_gnb_cuphy as write_pucch_cuphy,
)
from aerial_lls.artifacts import (
    write_srs_gnb_cuphy as write_srs_cuphy,
)
from aerial_lls.artifacts.fapi_compositor import (
    InMemoryH5ArtifactCompositor,
    MixedSlotFapiCompositor,
)
from aerial_lls.artifacts.pucch import materialize_pucch_artifact_host
from aerial_lls.artifacts.serialization.hdf5_write_nv import artifact_capture_active
from aerial_lls.artifacts.srs_results import srs_artifact_outputs
from aerial_lls.artifacts.ulmix_fapi import (
    _post_update_carrier_ports as _post_update_carrier_ports,
)
from aerial_lls.artifacts.ulmix_fapi import (
    _static_fronthaul_ports as _static_fronthaul_ports,
)
from aerial_lls.artifacts.ulmix_fapi import (
    _trim_main_fapi_grid as _trim_main_fapi_grid,
)
from aerial_lls.artifacts.ulmix_fapi import (
    apply_ulmix_fapi_context_document as _apply_ulmix_fapi_context_document,
)
from aerial_lls.catalogs.mixed_uplink.naming import ulmix_configuration_path
from aerial_lls.runtime import (
    ArtifactDeclaration,
    ArtifactInventory,
    ArtifactKind,
    ArtifactOmission,
)
from aerial_lls.sim.slots.uplink import UlMixCaseResult


def pucch_cuphy_filename(config: object) -> str:
    return (
        f"TVnr_{config.case_id:04d}_PUCCH_F{config.pdus[0].format_type}_"
        f"gNB_CUPHY_s{config.slot_index}p{len(config.pdus)}.h5"
    )


def ulmix_artifact_inventory(
    output_root: Path | str,
    result: UlMixCaseResult,
) -> ArtifactInventory:
    """Declare the mixed-slot artifact set before any sink is entered."""

    root = Path(output_root)
    prefix = result.config.artifact_profile.ulmix_tv_prefix
    declarations: list[ArtifactDeclaration] = []
    if result.config.yaml_configuration is not None:
        declarations.append(
            ArtifactDeclaration(
                ArtifactKind.CONFIGURATION,
                ulmix_configuration_path(root, result.case_id),
            )
        )
    if result.scenario.emit_cuphy:
        if result.prach is not None:
            declarations.append(
                ArtifactDeclaration(
                    ArtifactKind.GNB_CUPHY,
                    root
                    / (
                        f"{prefix}_{result.case_id:04d}_PRACH_gNB_CUPHY_"
                        f"s{result.scenario.slot_index}"
                        f"p{len(result.prach.occasions) - 1}.h5"
                    ),
                )
            )
        if result.pucch is not None:
            name = pucch_cuphy_filename(result.pucch.config)
            if prefix != "TVnr":
                name = name.replace("TVnr_", f"{prefix}_", 1)
            declarations.append(
                ArtifactDeclaration(ArtifactKind.GNB_CUPHY, root / name)
            )
        if result.pusch is not None:
            declarations.append(
                ArtifactDeclaration(
                    ArtifactKind.GNB_CUPHY,
                    root
                    / (
                        f"{prefix}_{result.case_id:04d}_PUSCH_gNB_CUPHY_"
                        f"s{result.scenario.slot_index}"
                        f"p{len(result.pusch.users) - 1}.h5"
                    ),
                )
            )
        if result.srs is not None:
            declarations.append(
                ArtifactDeclaration(
                    ArtifactKind.GNB_CUPHY,
                    root
                    / (
                        f"{prefix}_{result.case_id:04d}_SRS_gNB_CUPHY_"
                        f"s{result.srs.config.slot_index}"
                        f"p{len(result.srs.config.pdus) - 1}.h5"
                    ),
                )
            )
    if result.scenario.emit_fapi:
        declarations.append(
            ArtifactDeclaration(ArtifactKind.FAPI, _ulmix_fapi_path(root, result))
        )
    omissions = [
        ArtifactOmission(
            ArtifactKind.UE_CUPHY,
            "mixed UL GenTV retains the accepted gNB-side inventory",
        ),
    ]
    if result.config.yaml_configuration is None:
        omissions.append(
            ArtifactOmission(
                ArtifactKind.CONFIGURATION,
                "ULMIX configuration YAML was disabled by the authored case",
            )
        )
    if not result.scenario.emit_cuphy:
        omissions.append(
            ArtifactOmission(
                ArtifactKind.GNB_CUPHY,
                "the authored mixed case disables cuPHY artifact emission",
            )
        )
    if not result.scenario.emit_fapi:
        omissions.append(
            ArtifactOmission(
                ArtifactKind.FAPI,
                "the authored mixed case disables FAPI artifact emission",
            )
        )
    return ArtifactInventory(
        family="ulmix",
        case_id=result.case_id,
        declarations=tuple(declarations),
        omissions=tuple(omissions),
    )


def _write_pusch_gnb(
    path: Path,
    result: UlMixCaseResult,
    artifact_cache: dict | None = None,
) -> Path:
    assert result.pusch is not None
    early_harq_enabled = _early_harq_enabled(result)
    if len(result.pusch.users) == 1:
        return write_pusch_gnb_core(
            path,
            result.config.pusch[0],
            result.pusch.users[0],
            early_harq_enabled=early_harq_enabled,
        )
    written = write_pusch_gnb_core_multi(
        path,
        result.config.pusch,
        result.pusch,
        _artifact_cache=artifact_cache,
        early_harq_enabled=early_harq_enabled,
    )
    return written


def _write_pusch_fapi(
    path: Path,
    result: UlMixCaseResult,
    *,
    artifact_cache: dict | None = None,
    **_options: object,
) -> Path:
    assert result.pusch is not None
    return write_pusch_fapi_core_multi(
        path,
        result.config.pusch,
        result.pusch,
        _artifact_cache=artifact_cache,
        early_harq_enabled=_early_harq_enabled(result),
    )


def _early_harq_enabled(result: UlMixCaseResult) -> bool:
    return bool(dict(result.scenario.alg_overrides).get("enableEarlyHarq", 1))


def _srs_artifact_outputs(result: UlMixCaseResult) -> tuple[object, ...]:
    assert result.srs is not None
    return srs_artifact_outputs(
        result.srs,
        ulmix_case_id=result.case_id,
        force_accepted=result.reuse_srs_receiver_outputs_for_artifacts,
    )


def _write_pusch_only_mix(
    root: Path,
    result: UlMixCaseResult,
    pusch_cache: dict | None,
) -> tuple[Path, ...]:
    """Emit the PUSCH-only mixed cuPHY/FAPI set in the original sink order."""
    pdu_count = len(result.pusch.users)
    prefix = result.config.artifact_profile.ulmix_tv_prefix
    cuphy = root / (
        f"{prefix}_{result.case_id:04d}_PUSCH_gNB_CUPHY_"
        f"s{result.scenario.slot_index}p{pdu_count - 1}.h5"
    )
    fapi = _ulmix_fapi_path(root, result)
    paths: list[Path] = []
    if result.scenario.emit_cuphy:
        paths.append(_write_pusch_gnb(cuphy, result, pusch_cache))
    if result.scenario.emit_fapi:
        with MixedSlotFapiCompositor(
            fapi,
            base_role="pusch",
            render_base=lambda path: _write_pusch_fapi(
                path, result, artifact_cache=pusch_cache
            ),
        ) as compositor:
            _apply_ulmix_fapi_context_document(compositor.document, result)
        fapi_path = fapi
        paths.append(fapi_path)
    return tuple(paths)


def _update_pusch_fapi_record_indices(
    handle: h5py.File,
    new_index: int,
) -> None:
    """Update moved PUSCH PDU/indication links when their index fields exist."""
    pdu_name = f"PDU{new_index}"
    if pdu_name in handle:
        row = handle[pdu_name][()]
        if "idxInd" in (row.dtype.names or ()):
            row["idxInd"] = new_index
            handle[pdu_name][...] = row
    ind_name = f"IND{new_index}"
    if ind_name in handle:
        row = handle[ind_name][()]
        if "idxPdu" in (row.dtype.names or ()):
            row["idxPdu"] = new_index
            handle[ind_name][...] = row


def _write_non_pusch_cuphy_channels(
    root: Path,
    result: UlMixCaseResult,
    pucch_cache: dict | None,
    srs_outputs: tuple[object, ...],
) -> tuple[Path, ...]:
    """Write the enabled PRACH/PUCCH/SRS cuPHY artifacts in channel order."""
    prefix = result.config.artifact_profile.ulmix_tv_prefix
    paths: list[Path] = []
    if result.prach is not None:
        prach_path = root / (
            f"{prefix}_{result.case_id:04d}_PRACH_gNB_CUPHY_"
            f"s{result.scenario.slot_index}"
            f"p{len(result.prach.occasions) - 1}.h5"
        )
        paths.append(write_prach_cuphy(prach_path, result.prach))
    if result.pucch is not None:
        pucch_name = pucch_cuphy_filename(result.pucch.config)
        if prefix != "TVnr":
            pucch_name = pucch_name.replace("TVnr_", f"{prefix}_", 1)
        pucch_path = root / pucch_name
        if result.prach is None:
            write_pucch_cuphy(pucch_path, result.pucch, pucch_cache)
        else:
            with InMemoryH5ArtifactCompositor(
                pucch_path,
                base_role="pucch-gnb",
                render_base=lambda path: write_pucch_cuphy(
                    path, result.pucch, pucch_cache
                ),
            ) as compositor:
                dynamic = compositor.document["cellDynPrm"][()]
                dynamic["slotNum"] = int(
                    result.pucch.config.slot_index
                    % result.pucch.config.carrier.slots_per_frame
                )
                compositor.document["cellDynPrm"][...] = dynamic
        paths.append(pucch_path)
    if result.srs is not None:
        srs_path = root / (
            f"{prefix}_{result.case_id:04d}_SRS_gNB_CUPHY_"
            f"s{result.srs.config.slot_index}"
            f"p{len(result.srs.config.pdus) - 1}.h5"
        )
        paths.append(
            write_srs_cuphy(
                srs_path,
                result.srs,
                artifact_outputs=srs_outputs,
            )
        )
    return tuple(paths)


def _write_non_pusch_fapi_envelope(
    root: Path,
    result: UlMixCaseResult,
    pucch_cache: dict | None,
    srs_outputs: tuple[object, ...],
) -> Path:
    """Compose the PRACH/PUCCH/SRS FAPI envelope and return its written path."""
    fapi_path = _ulmix_fapi_path(root, result)
    if result.pucch is not None:
        compositor = MixedSlotFapiCompositor(
            fapi_path,
            base_role="pucch",
            render_base=lambda path: write_pucch_fapi(path, result.pucch, pucch_cache),
        )
    elif result.srs is not None:
        compositor = MixedSlotFapiCompositor(
            fapi_path,
            base_role="srs",
            render_base=lambda path: write_srs_fapi(
                path,
                result.srs,
                artifact_outputs=srs_outputs,
                physical_fronthaul=(result.scenario.enable_static_dynamic_beamforming),
            ),
        )
    else:
        assert result.prach is not None
        compositor = MixedSlotFapiCompositor(
            fapi_path,
            base_role="prach",
            render_base=lambda path: write_prach_fapi(path, result.prach),
        )
    with compositor:
        if result.pucch is not None and result.srs is not None:
            _insert_srs_fapi(compositor, result, srs_outputs)
        if result.prach is not None and (
            result.pucch is not None or result.srs is not None
        ):
            _insert_prach_fapi(compositor, result)
        _apply_ulmix_fapi_context_document(compositor.document, result)
        if (
            result.prach is not None
            and result.pucch is None
            and result.pusch is None
            and result.srs is not None
        ):
            for suffix in (
                "fp16",
                "cSamples_bfp14",
                "cSamples_bfp9",
                "fx",
            ):
                source = f"X_tf_srs_{suffix}"
                target = f"X_tf_{suffix}"
                if source in compositor.document and target not in compositor.document:
                    compositor.document.copy(source, target)
    return fapi_path


def _shift_pusch_records_for_srs(
    destination: h5py.File,
    n_pucch: int,
    n_pusch: int,
    n_srs: int,
) -> None:
    """Move PUSCH records in reverse index order and update links for inserted SRS."""
    pusch_indications: set[int] = set()
    for pdu_index in range(n_pucch + 1, n_pucch + n_pusch + 1):
        row = destination[f"PDU{pdu_index}"][0]
        first = int(row["idxInd"])
        pusch_indications.update(range(first, first + int(row["nInd"])))
    moves = []
    for name in tuple(destination):
        pdu_match = re.match(r"^PDU(\d+)(.*)$", name)
        ind_match = re.match(r"^IND(\d+)(.*)$", name)
        if (
            pdu_match is not None
            and n_pucch < int(pdu_match.group(1)) <= n_pucch + n_pusch
        ):
            moves.append(
                (
                    name,
                    f"PDU{int(pdu_match.group(1)) + n_srs}{pdu_match.group(2)}",
                )
            )
        elif ind_match is not None and int(ind_match.group(1)) in pusch_indications:
            moves.append(
                (
                    name,
                    f"IND{int(ind_match.group(1)) + n_srs}{ind_match.group(2)}",
                )
            )
    for old, new in sorted(
        moves,
        key=lambda pair: int(re.match(r"^(?:PDU|IND)(\d+)", pair[0]).group(1)),
        reverse=True,
    ):
        destination.move(old, new)
    for pdu_index in range(
        n_pucch + n_srs + 1,
        n_pucch + n_srs + n_pusch + 1,
    ):
        row = destination[f"PDU{pdu_index}"][()]
        row["idxInd"] += n_srs
        destination[f"PDU{pdu_index}"][...] = row
    for indication in sorted(pusch_indications):
        name = f"IND{indication + n_srs}"
        if name in destination:
            row = destination[name][()]
            if "idxPdu" in (row.dtype.names or ()):
                row["idxPdu"] += n_srs
            destination[name][...] = row


def write_ulmix_artifacts(
    output_root: str | Path,
    result: UlMixCaseResult,
) -> tuple[Path, ...]:
    """Compose one FAPI envelope and delegate each cuPHY channel TV.

    ULMIX intentionally has no duplicate cuPHY schema: PRACH, PUCCH, PUSCH,
    and SRS remain owned by their MATLAB-aligned channel writers.
    """
    root = Path(output_root)
    if not artifact_capture_active():
        root.mkdir(parents=True, exist_ok=True)
    pucch_cache = (
        materialize_pucch_artifact_host(result.pucch)
        if result.pucch is not None
        else None
    )
    pusch_cache = {} if result.pusch is not None else None
    # Case-family composition follows testCompGenTV_ulmix.m ordering.
    if result.config.artifact_profile.ulmix_writer == "case_504":
        return _write_case_504(
            root=root, result=result, pucch_cache=pucch_cache, pusch_cache=pusch_cache
        )
    if result.pusch is None:
        return _write_non_pusch_mix(root, result, pucch_cache)
    if result.prach is not None and result.pusch is not None:
        if result.pucch is not None:
            return _write_prach_pucch_pusch(
                root=root,
                result=result,
                pucch_cache=pucch_cache,
                pusch_cache=pusch_cache,
            )
        return _write_prach_pusch(root, result, pusch_cache)
    if result.pucch is not None and result.pusch is not None:
        if result.srs is not None:
            return _write_pucch_pusch_srs(
                root=root,
                result=result,
                pucch_cache=pucch_cache,
                pusch_cache=pusch_cache,
            )
        return _write_pucch_pusch(
            root=root, result=result, pucch_cache=pucch_cache, pusch_cache=pusch_cache
        )
    if result.pusch is not None and result.pucch is None and result.srs is None:
        return _write_pusch_only_mix(root, result, pusch_cache)
    if result.pusch is not None and result.srs is not None:
        return _write_pusch_srs(root, result, pusch_cache)
    raise ValueError("ULMIX artifact composition has no active channel")


def _renumber_pusch_fapi(handle: h5py.File) -> None:
    """Move two PUSCH records behind the four PUCCH records in-place."""
    for old_index, new_index in ((1, 5), (2, 6)):
        for prefix in ("PDU", "IND"):
            source = f"{prefix}{old_index}"
            for name in tuple(handle.keys()):
                if name == source or name.startswith(source + "_"):
                    handle.move(name, f"{prefix}{new_index}{name[len(source) :]}")
        _update_pusch_fapi_record_indices(handle, new_index)


def _write_case_504(
    root: Path,
    result: UlMixCaseResult,
    pucch_cache: dict | None,
    pusch_cache: dict | None,
) -> tuple[Path, ...]:
    assert result.pucch is not None and result.pusch is not None
    pucch_scenario = result.pucch.config
    pucch_path = root / pucch_cuphy_filename(pucch_scenario)
    pusch_path = root / "TVnr_0504_PUSCH_gNB_CUPHY_s4p1.h5"
    fapi_path = root / "TVnr_0504_gNB_FAPI_s4.h5"
    paths: list[Path] = []
    if result.scenario.emit_cuphy:
        paths.extend(
            (
                write_pucch_cuphy(pucch_path, result.pucch, pucch_cache),
                _write_pusch_gnb(pusch_path, result, pusch_cache),
            )
        )
    if result.scenario.emit_fapi:
        with MixedSlotFapiCompositor(
            fapi_path,
            base_role="pusch",
            render_base=lambda path: _write_pusch_fapi(
                path, result, artifact_cache=pusch_cache
            ),
        ) as compositor:
            destination = compositor.document
            with compositor.component(
                "pucch",
                lambda path: write_pucch_fapi(path, result.pucch, pucch_cache),
            ) as source:
                _renumber_pusch_fapi(destination)
                for name in source:
                    if name.startswith("PDU") or name.startswith("IND"):
                        source.copy(name, destination, name=name)
                destination["nPdu"][...] = np.asarray([[6]], dtype=np.uint32)
                cell = destination["Cell_Config"][()]
                cell["numRxAntSrs"] = 4
                destination["Cell_Config"][...] = cell
        paths.append(fapi_path)
    return tuple(paths)


def _write_non_pusch_mix(
    root: Path,
    result: UlMixCaseResult,
    pucch_cache: dict | None,
) -> tuple[Path, ...]:
    """Compose every PRACH/PUCCH/SRS subset through one FAPI document."""

    assert result.pusch is None
    if result.prach is None and result.pucch is None and result.srs is None:
        raise ValueError("ULMIX artifact composition has no active channel")
    paths: list[Path] = []
    srs_outputs = _srs_artifact_outputs(result) if result.srs is not None else ()
    if result.scenario.emit_cuphy:
        paths.extend(
            _write_non_pusch_cuphy_channels(root, result, pucch_cache, srs_outputs)
        )

    if result.scenario.emit_fapi:
        fapi_path = _write_non_pusch_fapi_envelope(
            root=root, result=result, pucch_cache=pucch_cache, srs_outputs=srs_outputs
        )
        paths.append(fapi_path)
    return tuple(paths)


def _write_prach_pusch(
    root: Path,
    result: UlMixCaseResult,
    pusch_cache: dict | None,
) -> tuple[Path, ...]:
    """Materialize PRACH and PUSCH from one shared time-domain receive slot."""
    assert result.prach is not None and result.pusch is not None
    scenario = result.scenario
    prefix = result.config.artifact_profile.ulmix_tv_prefix
    prach_path = root / (
        f"{prefix}_{result.case_id:04d}_PRACH_gNB_CUPHY_"
        f"s{scenario.slot_index}p{len(result.prach.occasions) - 1}.h5"
    )
    pusch_path = root / (
        f"{prefix}_{result.case_id:04d}_PUSCH_gNB_CUPHY_"
        f"s{scenario.slot_index}p{len(result.pusch.users) - 1}.h5"
    )
    fapi_path = _ulmix_fapi_path(root, result)
    paths: list[Path] = []
    srs_outputs = _srs_artifact_outputs(result) if result.srs is not None else ()
    if scenario.emit_cuphy:
        paths.extend(
            (
                write_prach_cuphy(prach_path, result.prach),
                _write_pusch_gnb(pusch_path, result, pusch_cache),
            )
        )
        if result.srs is not None:
            srs_path = root / (
                f"{prefix}_{result.case_id:04d}_SRS_gNB_CUPHY_"
                f"s{result.srs.config.slot_index}"
                f"p{len(result.srs.config.pdus) - 1}.h5"
            )
            paths.append(
                write_srs_cuphy(srs_path, result.srs, artifact_outputs=srs_outputs)
            )
    if scenario.emit_fapi:
        with MixedSlotFapiCompositor(
            fapi_path,
            base_role="pusch",
            render_base=lambda path: _write_pusch_fapi(
                path, result, artifact_cache=pusch_cache
            ),
        ) as compositor:
            if result.srs is not None:
                _insert_srs_fapi(compositor, result, srs_outputs)
            _insert_prach_fapi(compositor, result)
            _apply_ulmix_fapi_context_document(compositor.document, result)
        paths.append(fapi_path)
    return tuple(paths)


def _write_prach_pucch_pusch(
    root: Path,
    result: UlMixCaseResult,
    pucch_cache: dict | None,
    pusch_cache: dict | None,
) -> tuple[Path, ...]:
    """Insert PRACH ahead of an existing PUCCH/SRS/PUSCH mixed envelope."""
    assert result.prach is not None and result.pucch is not None
    assert result.pusch is not None
    fapi_path = _ulmix_fapi_path(root, result)
    prefix = result.config.artifact_profile.ulmix_tv_prefix
    prach_path = root / (
        f"{prefix}_{result.case_id:04d}_PRACH_gNB_CUPHY_"
        f"s{result.scenario.slot_index}p{len(result.prach.occasions) - 1}.h5"
    )
    paths: list[Path] = []
    if result.scenario.emit_cuphy:
        paths.append(write_prach_cuphy(prach_path, result.prach))
    paths.extend(
        _write_pucch_pusch_cuphy(
            root=root, result=result, pucch_cache=pucch_cache, pusch_cache=pusch_cache
        )
    )
    if result.scenario.emit_cuphy:
        if result.srs is not None:
            srs_path = root / (
                f"{prefix}_{result.case_id:04d}_SRS_gNB_CUPHY_"
                f"s{result.srs.config.slot_index}"
                f"p{len(result.srs.config.pdus) - 1}.h5"
            )
            artifact_outputs = _srs_artifact_outputs(result)
            write_srs_cuphy(srs_path, result.srs, artifact_outputs=artifact_outputs)
            paths.append(srs_path)
    if result.scenario.emit_fapi:
        with _compose_pucch_pusch_fapi(
            path=fapi_path,
            result=result,
            pucch_cache=pucch_cache,
            pusch_cache=pusch_cache,
        ) as compositor:
            if result.srs is not None:
                artifact_outputs = _srs_artifact_outputs(result)
                _insert_srs_fapi(compositor, result, artifact_outputs)
            _insert_prach_fapi(compositor, result)
            _apply_ulmix_fapi_context_document(compositor.document, result)
        paths.append(fapi_path)
    return tuple(paths)


def _write_pusch_srs(
    root: Path,
    result: UlMixCaseResult,
    pusch_cache: dict | None,
) -> tuple[Path, ...]:
    """Materialize an SRS/PUSCH slot with SRS records preceding PUSCH."""
    assert result.pusch is not None and result.srs is not None
    scenario = result.scenario
    srs_scenario = result.srs.config
    prefix = result.config.artifact_profile.ulmix_tv_prefix
    pusch_path = root / (
        f"{prefix}_{result.case_id:04d}_PUSCH_gNB_CUPHY_"
        f"s{scenario.slot_index}p{len(result.pusch.users) - 1}.h5"
    )
    srs_path = root / (
        f"{prefix}_{result.case_id:04d}_SRS_gNB_CUPHY_"
        f"s{srs_scenario.slot_index}p{len(srs_scenario.pdus) - 1}.h5"
    )
    fapi_path = _ulmix_fapi_path(root, result)
    paths: list[Path] = []
    artifact_outputs = _srs_artifact_outputs(result)
    if scenario.emit_cuphy:
        paths.extend(
            (
                _write_pusch_gnb(pusch_path, result, pusch_cache),
                write_srs_cuphy(
                    srs_path, result.srs, artifact_outputs=artifact_outputs
                ),
            )
        )
    if scenario.emit_fapi:
        with MixedSlotFapiCompositor(
            fapi_path,
            base_role="pusch",
            render_base=lambda path: _write_pusch_fapi(
                path, result, artifact_cache=pusch_cache
            ),
        ) as compositor:
            _insert_srs_fapi(compositor, result, artifact_outputs)
            _apply_ulmix_fapi_context_document(compositor.document, result)
        paths.append(fapi_path)
    return tuple(paths)


def _shift_fapi_records(
    handle: h5py.File,
    *,
    pdu_shift: int,
    indication_shift: int,
) -> None:
    """Shift channel-local PDU/IND dataset names into a mixed envelope."""
    moves: list[tuple[str, str]] = []
    for name in handle:
        match = re.match(r"^(PDU|IND)(\d+)(.*)$", name)
        if match is None:
            continue
        prefix, number, suffix = match.groups()
        shift = pdu_shift if prefix == "PDU" else indication_shift
        moves.append((name, f"{prefix}{int(number) + shift}{suffix}"))
    for source, target in sorted(
        moves,
        key=lambda item: int(re.match(r"^(?:PDU|IND)(\d+)", item[0]).group(1)),
        reverse=True,
    ):
        handle.move(source, target)
    for name in tuple(handle):
        if re.fullmatch(r"PDU\d+", name):
            row = handle[name][()]
            if "idxInd" in (row.dtype.names or ()):
                row["idxInd"] += indication_shift
            handle[name][...] = row
        elif re.fullmatch(r"IND\d+", name):
            row = handle[name][()]
            if "idxPdu" in (row.dtype.names or ()):
                row["idxPdu"] += pdu_shift
            handle[name][...] = row


def _ulmix_fapi_path(root: Path, result: UlMixCaseResult) -> Path:
    prefix = result.config.artifact_profile.ulmix_tv_prefix
    return root / (
        f"{prefix}_{result.case_id:04d}_gNB_FAPI_s{result.scenario.slot_index}.h5"
    )


def _compose_pucch_pusch_fapi(
    path: Path,
    result: UlMixCaseResult,
    pucch_cache: dict | None,
    pusch_cache: dict | None,
) -> MixedSlotFapiCompositor:
    assert result.pucch is not None and result.pusch is not None
    compositor = MixedSlotFapiCompositor(
        path,
        base_role="pusch",
        render_base=lambda destination: _write_pusch_fapi(
            destination, result, artifact_cache=pusch_cache
        ),
    )
    destination = compositor.document
    n_pucch = len(result.pucch.config.pdus)
    with compositor.component(
        "pucch",
        lambda component_path: write_pucch_fapi(
            component_path, result.pucch, pucch_cache
        ),
    ) as source:
        _shift_fapi_records(destination, pdu_shift=n_pucch, indication_shift=n_pucch)
        for name in source:
            if name.startswith("PDU") or name.startswith("IND"):
                source.copy(name, destination, name=name)
    destination["nPdu"][...] = np.asarray(
        [[n_pucch + len(result.pusch.users)]], dtype=np.uint32
    )
    return compositor


def _insert_srs_fapi(
    compositor: MixedSlotFapiCompositor,
    result: UlMixCaseResult,
    artifact_outputs: tuple[object, ...],
) -> None:
    assert result.srs is not None
    if result.pucch is None and result.pusch is None:
        raise ValueError("SRS insertion requires a PUCCH or PUSCH base")
    destination = compositor.document
    n_pucch = len(result.pucch.config.pdus) if result.pucch is not None else 0
    n_pusch = len(result.pusch.users) if result.pusch is not None else 0
    n_srs = len(result.srs.config.pdus)
    with compositor.component(
        "srs",
        lambda path: write_srs_fapi(
            path,
            result.srs,
            artifact_outputs=artifact_outputs,
            physical_fronthaul=(result.scenario.enable_static_dynamic_beamforming),
        ),
    ) as source:
        _shift_pusch_records_for_srs(
            destination=destination, n_pucch=n_pucch, n_pusch=n_pusch, n_srs=n_srs
        )
        for name in source:
            match = re.match(r"^(PDU|IND)(\d+)(.*)$", name)
            if match is None:
                if name.startswith("X_tf_srs"):
                    source.copy(name, destination, name=name)
                continue
            kind, number, suffix = match.groups()
            source.copy(
                name,
                destination,
                name=f"{kind}{int(number) + n_pucch}{suffix}",
            )
        for index in range(1, n_srs + 1):
            pdu_name = f"PDU{n_pucch + index}"
            if pdu_name in destination:
                row = destination[pdu_name][()]
                if "idxInd" in (row.dtype.names or ()):
                    row["idxInd"] += n_pucch
                destination[pdu_name][...] = row
    destination["nPdu"][...] = np.asarray(
        [[n_pucch + n_srs + n_pusch]], dtype=np.uint32
    )


def _insert_prach_fapi(
    compositor: MixedSlotFapiCompositor,
    result: UlMixCaseResult,
) -> None:
    assert result.prach is not None
    destination = compositor.document
    n_prach = len(result.prach.occasions)
    old_count = int(destination["nPdu"][0, 0])
    _shift_fapi_records(destination, pdu_shift=n_prach, indication_shift=n_prach)
    with compositor.component(
        "prach", lambda path: write_prach_fapi(path, result.prach)
    ) as source:
        for name in source:
            if not (
                name.startswith("PDU")
                or name.startswith("IND")
                or name.startswith("X_tf_prach")
                or name.startswith("RO_Config_")
                or name in {"Prach_Config", "nPrach", "n_RO_Config"}
            ):
                continue
            if name in destination:
                del destination[name]
            source.copy(name, destination, name=name)
    destination["nPdu"][...] = np.asarray([[old_count + n_prach]], dtype=np.uint32)


def _write_pucch_pusch_cuphy(
    root: Path,
    result: UlMixCaseResult,
    pucch_cache: dict | None,
    pusch_cache: dict | None,
) -> tuple[Path, ...]:
    assert result.pucch is not None and result.pusch is not None
    if not result.scenario.emit_cuphy:
        return ()
    prefix = result.config.artifact_profile.ulmix_tv_prefix
    pucch_name = pucch_cuphy_filename(result.pucch.config)
    if prefix != "TVnr":
        pucch_name = pucch_name.replace("TVnr_", f"{prefix}_", 1)
    pucch_path = root / pucch_name
    pusch_path = root / (
        f"{prefix}_{result.case_id:04d}_PUSCH_gNB_CUPHY_"
        f"s{result.scenario.slot_index}p{len(result.pusch.users) - 1}.h5"
    )
    write_pucch_cuphy(pucch_path, result.pucch, pucch_cache)
    if result.scenario.enable_static_dynamic_beamforming:
        with InMemoryH5ArtifactCompositor(
            pusch_path,
            base_role="pusch-gnb",
            render_base=lambda path: _write_pusch_gnb(path, result, pusch_cache),
        ) as compositor:
            gnb = compositor.document["gnb_pars"][()]
            gnb["enable_static_dynamic_beamforming"] = 1
            compositor.document["gnb_pars"][...] = gnb
    else:
        _write_pusch_gnb(pusch_path, result, pusch_cache)
    return pucch_path, pusch_path


def _write_pucch_pusch(
    root: Path,
    result: UlMixCaseResult,
    pucch_cache: dict | None,
    pusch_cache: dict | None,
) -> tuple[Path, ...]:
    """Materialize one generic PUCCH/PUSCH mixed-slot inventory."""
    assert result.pucch is not None and result.pusch is not None
    scenario = result.scenario
    pucch_scenario = result.pucch.config
    prefix = result.config.artifact_profile.ulmix_tv_prefix
    pucch_name = pucch_cuphy_filename(pucch_scenario)
    if prefix != "TVnr":
        pucch_name = pucch_name.replace("TVnr_", f"{prefix}_", 1)
    pucch_path = root / pucch_name
    pusch_path = root / (
        f"{prefix}_{result.case_id:04d}_PUSCH_gNB_CUPHY_"
        f"s{scenario.slot_index}p{len(result.pusch.users) - 1}.h5"
    )
    fapi_path = root / (
        f"{prefix}_{result.case_id:04d}_gNB_FAPI_s{scenario.slot_index}.h5"
    )
    paths: list[Path] = []
    if scenario.emit_cuphy:
        paths.append(write_pucch_cuphy(pucch_path, result.pucch, pucch_cache))
        if scenario.enable_static_dynamic_beamforming:
            with InMemoryH5ArtifactCompositor(
                pusch_path,
                base_role="pusch-gnb",
                render_base=lambda path: _write_pusch_gnb(path, result, pusch_cache),
            ) as cuphy_compositor:
                gnb = cuphy_compositor.document["gnb_pars"][()]
                gnb["enable_static_dynamic_beamforming"] = 1
                cuphy_compositor.document["gnb_pars"][...] = gnb
            paths.append(pusch_path)
        else:
            paths.append(_write_pusch_gnb(pusch_path, result, pusch_cache))
    if scenario.emit_fapi:
        with _compose_pucch_pusch_fapi(
            path=fapi_path,
            result=result,
            pucch_cache=pucch_cache,
            pusch_cache=pusch_cache,
        ) as compositor:
            _apply_ulmix_fapi_context_document(compositor.document, result)
        paths.append(fapi_path)
    return tuple(paths)


def _write_pucch_pusch_srs(
    root: Path,
    result: UlMixCaseResult,
    pucch_cache: dict | None,
    pusch_cache: dict | None,
) -> tuple[Path, ...]:
    """Materialize PUCCH, PUSCH, and SRS from one shared receive slot."""
    assert result.pucch is not None and result.pusch is not None
    assert result.srs is not None
    base_paths = _write_pucch_pusch_cuphy(
        root=root, result=result, pucch_cache=pucch_cache, pusch_cache=pusch_cache
    )
    fapi_path = _ulmix_fapi_path(root, result)
    srs_scenario = result.srs.config
    prefix = result.config.artifact_profile.ulmix_tv_prefix
    srs_path = root / (
        f"{prefix}_{result.case_id:04d}_SRS_gNB_CUPHY_"
        f"s{srs_scenario.slot_index}p{len(srs_scenario.pdus) - 1}.h5"
    )
    artifact_outputs = _srs_artifact_outputs(result)
    paths = list(base_paths)
    if result.scenario.emit_cuphy:
        write_srs_cuphy(srs_path, result.srs, artifact_outputs=artifact_outputs)
        paths.append(srs_path)
    if result.scenario.emit_fapi:
        with _compose_pucch_pusch_fapi(
            path=fapi_path,
            result=result,
            pucch_cache=pucch_cache,
            pusch_cache=pusch_cache,
        ) as compositor:
            _insert_srs_fapi(compositor, result, artifact_outputs)
            _apply_ulmix_fapi_context_document(compositor.document, result)
        paths.append(fapi_path)
    return tuple(paths)


__all__ = ["ulmix_artifact_inventory", "write_ulmix_artifacts"]
