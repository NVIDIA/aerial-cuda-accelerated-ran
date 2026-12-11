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

"""Versioned access to installed aerial_lls reference-model resources."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import PurePosixPath
from typing import Any, Iterator

_REGISTRY_PATH = "data/resource_registry.json"
_REGISTRY_SCHEMA = "lls.package-resource-registry.v1"


@dataclass(frozen=True, slots=True)
class ResourceSpec:
    """One immutable packaged-resource declaration."""

    key: str
    path: str
    category: str
    media_type: str
    content_schema: str
    sha256: str
    owner: str
    provenance_source: str
    provenance_generator: str


def _validate_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"unsafe packaged-resource path {value!r}")
    return path.as_posix()


@lru_cache(maxsize=1)
def resource_inventory() -> tuple[ResourceSpec, ...]:
    """Return the validated resource registry in its declared order."""

    registry = files("aerial_lls").joinpath(_REGISTRY_PATH)
    document = json.loads(registry.read_text(encoding="utf-8"))
    if document.get("schema") != _REGISTRY_SCHEMA:
        raise ValueError("unsupported aerial_lls packaged-resource registry")
    records = document.get("resources")
    if not isinstance(records, list):
        raise ValueError("packaged-resource registry must contain a resource list")
    specs: list[ResourceSpec] = []
    keys: set[str] = set()
    paths: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("packaged-resource declaration must be an object")
        key = _validate_relative_path(str(record["key"]))
        path = _validate_relative_path(str(record["path"]))
        if "/" in key:
            raise ValueError(f"resource key must retain a flat legacy name: {key}")
        if key in keys or path in paths:
            raise ValueError(f"duplicate packaged-resource declaration: {key}")
        checksum = str(record["sha256"])
        if len(checksum) != 64 or any(
            character not in "0123456789abcdef" for character in checksum
        ):
            raise ValueError(f"invalid packaged-resource checksum: {key}")
        provenance = record.get("provenance")
        if not isinstance(provenance, dict):
            raise ValueError(f"missing packaged-resource provenance: {key}")
        specs.append(
            ResourceSpec(
                key=key,
                path=path,
                category=str(record["category"]),
                media_type=str(record["media_type"]),
                content_schema=str(record["content_schema"]),
                sha256=checksum,
                owner=str(record["owner"]),
                provenance_source=str(provenance["source"]),
                provenance_generator=str(provenance["generator"]),
            )
        )
        keys.add(key)
        paths.add(path)
    return tuple(specs)


@lru_cache(maxsize=1)
def _resource_aliases() -> dict[str, ResourceSpec]:
    aliases: dict[str, ResourceSpec] = {}
    for spec in resource_inventory():
        for alias in (
            spec.key,
            spec.path,
            f"data/{spec.key}",
            f"data/{spec.path}",
            f"aerial_lls.data/{spec.key}",
        ):
            if alias in aliases and aliases[alias] != spec:
                raise ValueError(f"ambiguous packaged-resource alias {alias!r}")
            aliases[alias] = spec
    return aliases


def resource_spec(key: str) -> ResourceSpec:
    """Resolve a legacy key or canonical relative path to its declaration."""

    normalized = PurePosixPath(str(key)).as_posix()
    try:
        return _resource_aliases()[normalized]
    except KeyError as error:
        raise KeyError(f"unknown aerial_lls packaged resource {key!r}") from error


def resource_path(key: str) -> Traversable:
    """Return an importlib resource for a declared logical key."""

    spec = resource_spec(key)
    path = files("aerial_lls").joinpath("data")
    for part in PurePosixPath(spec.path).parts:
        path = path.joinpath(part)
    return path


def resource_directory(category: str) -> Traversable:
    """Return a declared package-data directory through the central resolver."""

    normalized = _validate_relative_path(category)
    specs = tuple(spec for spec in resource_inventory() if spec.category == normalized)
    if not specs:
        raise KeyError(f"unknown aerial_lls resource category {category!r}")
    path = files("aerial_lls").joinpath("data")
    for part in PurePosixPath(specs[0].path).parent.parts:
        path = path.joinpath(part)
    if not path.is_dir():
        raise FileNotFoundError(f"missing aerial_lls resource directory {normalized!r}")
    return path


def resource_exists(key: str) -> bool:
    """Return whether a declared key exists in the installed package."""

    try:
        return resource_path(key).is_file()
    except KeyError:
        return False


def read_text_resource(key: str, *, encoding: str = "utf-8") -> str:
    return resource_path(key).read_text(encoding=encoding)


def read_json_resource(key: str) -> Any:
    return json.loads(read_text_resource(key))


def read_binary_resource(key: str) -> bytes:
    return resource_path(key).read_bytes()


def verify_resource(spec_or_key: ResourceSpec | str) -> str | None:
    """Return a validation error for one asset, or ``None`` when valid."""

    spec = (
        spec_or_key
        if isinstance(spec_or_key, ResourceSpec)
        else resource_spec(spec_or_key)
    )
    path = resource_path(spec.path)
    if not path.is_file():
        return f"missing resource {spec.key}: {spec.path}"
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != spec.sha256:
        return f"checksum mismatch for {spec.key}: {actual} != {spec.sha256}"
    return None


def validate_resources() -> tuple[str, ...]:
    """Validate existence and checksums for the complete installed inventory."""

    return tuple(
        error
        for spec in resource_inventory()
        if (error := verify_resource(spec)) is not None
    )


def iter_resources(category: str | None = None) -> Iterator[ResourceSpec]:
    """Iterate registry entries, optionally restricted by category prefix."""

    for spec in resource_inventory():
        if category is None or spec.category.startswith(category):
            yield spec


__all__ = [
    "ResourceSpec",
    "iter_resources",
    "read_binary_resource",
    "read_json_resource",
    "read_text_resource",
    "resource_directory",
    "resource_exists",
    "resource_inventory",
    "resource_path",
    "resource_spec",
    "validate_resources",
    "verify_resource",
]
