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

import argparse
import dataclasses
import json
import os
import typing
from dataclasses import asdict, fields
from typing import Any, Dict, List


def update_dataclass_from_dict(instance: Any, values: Any, section: str = "") -> List[str]:
    """Copy known keys from ``values`` into the dataclass ``instance``.

    ``None`` values are skipped. Unknown keys are ignored with a warning (configs
    saved by older code may carry options that no longer exist).

    Args:
        instance: dataclass instance to update in place.
        values: mapping of field name to value; anything else is ignored.
        section: section name used in the warning.

    Returns:
        The sorted unknown keys (empty if ``values`` is not a dict).
    """
    if not isinstance(values, dict):
        return []
    known = {f.name for f in fields(instance)}
    for key, value in values.items():
        if key in known and value is not None:
            setattr(instance, key, value)
    unknown = sorted(k for k in values if k not in known)
    if unknown:
        print(f"[config] ignoring {len(unknown)} unknown key(s) in section '{section}': "
              f"{', '.join(unknown[:8])}{' ...' if len(unknown) > 8 else ''}")
    return unknown


def update_dataclass_from_args(instance: Any, args: argparse.Namespace) -> None:
    """Override dataclass fields with non-None argparse values of the same name.

    Args:
        instance: dataclass instance to update in place.
        args: parsed command-line arguments.
    """
    for f in fields(instance):
        value = getattr(args, f.name, None)
        if value is not None:
            setattr(instance, f.name, value)


def _parse_value(text: str, annotation: Any, default: Any) -> Any:
    """Parse a command-line string for a dataclass field of type ``annotation``.

    bool: true/false/1/0/yes/no; Optional[...]: "none"/"null" -> None; list/tuple: JSON
    (``[0.6,0.4,0.2,0.2]``) or comma-separated (``0.6,0.4,0.2,0.2``); other types are
    converted with the type of the default value (falls back to JSON, then the string)."""
    origin, targs = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is typing.Union and type(None) in targs:                    # Optional[X]
        if text.strip().lower() in ("none", "null"):
            return None
        rest = [a for a in targs if a is not type(None)]
        return _parse_value(text, rest[0] if len(rest) == 1 else str, default)
    if annotation is bool:
        low = text.strip().lower()
        if low in ("1", "true", "yes", "y", "on"):
            return True
        if low in ("0", "false", "no", "n", "off"):
            return False
        raise ValueError(f"expected a boolean, got {text!r}")
    if origin in (list, tuple) or annotation in (list, tuple):
        try:
            seq = json.loads(text)
            seq = seq if isinstance(seq, list) else [seq]
        except json.JSONDecodeError:
            seq = [s.strip() for s in text.split(",") if s.strip()]
        elem = targs[0] if targs and targs[0] is not Ellipsis else None
        if elem in (int, float, str):
            seq = [elem(v) for v in seq]
        elif seq and all(isinstance(v, str) for v in seq):                 # untyped: best-effort numbers
            seq = [_auto(v) for v in seq]
        return tuple(seq) if (origin is tuple or annotation is tuple) else list(seq)
    if annotation in (int, float, str):
        return annotation(text)
    if default is not None and type(default) in (int, float, str):
        return type(default)(text)
    return _auto(text)


def _auto(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def add_section_args(parser: argparse.ArgumentParser, section: str, cls: type) -> None:
    """Add one ``--<section>.<field>`` option per field of dataclass ``cls``.

    Args:
        parser: parser to extend.
        section: config section name (``train``, ``model``, ``opt``, ``sched``).
        cls: dataclass type of the section.
    """
    group = parser.add_argument_group(f"{section} overrides ({cls.__name__})")
    hints = typing.get_type_hints(cls)
    for f in fields(cls):
        default = f.default if f.default is not dataclasses.MISSING else (
            f.default_factory() if f.default_factory is not dataclasses.MISSING else None)
        tname = getattr(hints[f.name], "__name__", None) or str(hints[f.name]).replace("typing.", "")
        group.add_argument(f"--{section}.{f.name}", dest=f"{section}__{f.name}", default=None, metavar="V",
                           help=f"{tname} (default {default!r})")


def apply_section_args(instance: Any, args: argparse.Namespace, section: str) -> Dict[str, Any]:
    """Apply the ``--<section>.<field>`` overrides present in ``args``.

    Args:
        instance: dataclass instance of the section, updated in place.
        args: parsed command-line arguments.
        section: config section name.

    Returns:
        ``{field: value}`` of the applied overrides.

    Raises:
        SystemExit: an override value cannot be parsed for its field type.
    """
    hints = typing.get_type_hints(type(instance))
    applied = {}
    for f in fields(instance):
        text = getattr(args, f"{section}__{f.name}", None)
        if text is None:
            continue
        try:
            value = _parse_value(text, hints[f.name], getattr(instance, f.name))
        except (ValueError, TypeError) as e:
            raise SystemExit(f"--{section}.{f.name}: cannot parse {text!r} ({e})")
        setattr(instance, f.name, value)
        applied[f.name] = value
    return applied


def save_all_configs(output_dir: str, **configs: Any) -> None:
    """Write ``<output_dir>/config_full.json`` with one section per keyword argument.

    Args:
        output_dir: run directory (must exist).
        **configs: section name to dataclass instance.
    """
    with open(os.path.join(output_dir, "config_full.json"), "w") as f:
        json.dump({name: asdict(cfg) for name, cfg in configs.items()}, f, indent=4)


def load_config_file(config_path: str) -> Dict[str, Any]:
    """Read a JSON run config.

    Args:
        config_path: path of the JSON file.

    Returns:
        The parsed config dict.

    Raises:
        OSError: the file cannot be read.
        json.JSONDecodeError: the file is not valid JSON.
    """
    with open(config_path) as f:
        return json.load(f)
