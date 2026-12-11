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

"""Package-boundary checks."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "aerial_sls"
BACKENDS = {"native", "gpu3gpp"}


def _module_name(path: Path) -> str:
    parts = path.relative_to(SRC).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return "aerial_sls" + (f".{'.'.join(parts)}" if parts else "")


MODULE_PATHS = {_module_name(path): path for path in SRC.rglob("*.py")}
KNOWN_MODULES = set(MODULE_PATHS)

LAYERS = {
    "runtime": 0,
    "frame": 0,
    "sim_params": 0,
    "shared": 1,
    "geometry": 2,
    "harq": 2,
    "link_adaptation": 2.5,
    "memory": 2,
    "phy": 2,
    "report": 2,
    "traffic": 2,
    "feedback": 3,
    "results": 3,
    "channel": 4,
    "state": 4,
    "receiver": 5,
    "scheduler": 5,
    "sim": 6,
    "engine": 7,
    "api": 8,
    "loader": 9,
    "cli": 10,
}


def _is_type_checking(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id == "TYPE_CHECKING") or (
        isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"
    )


class _RuntimeImports(ast.NodeVisitor):
    def __init__(self) -> None:
        self.nodes: list[ast.Import | ast.ImportFrom] = []

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking(node.test):
            for child in node.orelse:
                self.visit(child)
            return
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        self.nodes.append(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.nodes.append(node)


def _resolved_imports(source: str, node: ast.Import | ast.ImportFrom) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names if alias.name.startswith("aerial_sls")]

    if node.level:
        source_path = MODULE_PATHS[source]
        anchor = source.split(".") if source_path.name == "__init__.py" else source.split(".")[:-1]
        if node.level > 1:
            anchor = anchor[: -(node.level - 1)]
        base = ".".join(anchor + ((node.module or "").split(".") if node.module else []))
    else:
        base = node.module or ""
    if not base.startswith("aerial_sls"):
        return []
    return [
        candidate if (candidate := f"{base}.{alias.name}") in KNOWN_MODULES else base
        for alias in node.names
    ]


def _runtime_package_edges() -> set[tuple[str, str]]:
    """Return (importer, imported) top-level runtime edges under aerial_sls."""
    edges = set()
    for source, path in MODULE_PATHS.items():
        if source == "aerial_sls":
            continue
        visitor = _RuntimeImports()
        visitor.visit(ast.parse(path.read_text(encoding="utf-8")))
        for node in visitor.nodes:
            for imported in _resolved_imports(source, node):
                while imported not in KNOWN_MODULES and imported.startswith("aerial_sls."):
                    imported = imported.rsplit(".", 1)[0]
                if imported not in KNOWN_MODULES or imported == "aerial_sls":
                    continue
                source_top = source.split(".")[1]
                imported_top = imported.split(".")[1]
                if source_top != imported_top:
                    edges.add((source_top, imported_top))
    return edges


def _contains_backend(parts: Sequence[str]) -> bool:
    return any(
        parts[index : index + 2] == ["channel", backend]
        for backend in BACKENDS
        for index in range(len(parts) - 1)
    )


def _backend_import(node: ast.AST) -> str | None:
    if isinstance(node, ast.Import):
        return next(
            (name.name for name in node.names if _contains_backend(name.name.split("."))), None
        )
    if not isinstance(node, ast.ImportFrom):
        return None

    parts = (node.module or "").split(".")
    if _contains_backend(parts):
        return node.module
    if parts and parts[-1] == "channel":
        return next((name.name for name in node.names if name.name in BACKENDS), None)
    return None


def _is_static_export_list(node: ast.expr | None) -> bool:
    return isinstance(node, (ast.List, ast.Tuple)) and all(
        isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.elts
    )


def _is_declarative_initializer_statement(node: ast.stmt, *, first: bool) -> bool:
    if first and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        return isinstance(node.value.value, str)
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return True
    if isinstance(node, ast.Assign):
        return _is_static_export_list(node.value) and all(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        )
    return (
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "__all__"
        and _is_static_export_list(node.value)
    )


def test_package_initializers_are_declarative() -> None:
    offenders = []
    for path in SRC.rglob("__init__.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        offenders.extend(
            f"{path.relative_to(SRC)}:{node.lineno} contains {type(node).__name__}"
            for index, node in enumerate(tree.body)
            if not _is_declarative_initializer_statement(node, first=index == 0)
        )
    assert not offenders, "\n".join(offenders)


def test_declarative_initializer_guard_rejects_executable_exports() -> None:
    for source in ("__all__ = build_exports()", "__all__: list[str] = build_exports()"):
        statement = ast.parse(source).body[0]
        assert not _is_declarative_initializer_statement(statement, first=True)


def test_only_channel_modules_import_backend_packages() -> None:
    offenders = []
    for path in SRC.rglob("*.py"):
        if "channel" in path.relative_to(SRC).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        offenders.extend(
            f"{path.relative_to(SRC)} imports {imported}"
            for node in ast.walk(tree)
            if (imported := _backend_import(node))
        )
    assert not offenders, "\n".join(offenders)


def test_sim_params_is_an_aerial_sls_leaf() -> None:
    edges = _runtime_package_edges()
    assert all(importer != "sim_params" for importer, _imported in edges)


def test_runtime_imports_follow_declared_layers() -> None:
    edges = _runtime_package_edges()
    missing = sorted({node for edge in edges for node in edge} - LAYERS.keys())
    assert not missing, f"unclassified architecture nodes: {missing}"
    violations = sorted(
        (source, target) for source, target in edges if LAYERS[source] <= LAYERS[target]
    )
    assert not violations, "\n".join(
        f"{source} (L{LAYERS[source]}) -> {target} (L{LAYERS[target]})"
        for source, target in violations
    )
