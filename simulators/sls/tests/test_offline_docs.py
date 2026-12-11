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

"""Portable documentation build checks."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
from shutil import copyfile
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[1]


class _SourceDetailsParser(HTMLParser):
    """Collect source-code disclosure sections from rendered documentation."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[tuple[dict[str, str | None], str]] = []
        self._attributes: dict[str, str | None] | None = None
        self._content: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if tag == "details" and "mkdocstrings-source" in classes:
            self._attributes = attributes
            self._content = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "details" and self._attributes is not None:
            self.blocks.append((self._attributes, "".join(self._content)))
            self._attributes = None
            self._content = []

    def handle_data(self, data: str) -> None:
        if self._attributes is not None:
            self._content.append(data)


def _source_details(page: Path) -> list[tuple[dict[str, str | None], str]]:
    parser = _SourceDetailsParser()
    parser.feed(page.read_text(encoding="utf-8"))
    return parser.blocks


class _RenderedPageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.images = []
        self.scripts = []
        self.ids = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if attributes.get("id"):
            self.ids.add(attributes["id"])
        if tag == "img":
            self.images.append(attributes)
        elif tag == "script" and attributes.get("src"):
            self.scripts.append(attributes["src"])


def test_rendered_guide_diagrams_have_accessible_assets_and_zoom_script(offline_site: Path) -> None:
    diagrams = []
    namespace = {"svg": "http://www.w3.org/2000/svg"}
    for page in (offline_site / "guide").glob("*.html"):
        parsed = _RenderedPageParser()
        parsed.feed(page.read_text(encoding="utf-8"))
        images = [image for image in parsed.images if image.get("src", "").endswith(".svg")]
        if not images:
            continue
        scripts = [script for script in parsed.scripts if script.endswith("/diagram-zoom.js")]
        assert scripts and all((page.parent / script).is_file() for script in scripts)
        for image in images:
            assert image.get("alt", "").strip()
            asset = (page.parent / image["src"]).resolve()
            assert asset.is_relative_to(offline_site)
            root = ElementTree.parse(asset).getroot()
            assert root.attrib.get("role") == "img"
            assert len(root.attrib["viewBox"].split()) == 4
            for tag in ("title", "desc"):
                element = root.find(f"svg:{tag}", namespace)
                assert element is not None and (element.text or "").strip()
            diagrams.append(asset)
    assert diagrams


@pytest.mark.parametrize(
    ("module", "symbol"),
    [
        ("engine", "validate_run_config"),
        ("frame", "normalize_tdd_pattern"),
        ("loader", "load_blocks"),
        ("memory", "estimate_run_memory"),
        ("report", "basic_stats"),
        ("sim_params", "SimParams"),
        ("harq", "ChaseHarq"),
    ],
)
def test_rendered_developer_reference_exposes_runtime_symbols(
    offline_site: Path, module: str, symbol: str
) -> None:
    page = offline_site / "reference" / f"{module}.html"
    parsed = _RenderedPageParser()
    parsed.feed(page.read_text(encoding="utf-8"))

    assert f"aerial_sls.{module}.{symbol}" in parsed.ids


@pytest.fixture(scope="module")
def offline_site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    build = pytest.importorskip("mkdocs.commands.build").build
    load_config = pytest.importorskip("mkdocs.config").load_config
    site_dir = tmp_path_factory.mktemp("offline-site") / "site"
    with pytest.MonkeyPatch.context() as env:
        env.setenv("MKDOCS_OFFLINE", "true")
        env.setenv("MKDOCS_NAV", "navigation.top")
        config = load_config(
            str(ROOT / "mkdocs.yml"),
            site_dir=str(site_dir),
            strict=True,
        )

    build(config)
    for filename in ("LICENSE.txt", "README.md", "THIRD_PARTY_NOTICES.md"):
        copyfile(ROOT / filename, site_dir / filename)
    assert "navigation.instant" not in config.theme["features"]
    return site_dir


def test_offline_release_includes_legal_files_and_retains_asset_notices(offline_site: Path) -> None:
    """Portable releases carry legal files and retain upstream asset notices."""
    for filename in ("LICENSE.txt", "README.md", "THIRD_PARTY_NOTICES.md"):
        assert (offline_site / filename).read_bytes() == (ROOT / filename).read_bytes()
    index = (offline_site / "index.html").read_text(encoding="utf-8")
    assert 'href="project-license.html"' in index
    assert 'href="third-party-notices.html"' in index
    soup = pytest.importorskip("bs4").BeautifulSoup
    license_page = soup((offline_site / "project-license.html").read_text(), "html.parser")
    assert (ROOT / "LICENSE.txt").read_text().rstrip() in license_page.get_text()
    notices_page = soup((offline_site / "third-party-notices.html").read_text(), "html.parser")
    assert "Copyright (c) 2016-2025 Martin Donath" in notices_page.get_text()
    assert "NON-INFRINGEMENT" in notices_page.get_text()
    assert "Licensing &amp; notices" not in index
    assert not (offline_site / "legal").exists()
    bundle = next((offline_site / "assets" / "javascripts").glob("bundle.*.min.js"))
    assert "Licensed MIT © Zeno Rocha" in bundle.read_text(encoding="utf-8")
    worker = next((offline_site / "assets" / "javascripts" / "workers").glob("search.*.min.js"))
    assert "Copyright (C) 2020 Oliver Nightingale" in worker.read_text(encoding="utf-8")
    assert "Permission is hereby granted" in index


@pytest.mark.parametrize("offline", [None, "false", "true"])
def test_offline_mode_is_opt_in(monkeypatch: pytest.MonkeyPatch, offline: str | None) -> None:
    """The main configuration enables portable assets only when requested."""
    load_config = pytest.importorskip("mkdocs.config").load_config
    if offline is None:
        monkeypatch.delenv("MKDOCS_OFFLINE", raising=False)
    else:
        monkeypatch.setenv("MKDOCS_OFFLINE", offline)
    monkeypatch.delenv("MKDOCS_NAV", raising=False)
    if offline == "true":
        monkeypatch.setenv("MKDOCS_NAV", "navigation.top")
    config = load_config(str(ROOT / "mkdocs.yml"), strict=True)
    assert config.plugins["material/offline"].config.enabled is (offline == "true")
    assert config.plugins["material/privacy"].config.enabled is (offline == "true")
    config = config.plugins.on_config(config)
    assert ("navigation.instant" in config.theme["features"]) is (offline != "true")
    assert config.use_directory_urls is (offline != "true")
    assert not config.hooks


def test_offline_build_uses_direct_html_links_and_local_assets(offline_site: Path) -> None:
    """Build a site that can be navigated after extracting it from a ZIP."""
    site_dir = offline_site

    index = (site_dir / "index.html").read_text(encoding="utf-8")
    profiling = (site_dir / "performance" / "profiling.html").read_text(encoding="utf-8")
    assert 'href="quickstart.html"' in index
    assert 'href="guide/simulation.html"' in index
    assert (
        'href="https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/simulators/sls"'
        in index
    )
    assert (site_dir / "search" / "search_index.js").is_file()
    assert "Complete active slot" in profiling
    assert 'src="../img/complete-run-breakdown.svg"' in profiling
    assert 'src="../img/active-slot-server.svg"' in profiling
    assert 'src="../img/active-slot-laptop.svg"' in profiling
    assert 'href="../assets/stylesheets/main.' in profiling
    assert (site_dir / "img" / "complete-run-breakdown.svg").is_file()
    assert (site_dir / "img" / "active-slot-server.svg").is_file()
    assert (site_dir / "img" / "active-slot-laptop.svg").is_file()


def test_api_references_offer_collapsed_source_sections(offline_site: Path) -> None:
    """Public classes and developer functions expose source on demand."""
    public_blocks = _source_details(offline_site / "reference" / "public.html")
    developer_blocks = _source_details(offline_site / "reference" / "sim.html")
    assert any(
        "def plot_channel_slot" in content and "class Simulation" not in content
        for _, content in public_blocks
    )
    assert any("def run_downlink_slot" in content for _, content in developer_blocks)
    assert all("open" not in attributes for attributes, _ in public_blocks + developer_blocks)
