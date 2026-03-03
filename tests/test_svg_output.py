"""Tests for SVG output generation."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from svg_output import generate_svg


class TestGenerateSVG:
    def _make_disc(self, canvas_size=400, channels=None):
        if channels:
            return np.full((canvas_size, canvas_size, channels), 128, dtype=np.uint8)
        return np.full((canvas_size, canvas_size), 128, dtype=np.uint8)

    def _make_bw_frames(self, n=6):
        frames = []
        for _ in range(n):
            f = np.zeros((100, 100), dtype=np.uint8)
            f[:50, :50] = 255
            frames.append(f)
        return frames

    def test_returns_valid_svg_string(self):
        svg = generate_svg(
            disc=self._make_disc(),
            frames=self._make_bw_frames(),
            style="bw",
            diameter_mm=100,
            inner_radius_mm=10,
            num_frames=6,
        )
        assert svg.startswith("<?xml") or svg.startswith("<svg")
        assert "</svg>" in svg

    def test_svg_parses_as_xml(self):
        svg = generate_svg(
            disc=self._make_disc(),
            frames=self._make_bw_frames(),
            style="bw",
            diameter_mm=100,
            inner_radius_mm=10,
            num_frames=6,
        )
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")

    def test_svg_has_correct_dimensions_mm(self):
        svg = generate_svg(
            disc=self._make_disc(),
            frames=self._make_bw_frames(),
            style="bw",
            diameter_mm=100,
            inner_radius_mm=10,
            num_frames=6,
        )
        root = ET.fromstring(svg)
        assert root.attrib["width"] == "100mm"
        assert root.attrib["height"] == "100mm"

    def test_svg_has_outer_circle(self):
        svg = generate_svg(
            disc=self._make_disc(),
            frames=self._make_bw_frames(),
            style="bw",
            diameter_mm=100,
            inner_radius_mm=10,
            num_frames=6,
        )
        assert "<circle" in svg

    def test_svg_has_inner_circle(self):
        svg = generate_svg(
            disc=self._make_disc(),
            frames=self._make_bw_frames(),
            style="bw",
            diameter_mm=100,
            inner_radius_mm=10,
            num_frames=6,
        )
        # Should have at least 2 circles (inner + outer)
        circle_count = svg.count("<circle")
        assert circle_count >= 2

    def test_bw_style_uses_paths(self):
        svg = generate_svg(
            disc=self._make_disc(),
            frames=self._make_bw_frames(),
            style="bw",
            diameter_mm=100,
            inner_radius_mm=10,
            num_frames=6,
        )
        # BW mode should have vector paths from contour tracing
        assert "<path" in svg

    def test_raster_style_uses_images(self):
        svg = generate_svg(
            disc=self._make_disc(channels=3),
            frames=[np.full((100, 100, 3), 128, dtype=np.uint8) for _ in range(6)],
            style="color",
            diameter_mm=100,
            inner_radius_mm=10,
            num_frames=6,
        )
        assert "<image" in svg or "xlink:href" in svg

    def test_svg_file_write(self, tmp_dir):
        svg = generate_svg(
            disc=self._make_disc(),
            frames=self._make_bw_frames(),
            style="bw",
            diameter_mm=100,
            inner_radius_mm=10,
            num_frames=6,
        )
        path = tmp_dir / "test.svg"
        path.write_text(svg)
        assert path.exists()
        assert path.stat().st_size > 0
