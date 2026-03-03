"""Tests for PNG output generation."""

import numpy as np
import pytest
from PIL import Image

from png_output import generate_png


class TestGeneratePNG:
    def _make_disc(self, canvas_size=400, channels=None):
        if channels:
            return np.full((canvas_size, canvas_size, channels), 128, dtype=np.uint8)
        return np.full((canvas_size, canvas_size), 128, dtype=np.uint8)

    def test_returns_pil_image(self):
        img = generate_png(
            disc=self._make_disc(),
            diameter_mm=100,
            inner_radius_mm=10,
            dpi=300,
        )
        assert isinstance(img, Image.Image)

    def test_correct_size_at_300_dpi(self):
        # 100mm at 300 DPI = 100 / 25.4 * 300 ≈ 1181 pixels
        img = generate_png(
            disc=self._make_disc(),
            diameter_mm=100,
            inner_radius_mm=10,
            dpi=300,
        )
        expected_px = round(100 / 25.4 * 300)
        assert abs(img.width - expected_px) <= 1
        assert abs(img.height - expected_px) <= 1

    def test_has_alpha_channel(self):
        img = generate_png(
            disc=self._make_disc(),
            diameter_mm=100,
            inner_radius_mm=10,
            dpi=300,
        )
        assert img.mode == "RGBA"

    def test_center_hole_is_transparent(self):
        canvas_size = 400
        disc = np.full((canvas_size, canvas_size), 200, dtype=np.uint8)
        # Clear center
        center = canvas_size // 2
        y, x = np.ogrid[:canvas_size, :canvas_size]
        mask = (x - center) ** 2 + (y - center) ** 2 < 40**2
        disc[mask] = 0

        img = generate_png(
            disc=disc,
            diameter_mm=100,
            inner_radius_mm=10,
            dpi=300,
        )
        # Check center pixel is transparent
        center_px = img.width // 2
        _, _, _, a = img.getpixel((center_px, center_px))
        assert a == 0, "Center should be transparent"

    def test_file_write(self, tmp_dir):
        img = generate_png(
            disc=self._make_disc(),
            diameter_mm=100,
            inner_radius_mm=10,
            dpi=300,
        )
        path = tmp_dir / "test.png"
        img.save(str(path))
        assert path.exists()
        assert path.stat().st_size > 0

    def test_color_disc_output(self):
        img = generate_png(
            disc=self._make_disc(channels=3),
            diameter_mm=100,
            inner_radius_mm=10,
            dpi=300,
        )
        assert isinstance(img, Image.Image)
        assert img.mode == "RGBA"

    def test_outer_area_is_transparent(self):
        canvas_size = 400
        disc = np.full((canvas_size, canvas_size), 200, dtype=np.uint8)
        img = generate_png(
            disc=disc,
            diameter_mm=100,
            inner_radius_mm=10,
            dpi=300,
        )
        # Corner pixel should be transparent
        _, _, _, a = img.getpixel((0, 0))
        assert a == 0, "Corner should be transparent"

    def test_smooth_alpha_at_disc_edge(self):
        """Coverage mask edges should produce anti-aliased alpha, not jagged binary.

        When the coverage mask is resized with INTER_AREA instead of
        INTER_NEAREST, the disc boundary should have intermediate alpha
        values (not just 0 and 255).
        """
        canvas_size = 400
        disc = np.full((canvas_size, canvas_size), 200, dtype=np.uint8)

        # Annular coverage mask
        mask = np.zeros((canvas_size, canvas_size), dtype=bool)
        y, x = np.ogrid[:canvas_size, :canvas_size]
        center = canvas_size // 2
        dist_sq = (x - center) ** 2 + (y - center) ** 2
        mask[(dist_sq <= 190**2) & (dist_sq >= 40**2)] = True

        img = generate_png(
            disc=disc,
            diameter_mm=100,
            inner_radius_mm=10,
            dpi=300,
            coverage_mask=mask,
        )

        alpha = np.array(img)[:, :, 3]
        unique_alpha = set(np.unique(alpha))
        intermediate = {v for v in unique_alpha if 0 < v < 255}
        assert len(intermediate) > 0, (
            f"Expected intermediate alpha values at disc edge, "
            f"got only: {sorted(unique_alpha)}"
        )
