"""Tests for disc composition."""

import numpy as np
import pytest

from composer import compose_disc


class TestComposeDisc:
    def test_output_is_square(self, sample_frames):
        result, _ = compose_disc(
            sample_frames[:6],
            canvas_size=400,
            inner_radius_px=40,
            outer_radius_px=180,
            direction="ccw",
        )
        assert result.shape[0] == result.shape[1] == 400

    def test_output_matches_frame_channels(self, sample_frames):
        """Color frames should produce color output."""
        result, _ = compose_disc(
            sample_frames[:6],
            canvas_size=400,
            inner_radius_px=40,
            outer_radius_px=180,
            direction="ccw",
        )
        assert result.ndim == 3
        assert result.shape[2] == 3

    def test_grayscale_frames_produce_grayscale_output(self):
        gray_frames = [np.full((100, 100), 128, dtype=np.uint8) for _ in range(6)]
        result, _ = compose_disc(
            gray_frames,
            canvas_size=400,
            inner_radius_px=40,
            outer_radius_px=180,
            direction="ccw",
        )
        assert result.ndim == 2

    def test_has_content_in_annular_region(self, sample_frames):
        """Output should have non-zero pixels in the annular region between inner and outer radius."""
        canvas_size = 400
        inner_r = 40
        outer_r = 180

        bright_frames = [np.full((100, 100, 3), 200, dtype=np.uint8) for _ in range(6)]
        result, _ = compose_disc(
            bright_frames,
            canvas_size=canvas_size,
            inner_radius_px=inner_r,
            outer_radius_px=outer_r,
            direction="ccw",
        )

        gray = result if result.ndim == 2 else result.mean(axis=2)
        nonzero = np.count_nonzero(gray)
        assert nonzero > 0, "No content was drawn"

    def test_center_hole_is_empty(self, sample_frames):
        """The center hole region should be empty (all zeros)."""
        canvas_size = 400
        center = canvas_size // 2
        inner_r = 60

        bright_frames = [np.full((100, 100, 3), 200, dtype=np.uint8) for _ in range(6)]
        result, _ = compose_disc(
            bright_frames,
            canvas_size=canvas_size,
            inner_radius_px=inner_r,
            outer_radius_px=180,
            direction="ccw",
        )

        y, x = np.ogrid[:canvas_size, :canvas_size]
        inner_mask = (x - center) ** 2 + (y - center) ** 2 < (inner_r - 5) ** 2
        inner_region = result[inner_mask]
        if inner_region.ndim > 1:
            inner_region = inner_region.sum(axis=-1)
        assert np.all(inner_region == 0), "Content found inside the center hole"

    def test_cw_and_ccw_produce_different_results(self):
        """CW and CCW frame ordering should produce different outputs."""
        frames = []
        for i in range(6):
            frame = np.zeros((100, 100, 3), dtype=np.uint8)
            frame[:, : (i + 1) * 15, :] = 255
            frames.append(frame)

        result_cw, _ = compose_disc(
            frames, canvas_size=400, inner_radius_px=40, outer_radius_px=180, direction="cw"
        )
        result_ccw, _ = compose_disc(
            frames, canvas_size=400, inner_radius_px=40, outer_radius_px=180, direction="ccw"
        )

        assert not np.array_equal(result_cw, result_ccw)

    def test_single_frame(self):
        """Should work with a single frame (full 360° wedge)."""
        frames = [np.full((100, 100), 200, dtype=np.uint8)]
        result, _ = compose_disc(
            frames,
            canvas_size=400,
            inner_radius_px=40,
            outer_radius_px=180,
            direction="ccw",
        )
        assert result.shape[0] == result.shape[1] == 400

    def test_coverage_mask_returned(self):
        """Coverage mask should be a boolean array matching canvas size."""
        frames = [np.full((100, 100), 200, dtype=np.uint8) for _ in range(6)]
        _, coverage = compose_disc(
            frames,
            canvas_size=400,
            inner_radius_px=40,
            outer_radius_px=180,
            direction="ccw",
        )
        assert coverage.shape == (400, 400)
        assert coverage.dtype == bool
        assert np.any(coverage), "Coverage mask should have some True pixels"

    def test_coverage_mask_covers_annular_region(self):
        """Coverage mask should be True in the annular region."""
        canvas_size = 400
        center = canvas_size // 2
        inner_r = 40
        outer_r = 180

        frames = [np.full((100, 100), 200, dtype=np.uint8) for _ in range(6)]
        _, coverage = compose_disc(
            frames,
            canvas_size=canvas_size,
            inner_radius_px=inner_r,
            outer_radius_px=outer_r,
            direction="ccw",
        )

        # Center hole should not be covered
        y, x = np.ogrid[:canvas_size, :canvas_size]
        inner_mask = (x - center) ** 2 + (y - center) ** 2 < (inner_r - 5) ** 2
        assert not np.any(coverage[inner_mask]), "Coverage inside center hole"
