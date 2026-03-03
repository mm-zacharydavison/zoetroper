"""Tests for polar coordinate transformation."""

import math

import cv2
import numpy as np
import pytest

from polar_warp import polar_warp_frame


class TestPolarWarp:
    def test_output_shape_matches_canvas(self):
        frame = np.full((100, 100), 128, dtype=np.uint8)
        canvas_size = 500
        result = polar_warp_frame(
            frame,
            canvas_size=canvas_size,
            inner_radius=50,
            outer_radius=200,
            angle_start=0,
            angle_end=60,
        )
        assert result.shape == (canvas_size, canvas_size)

    def test_output_shape_color(self):
        frame = np.full((100, 100, 3), 128, dtype=np.uint8)
        canvas_size = 500
        result = polar_warp_frame(
            frame,
            canvas_size=canvas_size,
            inner_radius=50,
            outer_radius=200,
            angle_start=0,
            angle_end=60,
        )
        assert result.shape == (canvas_size, canvas_size, 3)

    def test_pixels_only_in_wedge_region(self):
        """Non-zero pixels should only appear within the wedge sector."""
        frame = np.full((100, 100), 255, dtype=np.uint8)
        canvas_size = 400
        center = canvas_size // 2
        inner_r = 50
        outer_r = 180
        angle_start = 0
        angle_end = 90

        result = polar_warp_frame(
            frame,
            canvas_size=canvas_size,
            inner_radius=inner_r,
            outer_radius=outer_r,
            angle_start=angle_start,
            angle_end=angle_end,
        )

        # Check that non-zero pixels are within the expected radial range
        ys, xs = np.nonzero(result)
        if len(ys) == 0:
            pytest.fail("No pixels were drawn in the wedge")

        dists = np.sqrt((xs - center) ** 2 + (ys - center) ** 2)
        # Allow 2px tolerance for interpolation at boundaries
        assert dists.min() >= inner_r - 2, (
            f"Pixels found inside inner radius: min dist = {dists.min()}"
        )
        assert dists.max() <= outer_r + 2, (
            f"Pixels found outside outer radius: max dist = {dists.max()}"
        )

    def test_wedge_angle_coverage(self):
        """Pixels should span approximately the correct angular range."""
        frame = np.full((100, 100), 255, dtype=np.uint8)
        canvas_size = 400
        center = canvas_size // 2
        angle_start = 45
        angle_end = 135

        result = polar_warp_frame(
            frame,
            canvas_size=canvas_size,
            inner_radius=50,
            outer_radius=180,
            angle_start=angle_start,
            angle_end=angle_end,
        )

        ys, xs = np.nonzero(result)
        angles = np.degrees(np.arctan2(ys - center, xs - center)) % 360

        # Angles should be within the expected range (with some tolerance)
        # Convert to the same coordinate system
        min_angle = angles.min()
        max_angle = angles.max()

        # The angular span should be roughly 90 degrees
        angular_span = max_angle - min_angle
        if angular_span > 180:
            # Handle wrap-around
            angular_span = 360 - angular_span
        assert angular_span > 70, (
            f"Angular span too narrow: {angular_span:.1f}° (expected ~90°)"
        )
        assert angular_span < 110, (
            f"Angular span too wide: {angular_span:.1f}° (expected ~90°)"
        )

    def test_white_frame_fills_wedge(self):
        """A white input frame should produce non-zero pixels across the whole wedge."""
        frame = np.full((100, 100), 255, dtype=np.uint8)
        canvas_size = 400

        result = polar_warp_frame(
            frame,
            canvas_size=canvas_size,
            inner_radius=50,
            outer_radius=180,
            angle_start=0,
            angle_end=90,
        )

        # Should have a substantial number of non-zero pixels
        nonzero_count = np.count_nonzero(result)
        total = canvas_size * canvas_size
        assert nonzero_count > total * 0.05, (
            f"Only {nonzero_count} non-zero pixels out of {total}"
        )

    def test_black_frame_produces_all_zeros(self):
        """A black input frame should produce an all-zero output."""
        frame = np.zeros((100, 100), dtype=np.uint8)
        canvas_size = 400

        result = polar_warp_frame(
            frame,
            canvas_size=canvas_size,
            inner_radius=50,
            outer_radius=180,
            angle_start=0,
            angle_end=90,
        )

        assert np.all(result == 0)

    def test_different_angles_produce_different_outputs(self):
        """Two wedges at different angles should not overlap."""
        frame = np.full((100, 100), 255, dtype=np.uint8)
        canvas_size = 400

        result1 = polar_warp_frame(
            frame,
            canvas_size=canvas_size,
            inner_radius=50,
            outer_radius=180,
            angle_start=0,
            angle_end=90,
        )
        result2 = polar_warp_frame(
            frame,
            canvas_size=canvas_size,
            inner_radius=50,
            outer_radius=180,
            angle_start=180,
            angle_end=270,
        )

        # They should be different images
        assert not np.array_equal(result1, result2)

        # They should not overlap (both nonzero at same pixel)
        overlap = np.logical_and(result1 > 0, result2 > 0)
        overlap_count = np.count_nonzero(overlap)
        total_nonzero = np.count_nonzero(result1) + np.count_nonzero(result2)
        # Allow tiny overlap at boundaries from interpolation
        assert overlap_count < total_nonzero * 0.01, (
            f"Too much overlap: {overlap_count} pixels"
        )

    def test_radial_mapping_inner_is_bottom_of_frame(self):
        """The bottom of the source frame should map to the inner radius."""
        # Frame with bottom row white, rest black
        frame = np.zeros((100, 100), dtype=np.uint8)
        frame[95:, :] = 255  # Bottom 5 rows white

        canvas_size = 400
        center = canvas_size // 2
        inner_r = 60
        outer_r = 180

        result = polar_warp_frame(
            frame,
            canvas_size=canvas_size,
            inner_radius=inner_r,
            outer_radius=outer_r,
            angle_start=0,
            angle_end=90,
        )

        # Non-zero pixels should be near the inner radius
        ys, xs = np.nonzero(result)
        if len(ys) > 0:
            dists = np.sqrt((xs - center) ** 2 + (ys - center) ** 2)
            mean_dist = dists.mean()
            # The mean distance should be closer to inner radius than outer
            mid_radius = (inner_r + outer_r) / 2
            assert mean_dist < mid_radius, (
                f"Mean distance {mean_dist:.1f} should be < midpoint {mid_radius:.1f}"
            )
