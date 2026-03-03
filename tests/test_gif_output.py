"""Unit tests for animated GIF preview output."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gif_output import generate_gif, save_gif


@pytest.fixture
def grayscale_disc():
    """A 200x200 grayscale disc with a recognizable pattern."""
    disc = np.zeros((200, 200), dtype=np.uint8)
    # Draw a white wedge in one sector so rotation is visible
    disc[0:100, 90:110] = 255
    return disc


@pytest.fixture
def color_disc():
    """A 200x200 BGR color disc with a recognizable pattern."""
    disc = np.zeros((200, 200, 3), dtype=np.uint8)
    # Red wedge on left
    disc[0:100, 90:110] = (0, 0, 255)
    return disc


@pytest.fixture
def coverage_mask():
    """A 200x200 boolean coverage mask (annular region)."""
    mask = np.zeros((200, 200), dtype=bool)
    y, x = np.ogrid[:200, :200]
    dist_sq = (x - 100) ** 2 + (y - 100) ** 2
    mask[(dist_sq <= 95**2) & (dist_sq >= 20**2)] = True
    return mask


class TestGenerateGif:
    def test_returns_correct_frame_count(self, grayscale_disc, coverage_mask):
        frames, _ = generate_gif(grayscale_disc, coverage_mask, num_frames=12)
        assert len(frames) == 12

    def test_frames_are_pil_images(self, grayscale_disc, coverage_mask):
        frames, _ = generate_gif(grayscale_disc, coverage_mask, num_frames=6)
        for frame in frames:
            assert isinstance(frame, Image.Image)

    def test_frames_are_rgba(self, grayscale_disc, coverage_mask):
        frames, _ = generate_gif(grayscale_disc, coverage_mask, num_frames=6)
        for frame in frames:
            assert frame.mode == "RGBA"

    def test_frame_dimensions_match_gif_size(self, grayscale_disc, coverage_mask):
        frames, _ = generate_gif(
            grayscale_disc, coverage_mask, num_frames=6, gif_size=320,
        )
        for frame in frames:
            assert frame.size == (320, 320)

    def test_default_gif_size_480(self, grayscale_disc, coverage_mask):
        frames, _ = generate_gif(grayscale_disc, coverage_mask, num_frames=4)
        for frame in frames:
            assert frame.size == (480, 480)

    def test_timing_33rpm_18frames(self, grayscale_disc, coverage_mask):
        """At 33.33 RPM with 18 frames: rps=0.5555, anim_fps=10, duration=100ms."""
        _, duration_ms = generate_gif(
            grayscale_disc, coverage_mask, num_frames=18, rpm=33.33,
        )
        assert duration_ms == 100

    def test_timing_45rpm_18frames(self, grayscale_disc, coverage_mask):
        """At 45 RPM with 18 frames: rps=0.75, anim_fps=13.5, duration≈74ms."""
        _, duration_ms = generate_gif(
            grayscale_disc, coverage_mask, num_frames=18, rpm=45,
        )
        assert duration_ms == 74

    def test_minimum_duration_floor_20ms(self, grayscale_disc, coverage_mask):
        """Frame duration should never go below 20ms (GIF spec floor)."""
        _, duration_ms = generate_gif(
            grayscale_disc, coverage_mask, num_frames=2, rpm=33.33,
        )
        # rps=0.555, anim_fps=1.11, duration=900ms — this won't trigger floor
        # Use a case that would trigger it: many frames, high RPM
        _, duration_ms = generate_gif(
            grayscale_disc, coverage_mask, num_frames=18, rpm=6000,
        )
        assert duration_ms == 20

    def test_frames_differ_from_rotation(self, grayscale_disc, coverage_mask):
        """Each frame should be different due to rotation."""
        frames, _ = generate_gif(grayscale_disc, coverage_mask, num_frames=6)
        # Compare first and second frame pixel data — they should differ
        arr0 = np.array(frames[0])
        arr1 = np.array(frames[1])
        assert not np.array_equal(arr0, arr1)

    def test_color_disc_support(self, color_disc, coverage_mask):
        """Should handle 3-channel BGR discs correctly."""
        frames, _ = generate_gif(color_disc, coverage_mask, num_frames=6)
        assert len(frames) == 6
        for frame in frames:
            assert frame.mode == "RGBA"

    def test_single_frame_edge_case(self, grayscale_disc, coverage_mask):
        """Single frame should produce a list with one image."""
        frames, duration_ms = generate_gif(
            grayscale_disc, coverage_mask, num_frames=1,
        )
        assert len(frames) == 1
        assert isinstance(frames[0], Image.Image)

    def test_no_dark_fringe_at_disc_edge(self):
        """Rotation should not bleed transparent-black into disc edge pixels.

        A white disc rotated with BICUBIC can pull in (0,0,0,0) from the
        transparent surround, creating dark halos when composited on white.
        With premultiplied alpha rotation, edge pixels with partial alpha
        should still have bright RGB, not dark values pulled from (0,0,0,0).
        """
        size = 200
        disc = np.full((size, size, 3), 255, dtype=np.uint8)  # white BGR

        mask = np.zeros((size, size), dtype=bool)
        y, x = np.ogrid[:size, :size]
        dist_sq = (x - size // 2) ** 2 + (y - size // 2) ** 2
        mask[(dist_sq <= 90**2) & (dist_sq >= 20**2)] = True

        frames, _ = generate_gif(disc, mask, num_frames=12, gif_size=240)

        # After BICUBIC rotation, edge pixels have intermediate alpha.
        # Without premultiplied alpha, those pixels have dark RGB from
        # blending with (0,0,0,0). Check that semi-transparent edge pixels
        # keep bright RGB values.
        for frame in frames[1:4]:
            arr = np.array(frame)
            alpha = arr[:, :, 3]
            # Find pixels with partial transparency (the rotated edge)
            edge_mask = (alpha > 10) & (alpha < 245)
            if not edge_mask.any():
                continue
            edge_rgb = arr[edge_mask, :3]
            mean_brightness = edge_rgb.mean()
            assert mean_brightness > 200, (
                f"Dark fringe detected: mean RGB at semi-transparent edge = "
                f"{mean_brightness:.1f} (expected >200)"
            )

    def test_smooth_alpha_at_disc_edge(self):
        """Alpha at the disc boundary should have intermediate values.

        With distance-based anti-aliasing at the circular edge, coverage
        pixels near the disc boundary should get intermediate alpha.
        """
        size = 200
        disc = np.full((size, size, 3), 128, dtype=np.uint8)

        # Coverage mask extending to the full image edge so it overlaps
        # with the disc boundary anti-aliasing ring
        mask = np.zeros((size, size), dtype=bool)
        y, x = np.ogrid[:size, :size]
        dist_sq = (x - size // 2) ** 2 + (y - size // 2) ** 2
        mask[(dist_sq <= 99**2) & (dist_sq >= 20**2)] = True

        frames, _ = generate_gif(disc, mask, num_frames=4, gif_size=240)

        # Collect all alpha values from the first frame
        arr = np.array(frames[0])
        alpha = arr[:, :, 3]
        unique_alpha = set(np.unique(alpha))
        # There should be values between 0 and 255 (anti-aliased disc edge)
        intermediate = {v for v in unique_alpha if 0 < v < 255}
        assert len(intermediate) > 0, (
            f"Expected intermediate alpha values at disc edge, "
            f"got only: {sorted(unique_alpha)}"
        )


class TestSaveGif:
    def test_save_creates_file(self, grayscale_disc, coverage_mask):
        frames, duration_ms = generate_gif(
            grayscale_disc, coverage_mask, num_frames=4,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.gif"
            save_gif(frames, duration_ms, str(path))
            assert path.exists()
            assert path.stat().st_size > 0

    def test_saved_gif_is_readable(self, grayscale_disc, coverage_mask):
        frames, duration_ms = generate_gif(
            grayscale_disc, coverage_mask, num_frames=4,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.gif"
            save_gif(frames, duration_ms, str(path))
            img = Image.open(str(path))
            assert img.format == "GIF"

    def test_saved_gif_has_correct_frame_count(self, grayscale_disc, coverage_mask):
        frames, duration_ms = generate_gif(
            grayscale_disc, coverage_mask, num_frames=6,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.gif"
            save_gif(frames, duration_ms, str(path))
            img = Image.open(str(path))
            # Count frames by seeking
            count = 0
            try:
                while True:
                    count += 1
                    img.seek(img.tell() + 1)
            except EOFError:
                pass
            assert count == 6

    def test_saved_gif_frame_dimensions(self, grayscale_disc, coverage_mask):
        frames, duration_ms = generate_gif(
            grayscale_disc, coverage_mask, num_frames=4, gif_size=320,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.gif"
            save_gif(frames, duration_ms, str(path))
            img = Image.open(str(path))
            assert img.size == (320, 320)

    def test_saved_gif_loops(self, grayscale_disc, coverage_mask):
        frames, duration_ms = generate_gif(
            grayscale_disc, coverage_mask, num_frames=4,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.gif"
            save_gif(frames, duration_ms, str(path), loop=0)
            img = Image.open(str(path))
            # loop=0 means infinite loop; check info
            assert img.info.get("loop", 0) == 0
