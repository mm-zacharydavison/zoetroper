"""Unit tests for baked-strobe MP4 video preview output."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from video_output import generate_video_frames, save_video


@pytest.fixture
def grayscale_disc():
    """A 200x200 grayscale disc with a recognizable pattern."""
    disc = np.zeros((200, 200), dtype=np.uint8)
    disc[0:100, 90:110] = 255
    return disc


@pytest.fixture
def color_disc():
    """A 200x200 BGR color disc with a recognizable pattern."""
    disc = np.zeros((200, 200, 3), dtype=np.uint8)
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


def _classify_frames(frames):
    """Split frames into flash (non-black) and dark (all-black) indices."""
    flash_indices = []
    dark_indices = []
    for i, frame in enumerate(frames):
        if frame.sum() == 0:
            dark_indices.append(i)
        else:
            flash_indices.append(i)
    return flash_indices, dark_indices


class TestGenerateVideoFrames:
    def test_returns_correct_frame_count(self, grayscale_disc, coverage_mask):
        """Frame count = video_fps * video_duration."""
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=18,
            rpm=33.33, video_fps=30, video_duration=2.0, video_size=240,
        )
        assert len(frames) == 30 * 2

    def test_frames_are_bgr_numpy_arrays(self, grayscale_disc, coverage_mask):
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=18,
            rpm=33.33, video_fps=60, video_duration=1.0, video_size=240,
        )
        for frame in frames:
            assert isinstance(frame, np.ndarray)
            assert frame.ndim == 3
            assert frame.shape[2] == 3  # BGR

    def test_frame_dimensions_match_video_size(self, grayscale_disc, coverage_mask):
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=18,
            rpm=33.33, video_fps=60, video_duration=1.0, video_size=320,
        )
        for frame in frames:
            assert frame.shape == (320, 320, 3)

    def test_default_video_size_480(self, grayscale_disc, coverage_mask):
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=18,
            rpm=33.33, video_fps=60, video_duration=0.5,
        )
        for frame in frames:
            assert frame.shape == (480, 480, 3)

    def test_most_frames_are_black(self, grayscale_disc, coverage_mask):
        """Between flashes, frames should be fully black."""
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=20,
            rpm=33.33, video_fps=60, video_duration=1.0, video_size=240,
        )
        flash_indices, dark_indices = _classify_frames(frames)
        # At 11.1 Hz strobe in 60fps, ~5.4 frames per flash → most frames are dark
        assert len(dark_indices) > len(flash_indices)

    def test_flash_frames_are_not_black(self, grayscale_disc, coverage_mask):
        """Flash frames should contain visible disc content."""
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=20,
            rpm=33.33, video_fps=60, video_duration=1.0, video_size=240,
        )
        flash_indices, _ = _classify_frames(frames)
        assert len(flash_indices) > 0
        for i in flash_indices:
            assert frames[i].sum() > 0

    def test_flash_count_matches_strobe_frequency(self, grayscale_disc, coverage_mask):
        """Number of flashes ≈ strobe_hz * video_duration."""
        # 33.33 RPM, 20 wedges → strobe_hz = (33.33/60)*20 = 11.11 Hz
        # 1 second → ~11 flashes
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=20,
            rpm=33.33, video_fps=60, video_duration=1.0, video_size=240,
        )
        flash_indices, _ = _classify_frames(frames)
        expected_flashes = round((33.33 / 60.0) * 20 * 1.0)
        assert abs(len(flash_indices) - expected_flashes) <= 1

    def test_flash_count_with_flash_frames_2(self, grayscale_disc, coverage_mask):
        """With flash_frames=2, each strobe pulse spans 2 video frames."""
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=20,
            rpm=33.33, video_fps=60, video_duration=1.0, video_size=240,
            flash_frames=2,
        )
        flash_indices, _ = _classify_frames(frames)
        expected_flashes = round((33.33 / 60.0) * 20 * 1.0)
        # Each pulse is 2 frames, so total flash frames ≈ 2 * expected_flashes
        assert abs(len(flash_indices) - expected_flashes * 2) <= 2

    def test_consecutive_flashes_show_one_wedge_rotation(self, grayscale_disc, coverage_mask):
        """Consecutive flash frames should differ (one wedge rotation apart)."""
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=20,
            rpm=33.33, video_fps=60, video_duration=1.0, video_size=240,
        )
        flash_indices, _ = _classify_frames(frames)
        assert len(flash_indices) >= 2
        # First two flashes should show different rotations
        assert not np.array_equal(frames[flash_indices[0]], frames[flash_indices[1]])

    def test_flash_frames_have_black_corners(self, grayscale_disc, coverage_mask):
        """Even flash frames should have black corners (disc on black bg)."""
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=18,
            rpm=33.33, video_fps=60, video_duration=1.0, video_size=240,
        )
        flash_indices, _ = _classify_frames(frames)
        for i in flash_indices:
            assert frames[i][0, 0].sum() == 0
            assert frames[i][0, -1].sum() == 0
            assert frames[i][-1, 0].sum() == 0
            assert frames[i][-1, -1].sum() == 0

    def test_higher_strobe_freq_at_higher_rpm(self, grayscale_disc, coverage_mask):
        """Higher RPM should produce more flashes per second."""
        frames_slow = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=20,
            rpm=33.33, video_fps=60, video_duration=1.0, video_size=240,
        )
        frames_fast = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=20,
            rpm=45, video_fps=60, video_duration=1.0, video_size=240,
        )
        slow_flashes, _ = _classify_frames(frames_slow)
        fast_flashes, _ = _classify_frames(frames_fast)
        assert len(fast_flashes) > len(slow_flashes)

    def test_color_disc_support(self, color_disc, coverage_mask):
        frames = generate_video_frames(
            color_disc, coverage_mask, num_wedges=18,
            rpm=33.33, video_fps=60, video_duration=0.5, video_size=240,
        )
        assert len(frames) == 30
        for frame in frames:
            assert frame.shape == (240, 240, 3)


class TestSaveVideo:
    def test_save_creates_file(self, grayscale_disc, coverage_mask):
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=18,
            rpm=33.33, video_fps=30, video_duration=1.0, video_size=240,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.mp4"
            save_video(frames, 30, str(path))
            assert path.exists()
            assert path.stat().st_size > 0

    def test_saved_video_is_readable(self, grayscale_disc, coverage_mask):
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=18,
            rpm=33.33, video_fps=30, video_duration=1.0, video_size=240,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.mp4"
            save_video(frames, 30, str(path))
            cap = cv2.VideoCapture(str(path))
            assert cap.isOpened()
            cap.release()

    def test_saved_video_has_correct_frame_count(self, grayscale_disc, coverage_mask):
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=18,
            rpm=33.33, video_fps=30, video_duration=1.0, video_size=240,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.mp4"
            save_video(frames, 30, str(path))
            cap = cv2.VideoCapture(str(path))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            assert count == len(frames)

    def test_saved_video_has_correct_dimensions(self, grayscale_disc, coverage_mask):
        frames = generate_video_frames(
            grayscale_disc, coverage_mask, num_wedges=18,
            rpm=33.33, video_fps=30, video_duration=1.0, video_size=320,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.mp4"
            save_video(frames, 30, str(path))
            cap = cv2.VideoCapture(str(path))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            assert (w, h) == (320, 320)
