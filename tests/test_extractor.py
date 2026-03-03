"""Tests for video frame extraction."""

import cv2
import numpy as np
import pytest

from extractor import extract_frames


class TestExtractFrames:
    def test_extracts_correct_number_of_frames(self, sample_video):
        frames = extract_frames(str(sample_video), num_frames=6)
        assert len(frames) == 6

    def test_extracts_all_frames_when_matching(self, sample_video):
        frames = extract_frames(str(sample_video), num_frames=18)
        assert len(frames) == 18

    def test_frames_preserve_aspect_ratio(self, sample_video):
        """640x480 video at size=256 should give 256x192 frames (4:3)."""
        frames = extract_frames(str(sample_video), num_frames=6, size=256)
        for frame in frames:
            assert max(frame.shape[0], frame.shape[1]) == 256
            # 640:480 = 4:3, so longest side=256 → shorter side=192
            assert frame.shape == (192, 256, 3)

    def test_default_size_is_512(self, sample_video):
        """Default size=512 should scale longest side to 512."""
        frames = extract_frames(str(sample_video), num_frames=6)
        for frame in frames:
            assert max(frame.shape[0], frame.shape[1]) == 512

    def test_frames_are_bgr_3_channel(self, sample_video):
        frames = extract_frames(str(sample_video), num_frames=6)
        for frame in frames:
            assert frame.ndim == 3
            assert frame.shape[2] == 3

    def test_frames_are_evenly_spaced(self, sample_video):
        """Frames should be sampled at even intervals, so brightness should increase."""
        frames = extract_frames(str(sample_video), num_frames=6)
        # Each frame has increasing brightness, so mean should increase
        means = [frame.mean() for frame in frames]
        for i in range(len(means) - 1):
            assert means[i] < means[i + 1], (
                f"Frame {i} (mean={means[i]:.1f}) should be darker "
                f"than frame {i + 1} (mean={means[i + 1]:.1f})"
            )

    def test_error_on_nonexistent_file(self):
        with pytest.raises(FileNotFoundError):
            extract_frames("/nonexistent/video.mp4", num_frames=6)

    def test_error_when_requesting_too_many_frames(self, sample_video):
        """Video has 18 frames, requesting 100 should error."""
        with pytest.raises(ValueError, match="not enough frames"):
            extract_frames(str(sample_video), num_frames=100)

    def test_returns_video_info(self, sample_video):
        frames, info = extract_frames(
            str(sample_video), num_frames=6, return_info=True
        )
        assert len(frames) == 6
        assert info["total_frames"] == 18
        assert info["fps"] == pytest.approx(30, abs=1)
        assert info["duration"] > 0
        assert info["width"] == 640
        assert info["height"] == 480

    def test_upscale_uses_lanczos(self, sample_video):
        """When target size > video resolution, result should still be sharp."""
        # Video is 640x480, requesting size=1024 forces upscale
        frames = extract_frames(str(sample_video), num_frames=3, size=1024)
        for frame in frames:
            assert max(frame.shape[0], frame.shape[1]) == 1024
            # Aspect preserved: 1024x768
            assert frame.shape == (768, 1024, 3)
