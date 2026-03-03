"""Tests for frame processing (threshold, grayscale, color)."""

import cv2
import numpy as np
import pytest

from processor import process_frame


class TestProcessFrameBW:
    def test_bw_returns_single_channel(self, sample_frame):
        result = process_frame(sample_frame, style="bw")
        assert result.ndim == 2

    def test_bw_contains_only_0_and_255(self, sample_frame):
        result = process_frame(sample_frame, style="bw")
        unique = np.unique(result)
        assert set(unique).issubset({0, 255})

    def test_bw_otsu_is_default(self):
        """Calling without threshold uses Otsu (threshold=None by default)."""
        frame = np.full((100, 100, 3), 150, dtype=np.uint8)
        # With fixed threshold=128, 150 > 128 → all white
        fixed = process_frame(frame, style="bw", threshold=128)
        assert fixed.min() == 255
        # With Otsu on a uniform frame, result is still all one value (binary)
        otsu = process_frame(frame, style="bw")
        unique = np.unique(otsu)
        assert set(unique).issubset({0, 255})

    def test_bw_otsu_adapts_per_frame(self):
        """Two frames with different brightness ranges both produce clean binary output."""
        # Dark frame: values in 10-50 range
        dark = np.random.RandomState(42).randint(10, 50, (100, 100), dtype=np.uint8)
        dark_bgr = cv2.cvtColor(dark, cv2.COLOR_GRAY2BGR)
        # Bright frame: values in 200-250 range
        bright = np.random.RandomState(7).randint(200, 250, (100, 100), dtype=np.uint8)
        bright_bgr = cv2.cvtColor(bright, cv2.COLOR_GRAY2BGR)

        dark_result = process_frame(dark_bgr, style="bw")
        bright_result = process_frame(bright_bgr, style="bw")

        # Both should be purely binary
        assert set(np.unique(dark_result)).issubset({0, 255})
        assert set(np.unique(bright_result)).issubset({0, 255})
        # Both should have meaningful content (not all-black or all-white)
        assert dark_result.min() == 0 and dark_result.max() == 255
        assert bright_result.min() == 0 and bright_result.max() == 255

    def test_bw_threshold_splits_correctly(self):
        # Gradient frame: left half dark, right half bright
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        frame[:, 100:, :] = 200
        result = process_frame(frame, style="bw", threshold=100)
        # Left half should be black (0), right half should be white (255)
        assert result[:, :100].max() == 0
        assert result[:, 100:].min() == 255

    def test_bw_threshold_parameter_is_respected(self):
        frame = np.full((100, 100, 3), 150, dtype=np.uint8)
        low_thresh = process_frame(frame, style="bw", threshold=100)
        high_thresh = process_frame(frame, style="bw", threshold=200)
        # With threshold=100, 150 > 100 → white
        assert low_thresh.min() == 255
        # With threshold=200, 150 < 200 → black
        assert high_thresh.max() == 0


class TestProcessFrameGray:
    def test_gray_returns_single_channel(self, sample_frame):
        result = process_frame(sample_frame, style="gray")
        assert result.ndim == 2

    def test_gray_preserves_value_range(self, sample_frame):
        result = process_frame(sample_frame, style="gray")
        assert result.dtype == np.uint8
        assert result.min() >= 0
        assert result.max() <= 255

    def test_gray_is_not_binary(self):
        # Gradient frame should have many unique values
        frame = np.zeros((100, 256, 3), dtype=np.uint8)
        for x in range(256):
            frame[:, x, :] = x
        result = process_frame(frame, style="gray")
        assert len(np.unique(result)) > 2


class TestProcessFrameColor:
    def test_color_returns_3_channel(self, sample_frame):
        result = process_frame(sample_frame, style="color")
        assert result.ndim == 3
        assert result.shape[2] == 3

    def test_color_preserves_shape(self, sample_frame):
        result = process_frame(sample_frame, style="color")
        assert result.shape == sample_frame.shape

    def test_color_preserves_values(self, sample_frame):
        result = process_frame(sample_frame, style="color")
        np.testing.assert_array_equal(result, sample_frame)


class TestProcessFrameInvalid:
    def test_invalid_style_raises(self, sample_frame):
        with pytest.raises(ValueError, match="style"):
            process_frame(sample_frame, style="sepia")
