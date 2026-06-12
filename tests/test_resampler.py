"""Tests for slo-mo resampling index math and frame extraction."""

import pytest

from resampler import compute_indices, compute_step


class TestComputeIndices:
    def test_known_integer_step(self):
        # video_fps / (rps * frames) = 240 / (1.0 * 10) = 24
        indices = compute_indices(
            total_frames=100, video_fps=240, rpm=60, frames=10, start_frame=0
        )
        assert indices == [0, 24, 48, 72, 96]

    def test_fractional_step_rounds_without_drift(self):
        # step = 100 / (1.0 * 8) = 12.5; each index is round(k * 12.5)
        # computed independently, so error never compounds across picks.
        # (Banker's rounding only affects the tie at k=1, giving 12.)
        indices = compute_indices(
            total_frames=60, video_fps=100, rpm=60, frames=8, start_frame=0
        )
        assert indices == [0, 12, 25, 38, 50]

    def test_start_frame_offsets_all_indices(self):
        indices = compute_indices(
            total_frames=100, video_fps=240, rpm=60, frames=10, start_frame=10
        )
        assert indices == [10, 34, 58, 82]

    def test_step_below_one_raises(self):
        # 10 / (1.0 * 18) = 0.56 < 1 — not enough source frames per wedge.
        with pytest.raises(ValueError, match="too low"):
            compute_indices(
                total_frames=100, video_fps=10, rpm=60, frames=18, start_frame=0
            )


class TestComputeStep:
    def test_integer_step(self):
        # 240 / (1.0 * 10) = 24.0
        assert compute_step(240, 60, 10) == 24.0

    def test_fractional_step(self):
        # 100 / (1.0 * 8) = 12.5
        assert compute_step(100, 60, 8) == 12.5
