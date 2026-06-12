"""Shared test fixtures for zoetrope tests."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest


@pytest.fixture
def sample_frame():
    """A simple 512x512 test frame with a recognizable pattern."""
    frame = np.zeros((512, 512, 3), dtype=np.uint8)
    # White rectangle in the top half
    frame[:256, :, :] = 255
    # Red circle in the center
    cv2.circle(frame, (256, 256), 100, (0, 0, 255), -1)
    return frame


@pytest.fixture
def sample_frames():
    """A list of 6 distinct test frames."""
    frames = []
    for i in range(6):
        frame = np.zeros((512, 512, 3), dtype=np.uint8)
        # Each frame has a different brightness band
        y_start = i * 85
        y_end = min((i + 1) * 85, 512)
        frame[y_start:y_end, :, :] = 255
        frames.append(frame)
    return frames


@pytest.fixture
def sample_bw_frame():
    """A pure black and white 512x512 frame."""
    frame = np.zeros((512, 512), dtype=np.uint8)
    frame[:256, :] = 255
    return frame


@pytest.fixture
def tmp_dir():
    """Temporary directory for output files."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def sample_video(tmp_dir):
    """Create a short test video (18 frames) with distinct frame content."""
    video_path = tmp_dir / "test_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30, (640, 480))

    for i in range(18):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Each frame has a unique brightness level
        brightness = int(255 * i / 17)
        frame[:, :, :] = brightness
        # Add frame number as a visual marker
        cv2.putText(
            frame,
            str(i),
            (300, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            3,
            (0, 255, 0),
            3,
        )
        writer.write(frame)

    writer.release()
    return video_path


@pytest.fixture
def slomo_video(tmp_dir):
    """A 100-frame test video whose frame index is encoded as brightness.

    Frame i is a solid gray frame with value i, so an extracted frame can be
    mapped back to its source index by reading any pixel.
    """
    video_path = tmp_dir / "slomo.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 240, (320, 240))
    for i in range(100):
        frame = np.full((240, 320, 3), i, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return video_path
