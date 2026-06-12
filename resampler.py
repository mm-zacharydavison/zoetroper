"""Slo-mo resampling: pick one source frame per zoetrope wedge-advance."""

from pathlib import Path

import cv2
import numpy as np


def compute_step(video_fps: float, rpm: float, frames: int) -> float:
    """Source frames between consecutive kept frames (one wedge-advance).

    Args:
        video_fps: Capture frame rate of the source slo-mo video.
        rpm: Record speed in revolutions per minute.
        frames: Number of wedges on the disc.

    Returns:
        Fractional number of source frames per one-wedge advance.
    """
    rps = rpm / 60.0
    return video_fps / (rps * frames)


def compute_indices(
    total_frames: int,
    video_fps: float,
    rpm: float,
    frames: int,
    start_frame: int = 0,
) -> list[int]:
    """Source frame indices to keep so each shows one more wedge-advance.

    Index k is ``start_frame + round(k * step)``; rounding each pick
    independently keeps error from compounding across a long clip.

    Args:
        total_frames: Total frames in the source video.
        video_fps: Capture frame rate of the source slo-mo video.
        rpm: Record speed in revolutions per minute.
        frames: Number of wedges on the disc.
        start_frame: Source frame to start sampling from. @default 0

    Returns:
        Ascending list of source frame indices below total_frames.

    Raises:
        ValueError: If the step is below 1 (source fps too low for this
            rpm x frames — input is not a slo-mo, or fps is wrong).
    """
    step = compute_step(video_fps, rpm, frames)
    if step < 1.0:
        raise ValueError(
            f"Source fps {video_fps} too low for {rpm} rpm x {frames} frames "
            f"(step={step:.2f} < 1). Use the original high-fps capture or pass "
            f"the correct --fps."
        )

    indices: list[int] = []
    k = 0
    while True:
        idx = start_frame + round(k * step)
        if idx >= total_frames:
            break
        indices.append(idx)
        k += 1
    return indices
