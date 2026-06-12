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


def extract_indexed_frames(
    video_path: str,
    indices: list[int],
    size: int | None = None,
) -> list[np.ndarray]:
    """Read the frames at the given source indices from a video.

    Args:
        video_path: Path to the source video file.
        indices: Source frame indices to read, in ascending order.
        size: If set, resize each frame so its longest side equals this,
            preserving aspect ratio. @default None (native size)

    Returns:
        List of BGR numpy arrays (uint8), one per requested index.

    Raises:
        FileNotFoundError: If the video cannot be opened.
        RuntimeError: If a requested frame cannot be read.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    frames: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            cap.release()
            raise RuntimeError(f"Failed to read frame at index {idx}")
        if size is not None:
            frame = _resize_longest(frame, size)
        frames.append(frame)

    cap.release()
    return frames


def _resize_longest(frame: np.ndarray, size: int) -> np.ndarray:
    """Resize so the longest side equals `size`, preserving aspect ratio."""
    h, w = frame.shape[:2]
    if w >= h:
        new_w, new_h = size, round(h * size / w)
    else:
        new_h, new_w = size, round(w * size / h)
    interp = cv2.INTER_LANCZOS4 if max(new_w, new_h) > max(w, h) else cv2.INTER_AREA
    return cv2.resize(frame, (new_w, new_h), interpolation=interp)
