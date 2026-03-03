"""Video frame extraction using OpenCV."""

from pathlib import Path
from typing import Union

import cv2
import numpy as np


def get_video_info(video_path: str) -> dict:
    """Read video metadata without extracting frames.

    Args:
        video_path: Path to input video file.

    Returns:
        Dict with keys: total_frames, fps, duration, width, height.

    Raises:
        FileNotFoundError: If video_path does not exist.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    duration = total_frames / fps if fps > 0 else 0
    return {
        "total_frames": total_frames,
        "fps": fps,
        "duration": duration,
        "width": width,
        "height": height,
    }


def extract_frames(
    video_path: str,
    num_frames: int,
    size: int = 512,
    return_info: bool = False,
) -> Union[list[np.ndarray], tuple[list[np.ndarray], dict]]:
    """Extract N evenly-spaced frames from a video file.

    Each frame is resized so the longest side equals `size`, preserving
    the original aspect ratio.

    Args:
        video_path: Path to input video file.
        num_frames: Number of frames to extract.
        size: Max dimension — longest side is scaled to this. @default 512
        return_info: If True, return (frames, info_dict). @default False

    Returns:
        List of BGR numpy arrays with aspect ratio preserved, or (frames, info) tuple.

    Raises:
        FileNotFoundError: If video_path does not exist.
        ValueError: If video has fewer frames than requested.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames < num_frames:
        cap.release()
        raise ValueError(
            f"Video has {total_frames} frames but {num_frames} were requested — "
            f"not enough frames"
        )

    # Compute evenly-spaced frame indices
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            cap.release()
            raise RuntimeError(f"Failed to read frame at index {idx}")
        frames.append(_resize_preserve_aspect(frame, size))

    cap.release()

    if return_info:
        duration = total_frames / fps if fps > 0 else 0
        info = {
            "total_frames": total_frames,
            "fps": fps,
            "duration": duration,
            "width": width,
            "height": height,
        }
        return frames, info

    return frames


def _resize_preserve_aspect(frame: np.ndarray, size: int) -> np.ndarray:
    """Resize frame so the longest side equals `size`, preserving aspect ratio."""
    h, w = frame.shape[:2]
    if w >= h:
        new_w = size
        new_h = round(h * size / w)
    else:
        new_h = size
        new_w = round(w * size / h)
    # INTER_AREA for downscaling, INTER_LANCZOS4 for upscaling
    is_upscale = new_w > w or new_h > h
    interp = cv2.INTER_LANCZOS4 if is_upscale else cv2.INTER_AREA
    return cv2.resize(frame, (new_w, new_h), interpolation=interp)
