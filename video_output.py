"""Baked-strobe MP4 video preview for zoetrope testing.

Renders a video that simulates the turntable-with-strobe experience directly
on screen: brief flash frames show the disc rotated by one wedge, with black
frames in between. No external strobe or camera needed.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from gif_output import _premultiply, _rotate_premultiplied


def generate_video_frames(
    disc: np.ndarray,
    coverage_mask: np.ndarray,
    num_wedges: int,
    rpm: float = 33.33,
    video_fps: int = 60,
    video_duration: float = 3.0,
    video_size: int = 480,
    flash_frames: int = 1,
    debug_dir: Path | None = None,
) -> list[np.ndarray]:
    """Generate baked-strobe video frames for on-screen zoetrope testing.

    Produces a sequence of mostly-black frames with brief flashes of the disc
    at one-wedge intervals, simulating a strobe light on a spinning turntable.

    Args:
        disc: Composite disc raster image (H x W or H x W x 3, BGR).
        coverage_mask: Boolean mask of pixels belonging to wedges.
        num_wedges: Number of wedges on the disc.
        rpm: Record speed in revolutions per minute. @default 33.33
        video_fps: Output video frame rate. @default 60
        video_duration: Output video length in seconds. @default 3.0
        video_size: Output video frame size in pixels (square). @default 480
        flash_frames: Number of consecutive video frames per strobe pulse. @default 1
        debug_dir: If set, save each flash frame as a PNG. @default None

    Returns:
        List of BGR numpy arrays (H x W x 3, uint8).
    """
    # Convert disc to RGBA PIL Image (same setup as generate_gif)
    if disc.ndim == 2:
        resized = cv2.resize(disc, (video_size, video_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    else:
        resized = cv2.resize(disc, (video_size, video_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Build alpha: crisp coverage mask with anti-aliased circular boundary
    coverage_resized = cv2.resize(
        coverage_mask.astype(np.uint8), (video_size, video_size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)

    center = video_size // 2
    y, x = np.ogrid[:video_size, :video_size]
    dist = np.sqrt(((x - center) ** 2 + (y - center) ** 2).astype(np.float64))
    disc_r = video_size / 2.0
    disc_aa = np.clip(disc_r - dist + 0.5, 0.0, 1.0)
    disc_aa_u8 = (disc_aa * 255).astype(np.uint8)

    alpha = np.zeros((video_size, video_size), dtype=np.uint8)
    alpha[coverage_resized] = disc_aa_u8[coverage_resized]

    rgba = np.dstack([rgb, alpha])
    base_image = Image.fromarray(rgba, mode="RGBA")

    # Premultiply RGB by alpha for correct BICUBIC rotation at edges
    premul_image = _premultiply(base_image)

    # Black background for compositing
    background = Image.new("RGBA", (video_size, video_size), (0, 0, 0, 255))

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    # Strobe timing: flash at (rpm/60 * num_wedges) Hz, one wedge per flash
    strobe_hz = (rpm / 60.0) * num_wedges
    wedge_angle = 360.0 / num_wedges
    total_frames = round(video_fps * video_duration)

    # Pre-compute which video frames are flash frames.
    # Flash i occurs at time i/strobe_hz; map to nearest video frame index.
    flash_frame_set: set[int] = set()
    flash_index_to_wedge: dict[int, int] = {}
    pulse = 0
    while True:
        t = pulse / strobe_hz
        frame_idx = round(t * video_fps)
        if frame_idx >= total_frames:
            break
        for offset in range(flash_frames):
            idx = frame_idx + offset
            if idx < total_frames:
                flash_frame_set.add(idx)
                flash_index_to_wedge[idx] = pulse
        pulse += 1

    # Pre-render the black frame (reused for all dark frames)
    black_bgr = np.zeros((video_size, video_size, 3), dtype=np.uint8)

    # Pre-render flash images: one per wedge rotation, keyed by wedge index.
    # Multiple video frames from the same pulse share the same rendered image.
    rendered_wedges: dict[int, np.ndarray] = {}

    frames: list[np.ndarray] = []
    debug_count = 0
    for i in range(total_frames):
        if i not in flash_frame_set:
            frames.append(black_bgr)
            continue

        wedge_idx = flash_index_to_wedge[i]
        if wedge_idx not in rendered_wedges:
            angle = wedge_idx * wedge_angle
            rotated = _rotate_premultiplied(premul_image, angle)
            composited = Image.alpha_composite(background, rotated)
            rgb_arr = np.array(composited.convert("RGB"))
            bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
            rendered_wedges[wedge_idx] = bgr_arr

        bgr_arr = rendered_wedges[wedge_idx]
        frames.append(bgr_arr)

        if debug_dir is not None:
            cv2.imwrite(str(debug_dir / f"flash_{debug_count:04d}.png"), bgr_arr)
            debug_count += 1

    return frames


def save_video(
    frames: list[np.ndarray],
    video_fps: int,
    output_path: str,
) -> None:
    """Save a list of BGR numpy frames as an MP4 video.

    Args:
        frames: List of BGR numpy arrays (H x W x 3, uint8).
        video_fps: Frame rate for the output video.
        output_path: File path for the output MP4.
    """
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, video_fps, (w, h))
    for frame in frames:
        writer.write(frame)
    writer.release()
