"""Disc composition — arrange polar-warped wedges into a complete disc."""

from pathlib import Path

import cv2
import numpy as np

from polar_warp import polar_warp_frame


def compose_disc(
    frames: list[np.ndarray],
    canvas_size: int,
    inner_radius_px: int,
    outer_radius_px: int,
    direction: str = "ccw",
    rotate_offset: float = 0.0,
    debug_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose all frames into a single disc image.

    Each frame is warped into a wedge and placed at the correct angle.

    Args:
        frames: List of processed frames (all same shape and type).
        canvas_size: Output canvas dimension in pixels (square).
        inner_radius_px: Inner radius in pixels.
        outer_radius_px: Outer radius in pixels.
        direction: "cw" for clockwise or "ccw" for counter-clockwise frame order.
            @default "ccw"
        rotate_offset: Rotation offset in degrees for the first frame. @default 0.0
        debug_dir: If set, save each wedge and mask image to this directory. @default None

    Returns:
        Tuple of (disc, coverage_mask):
        - disc: Composite disc image (canvas_size x canvas_size), same channel count as input frames.
        - coverage_mask: Boolean array indicating which pixels belong to any wedge.
    """
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
    n = len(frames)
    wedge_angle = 360.0 / n

    is_color = frames[0].ndim == 3
    if is_color:
        disc = np.zeros(
            (canvas_size, canvas_size, frames[0].shape[2]), dtype=np.uint8
        )
    else:
        disc = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    coverage = np.zeros((canvas_size, canvas_size), dtype=bool)

    for i, frame in enumerate(frames):
        if direction == "ccw":
            angle_start = rotate_offset + i * wedge_angle
        else:
            angle_start = rotate_offset - (i + 1) * wedge_angle

        angle_end = angle_start + wedge_angle

        wedge, wedge_mask = polar_warp_frame(
            frame,
            canvas_size=canvas_size,
            inner_radius=inner_radius_px,
            outer_radius=outer_radius_px,
            angle_start=angle_start,
            angle_end=angle_end,
            return_mask=True,
        )

        if debug_dir is not None:
            cv2.imwrite(str(debug_dir / f"wedge_{i:02d}.png"), wedge)
            mask_img = (wedge_mask.astype(np.uint8) * 255)
            cv2.imwrite(str(debug_dir / f"wedge_{i:02d}_mask.png"), mask_img)

        # Use the geometric mask (not pixel values) for compositing
        disc[wedge_mask] = wedge[wedge_mask]
        coverage |= wedge_mask

    return disc, coverage
