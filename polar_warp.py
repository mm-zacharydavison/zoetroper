"""Polar coordinate transformation — map rectangular frames onto circular wedges."""

import math

import cv2
import numpy as np


def polar_warp_frame(
    frame: np.ndarray,
    canvas_size: int,
    inner_radius: int,
    outer_radius: int,
    angle_start: float,
    angle_end: float,
    return_mask: bool = False,
) -> "np.ndarray | tuple[np.ndarray, np.ndarray]":
    """Map a rectangular frame onto a wedge (pie sector) on a square canvas.

    The frame's bottom edge maps to the inner radius (closest to center)
    and top edge maps to the outer radius (disc perimeter). The frame's
    left-to-right maps to angle_start → angle_end.

    Args:
        frame: Input frame, grayscale (H x W) or color (H x W x 3).
        canvas_size: Output canvas dimension (square, in pixels).
        inner_radius: Inner radius in pixels.
        outer_radius: Outer radius in pixels.
        angle_start: Start angle in degrees (0° = rightward/east, CW positive).
        angle_end: End angle in degrees.
        return_mask: If True, also return a boolean mask of which pixels belong
            to this wedge. @default False

    Returns:
        Canvas-sized array with the frame warped into the wedge region.
        Pixels outside the wedge are 0.
        If return_mask=True, returns (canvas, mask) where mask is a boolean array.
    """
    center = canvas_size / 2.0
    fh, fw = frame.shape[:2]

    is_color = frame.ndim == 3
    if is_color:
        canvas = np.zeros((canvas_size, canvas_size, frame.shape[2]), dtype=np.uint8)
    else:
        canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    # Build coordinate grids
    ys, xs = np.mgrid[:canvas_size, :canvas_size]
    dx = xs.astype(np.float64) - center
    dy = ys.astype(np.float64) - center

    r = np.sqrt(dx * dx + dy * dy)
    theta = np.degrees(np.arctan2(dy, dx)) % 360

    # Normalize angles to handle wrap-around
    a_start = angle_start % 360
    a_end = angle_end % 360
    wedge_angle = angle_end - angle_start

    # Determine which pixels fall in the wedge
    # Shift theta so that a_start becomes 0
    theta_shifted = (theta - a_start) % 360

    # For the wedge width
    if wedge_angle > 0:
        in_angle = theta_shifted < wedge_angle
    else:
        in_angle = theta_shifted > (360 + wedge_angle)

    in_radius = (r >= inner_radius) & (r <= outer_radius)
    mask = in_angle & in_radius

    if not np.any(mask):
        if return_mask:
            return canvas, mask
        return canvas

    # For masked pixels, compute source coordinates
    r_masked = r[mask]
    theta_shifted_masked = theta_shifted[mask]

    # u: horizontal position in source frame [0, 1]
    u = theta_shifted_masked / wedge_angle
    # v: vertical position in source frame [0, 1]
    # inner_radius → bottom of frame (v=1), outer_radius → top of frame (v=0)
    v = 1.0 - (r_masked - inner_radius) / (outer_radius - inner_radius)

    # Convert to pixel coordinates
    src_x = np.clip(u * (fw - 1), 0, fw - 1).astype(np.float32)
    src_y = np.clip(v * (fh - 1), 0, fh - 1).astype(np.float32)

    # Sample using bilinear interpolation via cv2.remap
    # We need to build a full remap, but we only have scattered points.
    # Use manual bilinear interpolation for the masked pixels.
    x0 = np.floor(src_x).astype(int)
    y0 = np.floor(src_y).astype(int)
    x1 = np.minimum(x0 + 1, fw - 1)
    y1 = np.minimum(y0 + 1, fh - 1)

    xf = src_x - x0
    yf = src_y - y0

    if is_color:
        # Bilinear for each channel
        for c in range(frame.shape[2]):
            f00 = frame[y0, x0, c].astype(np.float64)
            f10 = frame[y0, x1, c].astype(np.float64)
            f01 = frame[y1, x0, c].astype(np.float64)
            f11 = frame[y1, x1, c].astype(np.float64)
            val = (
                f00 * (1 - xf) * (1 - yf)
                + f10 * xf * (1 - yf)
                + f01 * (1 - xf) * yf
                + f11 * xf * yf
            )
            canvas_c = canvas[:, :, c]
            canvas_c[mask] = np.clip(val, 0, 255).astype(np.uint8)
    else:
        f00 = frame[y0, x0].astype(np.float64)
        f10 = frame[y0, x1].astype(np.float64)
        f01 = frame[y1, x0].astype(np.float64)
        f11 = frame[y1, x1].astype(np.float64)
        val = (
            f00 * (1 - xf) * (1 - yf)
            + f10 * xf * (1 - yf)
            + f01 * (1 - xf) * yf
            + f11 * xf * yf
        )
        canvas[mask] = np.clip(val, 0, 255).astype(np.uint8)

    if return_mask:
        return canvas, mask
    return canvas
