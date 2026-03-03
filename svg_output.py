"""SVG output generation for zoetrope sticker."""

import base64
import io
import math

import cv2
import numpy as np
from PIL import Image


def generate_svg(
    disc: np.ndarray,
    frames: list[np.ndarray],
    style: str,
    diameter_mm: float,
    inner_radius_mm: float,
    num_frames: int,
) -> str:
    """Generate an SVG representation of the zoetrope disc.

    For "bw" style, contour-traces each wedge's black regions into vector paths.
    For "gray"/"color", embeds raster wedge images clipped to sectors.

    Args:
        disc: Composite disc raster (used for raster styles).
        frames: List of processed frames (used for bw vector tracing).
        style: "bw", "gray", or "color".
        diameter_mm: Sticker diameter in mm.
        inner_radius_mm: Inner hole radius in mm.
        num_frames: Number of animation frames.

    Returns:
        Complete SVG document as a string.
    """
    radius_mm = diameter_mm / 2
    # Use mm coordinate system: viewBox centered on (radius, radius)
    vb_size = diameter_mm

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg"'
        f' xmlns:xlink="http://www.w3.org/1999/xlink"'
        f' width="{diameter_mm}mm" height="{diameter_mm}mm"'
        f' viewBox="0 0 {vb_size} {vb_size}">',
    ]

    cx = radius_mm
    cy = radius_mm

    if style == "bw":
        parts.extend(
            _generate_bw_vector(
                frames, cx, cy, radius_mm, inner_radius_mm, num_frames
            )
        )
    else:
        parts.extend(
            _generate_raster_embed(disc, cx, cy, radius_mm, inner_radius_mm, diameter_mm)
        )

    # Outer circle (cut line)
    parts.append(
        f'  <circle cx="{cx}" cy="{cy}" r="{radius_mm}"'
        f' fill="none" stroke="black" stroke-width="0.2"/>'
    )
    # Inner hole
    parts.append(
        f'  <circle cx="{cx}" cy="{cy}" r="{inner_radius_mm}"'
        f' fill="white" stroke="black" stroke-width="0.2"/>'
    )

    # Frame separator lines
    wedge_angle = 360.0 / num_frames
    for i in range(num_frames):
        angle_rad = math.radians(i * wedge_angle)
        x1 = cx + inner_radius_mm * math.cos(angle_rad)
        y1 = cy + inner_radius_mm * math.sin(angle_rad)
        x2 = cx + radius_mm * math.cos(angle_rad)
        y2 = cy + radius_mm * math.sin(angle_rad)
        parts.append(
            f'  <line x1="{x1:.3f}" y1="{y1:.3f}"'
            f' x2="{x2:.3f}" y2="{y2:.3f}"'
            f' stroke="#ccc" stroke-width="0.1"/>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _generate_bw_vector(
    frames: list[np.ndarray],
    cx: float,
    cy: float,
    outer_radius_mm: float,
    inner_radius_mm: float,
    num_frames: int,
) -> list[str]:
    """Generate SVG vector paths from B&W frames using contour tracing."""
    parts = []
    wedge_angle = 360.0 / num_frames

    for i, frame in enumerate(frames):
        angle_start = i * wedge_angle
        angle_end = (i + 1) * wedge_angle

        # Define clip path for this wedge sector
        clip_id = f"wedge-clip-{i}"
        clip_path_d = _arc_sector_path(
            cx, cy, inner_radius_mm, outer_radius_mm, angle_start, angle_end
        )
        parts.append(f'  <defs>')
        parts.append(f'    <clipPath id="{clip_id}">')
        parts.append(f'      <path d="{clip_path_d}"/>')
        parts.append(f"    </clipPath>")
        parts.append(f"  </defs>")

        # Find contours in the B&W frame
        contours, _ = cv2.findContours(
            frame.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            continue

        parts.append(f'  <g clip-path="url(#{clip_id})">')

        fh, fw = frame.shape[:2]
        for contour in contours:
            if len(contour) < 3:
                continue
            # Map contour points from frame coords to disc SVG coords
            svg_points = []
            for pt in contour.reshape(-1, 2):
                fx, fy = pt
                # Normalize to [0, 1]
                u = fx / (fw - 1) if fw > 1 else 0.5
                v = fy / (fh - 1) if fh > 1 else 0.5

                # Map to polar: u → angle, (1-v) → radius
                angle_deg = angle_start + u * wedge_angle
                r = inner_radius_mm + (1.0 - v) * (outer_radius_mm - inner_radius_mm)

                angle_rad = math.radians(angle_deg)
                sx = cx + r * math.cos(angle_rad)
                sy = cy + r * math.sin(angle_rad)
                svg_points.append(f"{sx:.3f},{sy:.3f}")

            if svg_points:
                path_d = "M " + " L ".join(svg_points) + " Z"
                parts.append(f'    <path d="{path_d}" fill="black" stroke="none"/>')

        parts.append("  </g>")

    return parts


def _generate_raster_embed(
    disc: np.ndarray,
    cx: float,
    cy: float,
    outer_radius_mm: float,
    inner_radius_mm: float,
    diameter_mm: float,
) -> list[str]:
    """Embed the composite disc as a base64 raster image clipped to a circle."""
    parts = []

    # Convert disc to PNG base64
    if disc.ndim == 2:
        img = Image.fromarray(disc, mode="L")
    else:
        # OpenCV BGR → RGB
        img = Image.fromarray(cv2.cvtColor(disc, cv2.COLOR_BGR2RGB))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # Clip to outer circle with inner hole punched out
    parts.append("  <defs>")
    parts.append('    <clipPath id="disc-clip">')
    parts.append(
        f'      <circle cx="{cx}" cy="{cy}" r="{outer_radius_mm}"/>'
    )
    parts.append("    </clipPath>")
    parts.append("  </defs>")

    parts.append(f'  <g clip-path="url(#disc-clip)">')
    parts.append(
        f'    <image x="0" y="0" width="{diameter_mm}" height="{diameter_mm}"'
        f' xlink:href="data:image/png;base64,{b64}"/>'
    )
    parts.append("  </g>")

    return parts


def _arc_sector_path(
    cx: float,
    cy: float,
    inner_r: float,
    outer_r: float,
    angle_start: float,
    angle_end: float,
) -> str:
    """Generate SVG path data for an annular sector (wedge)."""
    a1 = math.radians(angle_start)
    a2 = math.radians(angle_end)
    sweep = 1 if angle_end - angle_start <= 180 else 0
    large_arc = 1 if angle_end - angle_start > 180 else 0

    # Outer arc: start → end
    ox1 = cx + outer_r * math.cos(a1)
    oy1 = cy + outer_r * math.sin(a1)
    ox2 = cx + outer_r * math.cos(a2)
    oy2 = cy + outer_r * math.sin(a2)

    # Inner arc: end → start (reverse)
    ix1 = cx + inner_r * math.cos(a2)
    iy1 = cy + inner_r * math.sin(a2)
    ix2 = cx + inner_r * math.cos(a1)
    iy2 = cy + inner_r * math.sin(a1)

    return (
        f"M {ox1:.3f},{oy1:.3f} "
        f"A {outer_r},{outer_r} 0 {large_arc},1 {ox2:.3f},{oy2:.3f} "
        f"L {ix1:.3f},{iy1:.3f} "
        f"A {inner_r},{inner_r} 0 {large_arc},0 {ix2:.3f},{iy2:.3f} Z"
    )
