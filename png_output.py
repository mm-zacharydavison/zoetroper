"""PNG output generation for zoetrope sticker."""

import cv2
import numpy as np
from PIL import Image


def generate_png(
    disc: np.ndarray,
    diameter_mm: float,
    inner_radius_mm: float,
    dpi: int = 300,
    coverage_mask: np.ndarray | None = None,
) -> Image.Image:
    """Generate a print-ready PNG with transparent background.

    Args:
        disc: Composite disc raster image (H x W or H x W x 3).
        diameter_mm: Sticker diameter in mm.
        inner_radius_mm: Inner hole radius in mm.
        dpi: Output resolution. @default 300
        coverage_mask: Boolean mask of pixels that belong to a wedge.
            If None, uses a geometric annular mask. @default None

    Returns:
        PIL Image in RGBA mode, sized for the given DPI.
    """
    px_size = round(diameter_mm / 25.4 * dpi)
    center = px_size // 2
    outer_r = px_size // 2
    inner_r = round(inner_radius_mm / (diameter_mm / 2) * outer_r)

    # Resize the disc to output size
    if disc.ndim == 2:
        resized = cv2.resize(disc, (px_size, px_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    else:
        resized = cv2.resize(disc, (px_size, px_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Build alpha mask with anti-aliased circular boundaries
    y, x = np.ogrid[:px_size, :px_size]
    dist_sq = (x - center) ** 2 + (y - center) ** 2
    dist = np.sqrt(dist_sq.astype(np.float64))
    in_disc = dist_sq <= outer_r**2
    in_hole = dist_sq <= inner_r**2

    # 1px smooth falloff at the outer disc and inner hole edges
    outer_aa = np.clip(outer_r - dist + 0.5, 0.0, 1.0)
    inner_aa = np.clip(dist - inner_r + 0.5, 0.0, 1.0)
    disc_aa = (outer_aa * inner_aa * 255).astype(np.uint8)

    alpha = np.zeros((px_size, px_size), dtype=np.uint8)

    if coverage_mask is not None:
        # Crisp coverage mask — wedge edges stay sharp
        coverage_resized = cv2.resize(
            coverage_mask.astype(np.uint8), (px_size, px_size),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        # Apply anti-aliased disc boundary only where coverage exists
        alpha[coverage_resized] = disc_aa[coverage_resized]
    else:
        # Fallback: use pixel content for legacy callers
        if disc.ndim == 2:
            has_content = resized > 0
        else:
            has_content = resized.any(axis=2)
        alpha[in_disc & ~in_hole & has_content] = 255

    rgba = np.dstack([rgb, alpha])
    img = Image.fromarray(rgba, mode="RGBA")
    img.info["dpi"] = (dpi, dpi)

    return img
