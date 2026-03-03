"""Animated GIF preview output for zoetrope sticker."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _premultiply(image: Image.Image) -> Image.Image:
    """Premultiply RGB channels by alpha: RGB_pm = RGB * A / 255."""
    arr = np.array(image, dtype=np.float32)
    alpha = arr[:, :, 3:4] / 255.0
    arr[:, :, :3] *= alpha
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), mode="RGBA")


def _rotate_premultiplied(premul_image: Image.Image, angle: float) -> Image.Image:
    """Rotate a premultiplied RGBA image and un-premultiply the result.

    Args:
        premul_image: RGBA image with premultiplied RGB channels.
        angle: Rotation angle in degrees (positive = counter-clockwise).

    Returns:
        Un-premultiplied RGBA Image with correct edge colors.
    """
    rotated = premul_image.rotate(
        -angle, resample=Image.BICUBIC, expand=False,
    )
    arr = np.array(rotated, dtype=np.float32)
    alpha = arr[:, :, 3:4]
    # Un-premultiply: RGB = RGB_pm * 255 / A where A > 0
    safe_alpha = np.where(alpha > 0, alpha, 1.0)
    arr[:, :, :3] = arr[:, :, :3] * 255.0 / safe_alpha
    arr[:, :, :3] = np.where(alpha > 0, arr[:, :, :3], 0.0)
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), mode="RGBA")


def generate_gif(
    disc: np.ndarray,
    coverage_mask: np.ndarray,
    num_frames: int,
    rpm: float = 33.33,
    gif_size: int = 480,
    debug_dir: Path | None = None,
) -> tuple[list[Image.Image], int]:
    """Generate animation frames by rotating the composed disc image.

    Each frame rotates the disc by one wedge increment (360/num_frames degrees),
    simulating the stroboscopic effect a camera would see.

    Args:
        disc: Composite disc raster image (H x W or H x W x 3, BGR).
        coverage_mask: Boolean mask of pixels belonging to wedges.
        num_frames: Number of animation frames (matches the wedge count).
        rpm: Record speed in revolutions per minute. @default 33.33
        gif_size: Output GIF frame size in pixels (square). @default 480
        debug_dir: If set, save each rotated RGBA frame as a PNG. @default None

    Returns:
        Tuple of (list of RGBA PIL Images, frame_duration_ms).
    """
    # Convert disc to RGBA PIL Image
    if disc.ndim == 2:
        resized = cv2.resize(disc, (gif_size, gif_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    else:
        resized = cv2.resize(disc, (gif_size, gif_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Build alpha: crisp coverage mask with anti-aliased circular boundary
    coverage_resized = cv2.resize(
        coverage_mask.astype(np.uint8), (gif_size, gif_size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)

    # 1px smooth falloff at the circular disc edge
    center = gif_size // 2
    y, x = np.ogrid[:gif_size, :gif_size]
    dist = np.sqrt(((x - center) ** 2 + (y - center) ** 2).astype(np.float64))
    # Find the effective disc radius from the coverage mask
    disc_r = gif_size / 2.0
    disc_aa = np.clip(disc_r - dist + 0.5, 0.0, 1.0)
    disc_aa_u8 = (disc_aa * 255).astype(np.uint8)

    alpha = np.zeros((gif_size, gif_size), dtype=np.uint8)
    alpha[coverage_resized] = disc_aa_u8[coverage_resized]

    rgba = np.dstack([rgb, alpha])
    base_image = Image.fromarray(rgba, mode="RGBA")

    # Premultiply RGB by alpha for correct BICUBIC rotation at edges
    premul_image = _premultiply(base_image)

    # Generate frames by rotating
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    angle_step = 360.0 / num_frames
    frames: list[Image.Image] = []
    for i in range(num_frames):
        angle = i * angle_step
        rotated = _rotate_premultiplied(premul_image, angle)
        frames.append(rotated)

        if debug_dir is not None:
            rotated.save(str(debug_dir / f"frame_{i:02d}.png"))

    # Compute frame duration
    rps = rpm / 60.0
    anim_fps = rps * num_frames
    if anim_fps > 0:
        frame_duration_ms = max(round(1000 / anim_fps), 20)
    else:
        frame_duration_ms = 100

    return frames, frame_duration_ms


def save_gif(
    pil_frames: list[Image.Image],
    frame_duration_ms: int,
    output_path: str,
    loop: int = 0,
) -> None:
    """Save a list of RGBA PIL frames as an animated GIF.

    Args:
        pil_frames: List of RGBA PIL Image frames.
        frame_duration_ms: Duration of each frame in milliseconds.
        output_path: File path for the output GIF.
        loop: Number of loops (0 = infinite). @default 0
    """
    # Convert RGBA frames to palette mode for GIF compatibility
    palette_frames: list[Image.Image] = []
    for frame in pil_frames:
        # Composite onto a white background, then quantize to palette
        background = Image.new("RGBA", frame.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(background, frame)
        # Convert to P mode with adaptive palette and transparency
        quantized = composited.convert("RGB").convert(
            "P", palette=Image.ADAPTIVE, colors=256,
        )
        palette_frames.append(quantized)

    palette_frames[0].save(
        output_path,
        save_all=True,
        append_images=palette_frames[1:],
        duration=frame_duration_ms,
        loop=loop,
    )
