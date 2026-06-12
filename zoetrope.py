#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "opencv-python",
#     "numpy",
#     "Pillow",
# ]
# ///
"""Vinyl Zoetrope Center Sticker Generator.

Takes a short video clip and generates a circular zoetrope animation graphic
(SVG + PNG) designed to be printed as a vinyl record center sticker.
"""

import argparse
import logging
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from extractor import extract_frames, get_video_info
from processor import process_frame
from composer import compose_disc
from svg_output import generate_svg
from png_output import generate_png
from gif_output import generate_gif, save_gif
from video_output import generate_video_frames, save_video
from upscaler import find_waifu2x, upscale_frames


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a vinyl zoetrope sticker from a video clip.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s my_animation.mp4 --frames 18 --style bw\n"
            "  %(prog)s my_animation.mp4 --frames 20 --rpm 45 --style color\n"
            "  %(prog)s my_animation.mp4 --frames 24 --diameter 120 --threshold 100\n"
        ),
    )

    parser.add_argument("input_video", help="Path to input video file")

    parser.add_argument(
        "--frames",
        type=int,
        default=18,
        help="Number of animation frames to extract (default: 18)",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        default=33.33,
        help="Record speed — 33.33 or 45 (default: 33.33)",
    )
    parser.add_argument(
        "--diameter",
        type=float,
        default=100,
        help="Sticker diameter in mm (default: 100)",
    )
    parser.add_argument(
        "--inner-radius",
        type=float,
        default=10,
        help="Inner hole radius in mm / spindle hole (default: 10)",
    )
    parser.add_argument(
        "--band-height",
        type=float,
        default=None,
        help=(
            "Radial height of the animation band in mm, placed at the outer edge. "
            "If omitted, frames fill from the inner hole to the outer edge."
        ),
    )
    parser.add_argument(
        "--style",
        choices=["bw", "gray", "color"],
        default="bw",
        help="Rendering style (default: bw)",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=None,
        help=(
            "B&W threshold 0-255, only used with --style bw. "
            "When omitted, Otsu's method picks the optimal threshold per-frame "
            "(default: Otsu)"
        ),
    )
    parser.add_argument(
        "--output",
        default="zoetrope_sticker",
        help="Output filename prefix — creates .svg and .png (default: zoetrope_sticker)",
    )
    parser.add_argument(
        "--rotate-offset",
        type=float,
        default=0,
        help="Rotation offset in degrees for the first frame (default: 0)",
    )
    parser.add_argument(
        "--camera-fps",
        type=float,
        default=30,
        help="Target camera fps, for info display only (default: 30)",
    )
    parser.add_argument(
        "--direction",
        choices=["cw", "ccw"],
        default="ccw",
        help=(
            "Frame direction: ccw makes animation play forward when record "
            "spins clockwise on camera (default: ccw)"
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG output resolution (default: 300)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without creating output files",
    )
    parser.add_argument(
        "--preview-gif",
        action="store_true",
        help="Generate an animated GIF preview of the spinning disc",
    )
    parser.add_argument(
        "--gif-size",
        type=int,
        default=480,
        help="GIF preview frame size in pixels (default: 480)",
    )
    parser.add_argument(
        "--preview-video",
        action="store_true",
        help="Generate an MP4 video preview for strobe testing",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=60,
        help="Video preview frame rate (default: 60)",
    )
    parser.add_argument(
        "--video-duration",
        type=float,
        default=3.0,
        help="Video preview duration in seconds (default: 3.0)",
    )
    parser.add_argument(
        "--video-size",
        type=int,
        default=480,
        help="Video preview frame size in pixels (default: 480)",
    )
    parser.add_argument(
        "--upscale",
        action="store_true",
        help="Use waifu2x AI upscaling (requires waifu2x-ncnn-vulkan on PATH)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Enable verbose logging and save intermediate images at every "
            "pipeline stage into a debug/ directory alongside the output"
        ),
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.WARNING,
        format="%(name)s %(levelname)s: %(message)s",
    )

    # Validate input
    video_path = Path(args.input_video)
    if not video_path.exists():
        print(f"Error: Video file not found: {args.input_video}", file=sys.stderr)
        return 1

    # --- Probe video and compute geometry ---
    print(f"Input: {args.input_video}")
    info = get_video_info(str(video_path))
    print(
        f"  Video: {info['duration']:.1f}s, {info['total_frames']} frames, "
        f"{info['fps']:.1f} fps, {info['width']}x{info['height']}"
    )

    # Compute band geometry from video aspect ratio
    frame_aspect = info["width"] / info["height"]
    outer_r_mm = args.diameter / 2.0
    max_band_height = outer_r_mm - args.inner_radius
    if args.band_height is not None:
        if args.band_height > max_band_height:
            print(
                f"Error: --band-height {args.band_height}mm exceeds available space "
                f"({max_band_height}mm between inner hole and outer edge).",
                file=sys.stderr,
            )
            return 1
        band_height_mm = args.band_height
        auto_band = False
    else:
        # Auto-compute band height to match the frame's aspect ratio.
        # Wedge arc at midpoint = mid_r * 2π/N, radial depth = h.
        # For arc/h = frame_w/frame_h:
        #   (outer_r - h/2) * 2π/N = h * frame_aspect
        # Solving: h = outer_r * 2π / (N * frame_aspect + π)
        band_height_mm = min(
            outer_r_mm * 2.0 * math.pi / (args.frames * frame_aspect + math.pi),
            max_band_height,
        )
        auto_band = True

    band_inner_r_mm = outer_r_mm - band_height_mm

    # Render internally at high resolution for cleaner anti-aliasing,
    # then downscale to the output DPI in the final PNG step.
    render_dpi = max(args.dpi, 1200)
    mm_to_px = render_dpi / 25.4
    arc_at_outer_mm = outer_r_mm * 2.0 * math.pi / args.frames
    frame_size = max(round(arc_at_outer_mm * mm_to_px), round(band_height_mm * mm_to_px))
    video_longest = max(info["width"], info["height"])
    upscaling = frame_size > video_longest

    # --- Step 1: Extract frames ---
    if args.upscale:
        waifu2x_bin = find_waifu2x()
        if waifu2x_bin is None:
            print(
                "Error: --upscale requires waifu2x-ncnn-vulkan on PATH.\n"
                "Download from: https://github.com/nihui/waifu2x-ncnn-vulkan/releases",
                file=sys.stderr,
            )
            return 1
        # Extract at native resolution; AI upscaler will handle the rest
        extract_size = video_longest
        size_note = f"{frame_size}px, upscaled from {video_longest}px with waifu2x"
    else:
        extract_size = frame_size
        size_note = f"{frame_size}px"
        if upscaling:
            size_note += f", upscaled from {video_longest}px with Lanczos"

    if render_dpi != args.dpi:
        size_note += f", rendered at {render_dpi} DPI"

    print(
        f"  Extracting {args.frames} frames "
        f"(every {info['total_frames'] / args.frames:.1f} frames"
        f", {size_note})"
    )
    # Set up debug output directory
    debug_base: Path | None = None
    if args.debug and not args.dry_run:
        debug_base = Path(args.output).parent / "debug"
        debug_base.mkdir(parents=True, exist_ok=True)

    if not args.dry_run:
        frames = extract_frames(
            str(video_path), num_frames=args.frames, size=extract_size,
        )

        # Debug stage 1: raw extracted frames
        if debug_base is not None:
            stage_dir = debug_base / "1_extracted"
            stage_dir.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(frames):
                cv2.imwrite(str(stage_dir / f"frame_{i:02d}.png"), f)

        if args.upscale:
            upscale_debug = debug_base / "2_upscaled" if debug_base is not None else None
            frames = upscale_frames(frames, waifu2x_bin, debug_dir=upscale_debug)
            # Resize down to target frame_size using INTER_AREA for crisp downscale
            resized = []
            for f in frames:
                h, w = f.shape[:2]
                longest = max(h, w)
                if longest != frame_size:
                    scale_factor = frame_size / longest
                    new_w = round(w * scale_factor)
                    new_h = round(h * scale_factor)
                    f = cv2.resize(f, (new_w, new_h), interpolation=cv2.INTER_AREA)
                resized.append(f)
            frames = resized

    # --- Print animation info ---
    wedge_angle = 360.0 / args.frames
    rps = args.rpm / 60.0
    # Frames per second the camera sees: the camera captures one frame per
    # shutter opening. At camera_fps and rps rotations/s, the disc advances
    # by (rps / camera_fps) rotations per camera frame. If the disc has N
    # wedges, the animation fps = rps * N / (rps / camera_fps)... actually:
    # Each camera frame captures the disc at a new angular position.
    # Angular advance per camera frame = 360 * rps / camera_fps degrees.
    # For the animation to advance by one frame per camera frame,
    # we need wedge_angle ≈ angular advance per camera frame.
    # Effective animation fps = camera_fps * wedge_angle / (360 * rps / camera_fps)
    # Simplified: animation_fps = camera_fps when N = 360*rps/camera_fps...
    # Actually, animation playback rate = camera_fps * (angular_advance / wedge_angle)
    # where angular_advance = 360 * rps / camera_fps
    angular_advance_per_cam_frame = 360.0 * rps / args.camera_fps
    frames_advance_per_cam_frame = angular_advance_per_cam_frame / wedge_angle
    effective_fps = args.camera_fps * frames_advance_per_cam_frame / args.frames
    # Or more directly: at 33.33 RPM, disc does 0.556 rps
    # Camera at 30fps sees 30 frames per second
    # Disc moves 360*0.556/30 = 6.67° per camera frame
    # With 18 wedges (20° each), animation advances 6.67/20 = 0.333 wedges per cam frame
    # The animation loops every 18 frames, so effective perceived fps = 0.333 * 30/1 ...
    # Actually the key insight: if disc advances exactly 1 wedge per camera frame,
    # the animation plays at camera_fps / num_frames loops per second.
    # Frames seen per second = angular_advance / wedge_angle * camera_fps... no.
    # Let me just compute: frames of animation per second of video = rps * N
    anim_fps = rps * args.frames
    frame_duration = 1.0 / anim_fps if anim_fps > 0 else float("inf")

    print(f"\nWedge angle: {wedge_angle:.1f}°")
    print(f"At {args.rpm} RPM filmed at {args.camera_fps}fps:")
    print(f"  → Animation playback: ~{anim_fps:.0f} fps")
    print(f"  → Each frame visible for: ~{frame_duration:.3f}s")
    print(f"Style: {args.style}", end="")
    if args.style == "bw":
        if args.threshold is None:
            print(" (threshold: Otsu auto)")
        else:
            print(f" (threshold: {args.threshold})")
    else:
        print()
    print(f"Direction: {args.direction}")
    band_label = f"Band: {band_height_mm:.1f}mm (from r={band_inner_r_mm:.1f}mm to r={outer_r_mm:.1f}mm"
    if auto_band:
        band_label += ", auto-fit for 1:1 aspect)"
    else:
        band_label += ")"
    print(band_label)

    # --- Squash warning ---
    radial_depth_mm = band_height_mm
    mid_r_mm = (outer_r_mm + band_inner_r_mm) / 2.0
    wedge_angle_rad = 2.0 * math.pi / args.frames
    arc_at_mid_mm = mid_r_mm * wedge_angle_rad
    wedge_aspect = arc_at_mid_mm / radial_depth_mm if radial_depth_mm > 0 else 0

    if wedge_aspect < 0.5:
        max_frames = int(2.0 * math.pi * mid_r_mm / (0.5 * radial_depth_mm))
        print(
            f"\nWarning: Wedge aspect ratio is {wedge_aspect:.2f}:1 — "
            f"content will appear horizontally squashed.\n"
            f"  Consider using --frames {max_frames} or fewer for this disc geometry.",
            file=sys.stderr,
        )

    if args.dry_run:
        outputs = f"{args.output}.svg, {args.output}.png ({args.dpi} DPI)"
        if args.preview_gif:
            outputs += f", {args.output}_preview.gif ({args.gif_size}px)"
        if args.preview_video:
            total_frames = round(args.video_fps * args.video_duration)
            outputs += (
                f", {args.output}_preview.mp4 "
                f"({args.video_size}px, {args.video_fps}fps, "
                f"{args.video_duration}s, {total_frames} frames)"
            )
        if args.upscale:
            outputs += "\n  AI upscaling: waifu2x 4x via waifu2x-ncnn-vulkan"
        if args.debug:
            debug_base = Path(args.output).parent / "debug"
            outputs += f"\n  Debug: verbose logging, intermediate images saved to {debug_base}/"
        print(f"\n[dry-run] Would write: {outputs}")
        return 0

    # --- Step 2: Process frames ---
    processed = [
        process_frame(f, style=args.style, threshold=args.threshold) for f in frames
    ]

    # Debug stage 3: processed frames
    if debug_base is not None:
        stage_dir = debug_base / "3_processed"
        stage_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(processed):
            cv2.imwrite(str(stage_dir / f"frame_{i:02d}.png"), f)

    # --- Step 3 & 4: Compose disc ---
    output_px = round(args.diameter * mm_to_px)
    canvas_size = max(output_px, 1200)
    half_canvas = canvas_size // 2
    band_inner_radius_px = round(band_inner_r_mm / outer_r_mm * half_canvas)
    outer_radius_px = half_canvas

    disc, coverage = compose_disc(
        processed,
        canvas_size=canvas_size,
        inner_radius_px=band_inner_radius_px,
        outer_radius_px=outer_radius_px,
        direction=args.direction,
        rotate_offset=args.rotate_offset,
        debug_dir=debug_base / "4_wedges" if debug_base is not None else None,
    )

    # Debug stage 5: composed disc and coverage mask
    if debug_base is not None:
        stage_dir = debug_base / "5_composed"
        stage_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(stage_dir / "disc.png"), disc)
        cv2.imwrite(
            str(stage_dir / "coverage_mask.png"),
            (coverage.astype(np.uint8) * 255),
        )

    # --- Step 5: Output ---
    svg_path = f"{args.output}.svg"
    svg_content = generate_svg(
        disc=disc,
        frames=processed,
        style=args.style,
        diameter_mm=args.diameter,
        inner_radius_mm=args.inner_radius,
        num_frames=args.frames,
    )
    Path(svg_path).write_text(svg_content)

    png_path = f"{args.output}.png"
    img = generate_png(
        disc=disc,
        diameter_mm=args.diameter,
        inner_radius_mm=args.inner_radius,
        dpi=args.dpi,
        coverage_mask=coverage,
    )
    img.save(png_path, dpi=(args.dpi, args.dpi))

    # Debug stage 6: final PNG copy
    if debug_base is not None:
        stage_dir = debug_base / "6_png"
        stage_dir.mkdir(parents=True, exist_ok=True)
        img.save(str(stage_dir / "output.png"), dpi=(args.dpi, args.dpi))

    output_msg = f"\nOutput: {svg_path}, {png_path} ({args.dpi} DPI)"

    if args.preview_gif:
        gif_path = f"{args.output}_preview.gif"
        gif_frames, duration_ms = generate_gif(
            disc=disc,
            coverage_mask=coverage,
            num_frames=args.frames,
            rpm=args.rpm,
            gif_size=args.gif_size,
            debug_dir=debug_base / "7_gif" if debug_base is not None else None,
        )
        save_gif(gif_frames, duration_ms, gif_path)
        output_msg += f", {gif_path} ({args.gif_size}px, {duration_ms}ms/frame)"

    if args.preview_video:
        video_path = f"{args.output}_preview.mp4"
        video_frames = generate_video_frames(
            disc=disc,
            coverage_mask=coverage,
            num_wedges=args.frames,
            rpm=args.rpm,
            video_fps=args.video_fps,
            video_duration=args.video_duration,
            video_size=args.video_size,
            debug_dir=debug_base / "8_video" if debug_base is not None else None,
        )
        save_video(video_frames, args.video_fps, video_path)
        output_msg += (
            f", {video_path} ({args.video_size}px, "
            f"{args.video_fps}fps, {args.video_duration}s)"
        )

    print(output_msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
