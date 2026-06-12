#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "opencv-python",
#     "numpy",
# ]
# ///
"""Restrobe — digital strobe from a slo-mo video.

Resamples a high-fps slo-mo of a physically spinning zoetrope sticker down to
one frame per wedge-advance, so the disc appears frozen and the painted
animation plays in place.

Note on iPhone slo-mo: a clip shared/exported from Photos is often time-stretched
to 30 fps with the slowdown baked in. Feed the ORIGINAL high-fps capture, or pass
the true --fps; otherwise the file's reported fps won't match reality and the
lock will drift.
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2

from extractor import get_video_info
from resampler import compute_step, compute_indices, extract_indexed_frames
from video_output import save_video


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Digital strobe: resample a slo-mo of a spinning zoetrope sticker.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s slomo.mov --frames 18 --rpm 33.33\n"
            "  %(prog)s slomo.mov --frames 20 --rpm 45 --size 720\n\n"
            "Tip: use the ORIGINAL high-fps capture. A slo-mo exported from\n"
            "Photos is often time-stretched to 30fps; pass --fps with the true\n"
            "capture rate if so.\n"
        ),
    )
    parser.add_argument("input_video", help="Path to input slo-mo video file")
    parser.add_argument(
        "--frames", type=int, default=18,
        help="Number of wedges on the disc (default: 18)",
    )
    parser.add_argument(
        "--rpm", type=float, default=33.33,
        help="Record speed — 33.33 or 45 (default: 33.33)",
    )
    parser.add_argument(
        "--fps", type=float, default=None,
        help="Source capture fps override (default: read from file)",
    )
    parser.add_argument(
        "--playback", choices=["true", "smooth"], default="true",
        help=(
            "Playback speed: 'true' plays at the real zoetrope rate "
            "(rpm/60 x frames, e.g. 10 fps); 'smooth' plays the same frames at "
            "30 fps — smoother on screen but faster than real speed. "
            "Overridden by --output-fps. (default: true)"
        ),
    )
    parser.add_argument(
        "--output-fps", type=float, default=None,
        help=(
            "Explicit playback fps, overrides --playback "
            "(default: chosen by --playback)"
        ),
    )
    parser.add_argument(
        "--output", default="restrobed",
        help="Output filename prefix — creates .mp4 (default: restrobed)",
    )
    parser.add_argument(
        "--size", type=int, default=None,
        help="Downscale longest side to this many pixels (default: native)",
    )
    parser.add_argument(
        "--start-frame", type=int, default=0,
        help="Skip this many lead-in source frames (default: 0)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be done without writing output",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Verbose logging and dump kept frames into a debug/ directory",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.WARNING,
        format="%(name)s %(levelname)s: %(message)s",
    )

    if args.frames <= 0:
        print("Error: --frames must be a positive integer.", file=sys.stderr)
        return 1
    if args.rpm <= 0:
        print("Error: --rpm must be positive.", file=sys.stderr)
        return 1

    video_path = Path(args.input_video)
    if not video_path.exists():
        print(f"Error: Video file not found: {args.input_video}", file=sys.stderr)
        return 1

    info = get_video_info(str(video_path))
    source_fps = args.fps if args.fps is not None else info["fps"]
    print(f"Input: {args.input_video}")
    print(
        f"  Video: {info['duration']:.1f}s, {info['total_frames']} frames, "
        f"{info['fps']:.1f} fps reported, {info['width']}x{info['height']}"
    )
    if args.fps is not None:
        print(f"  Using --fps override: {source_fps:.1f} fps")
    elif info["fps"] <= 31:
        print(
            "  Note: source reports <=30 fps. An iPhone slo-mo exported from "
            "Photos is often time-stretched to 30 fps with the slowdown baked "
            "in. If the result drifts, pass --fps with the true capture rate "
            "(typically 120 or 240).",
            file=sys.stderr,
        )

    step = compute_step(source_fps, args.rpm, args.frames)
    if step < 1.0:
        print(
            f"Error: source fps {source_fps:.1f} too low for {args.rpm} rpm x "
            f"{args.frames} frames (step={step:.2f} < 1). Use the original "
            f"high-fps capture or pass the correct --fps.",
            file=sys.stderr,
        )
        return 1

    indices = compute_indices(
        info["total_frames"], source_fps, args.rpm, args.frames, args.start_frame
    )
    if args.output_fps is not None:
        output_fps = args.output_fps
    elif args.playback == "smooth":
        # Same kept frames, played at a standard 30 fps: smoother on screen but
        # faster than the real zoetrope speed.
        output_fps = 30.0
    else:
        output_fps = (args.rpm / 60.0) * args.frames

    if output_fps <= 0:
        print(
            f"Error: output fps must be positive (got {output_fps:.2f}). "
            f"Check --rpm, --frames, and --output-fps.",
            file=sys.stderr,
        )
        return 1

    print(f"\nWedge-advance every {step:.2f} source frames")
    print(f"Keeping {len(indices)} frames → {args.output}.mp4 at {output_fps:.2f} fps")
    print(f"  Output duration: ~{len(indices) / output_fps:.2f}s")

    if step < 2.0:
        print(
            f"\nWarning: step is {step:.2f} (< 2) — undersampled; the animation "
            f"will look rough. A higher-fps capture will help.",
            file=sys.stderr,
        )
    if len(indices) < args.frames:
        print(
            f"\nWarning: only {len(indices)} frames kept — fewer than one full "
            f"loop ({args.frames}). The clip may be too short.",
            file=sys.stderr,
        )

    if args.dry_run:
        print(f"\n[dry-run] Would write: {args.output}.mp4")
        return 0

    frames = extract_indexed_frames(str(video_path), indices, size=args.size)

    if args.debug:
        debug_dir = Path(args.output).parent / "debug" / "restrobe_kept"
        debug_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(frames):
            cv2.imwrite(str(debug_dir / f"kept_{i:04d}.png"), f)

    out_path = f"{args.output}.mp4"
    save_video(frames, round(output_fps), out_path)
    print(f"\nOutput: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
