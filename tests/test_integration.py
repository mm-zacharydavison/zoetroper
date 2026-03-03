"""Integration tests for the full zoetrope pipeline."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from extractor import extract_frames
from processor import process_frame
from polar_warp import polar_warp_frame
from composer import compose_disc
from svg_output import generate_svg
from png_output import generate_png
from gif_output import generate_gif, save_gif
from video_output import generate_video_frames, save_video
from zoetrope import main


class TestFullPipeline:
    def test_bw_pipeline(self, sample_video, tmp_dir):
        """Full pipeline: extract → process → warp → compose → output."""
        num_frames = 6
        canvas_size = 400
        inner_r_px = 40
        outer_r_px = 180

        # Extract
        frames = extract_frames(str(sample_video), num_frames=num_frames, size=256)
        assert len(frames) == num_frames

        # Process
        processed = [process_frame(f, style="bw", threshold=128) for f in frames]
        assert all(p.ndim == 2 for p in processed)

        # Compose
        disc, coverage = compose_disc(
            processed,
            canvas_size=canvas_size,
            inner_radius_px=inner_r_px,
            outer_radius_px=outer_r_px,
            direction="ccw",
        )
        assert disc.shape == (canvas_size, canvas_size)

        # SVG output
        svg = generate_svg(
            disc=disc,
            frames=processed,
            style="bw",
            diameter_mm=100,
            inner_radius_mm=10,
            num_frames=num_frames,
        )
        svg_path = tmp_dir / "test.svg"
        svg_path.write_text(svg)
        assert svg_path.stat().st_size > 100

        # PNG output
        img = generate_png(
            disc=disc, diameter_mm=100, inner_radius_mm=10, dpi=300,
            coverage_mask=coverage,
        )
        png_path = tmp_dir / "test.png"
        img.save(str(png_path))
        assert png_path.stat().st_size > 100

    def test_color_pipeline(self, sample_video, tmp_dir):
        num_frames = 6
        canvas_size = 400
        inner_r_px = 40
        outer_r_px = 180

        frames = extract_frames(str(sample_video), num_frames=num_frames, size=256)
        processed = [process_frame(f, style="color") for f in frames]

        disc, _ = compose_disc(
            processed,
            canvas_size=canvas_size,
            inner_radius_px=inner_r_px,
            outer_radius_px=outer_r_px,
            direction="ccw",
        )

        svg = generate_svg(
            disc=disc,
            frames=processed,
            style="color",
            diameter_mm=100,
            inner_radius_mm=10,
            num_frames=num_frames,
        )
        svg_path = tmp_dir / "test_color.svg"
        svg_path.write_text(svg)
        assert svg_path.stat().st_size > 100

    def test_gray_pipeline(self, sample_video, tmp_dir):
        num_frames = 6
        canvas_size = 400
        inner_r_px = 40
        outer_r_px = 180

        frames = extract_frames(str(sample_video), num_frames=num_frames, size=256)
        processed = [process_frame(f, style="gray") for f in frames]

        disc, _ = compose_disc(
            processed,
            canvas_size=canvas_size,
            inner_radius_px=inner_r_px,
            outer_radius_px=outer_r_px,
            direction="ccw",
        )

        svg = generate_svg(
            disc=disc,
            frames=processed,
            style="gray",
            diameter_mm=100,
            inner_radius_mm=10,
            num_frames=num_frames,
        )
        assert "</svg>" in svg


class TestGifPreviewPipeline:
    def test_full_gif_pipeline(self, sample_video, tmp_dir):
        """Full pipeline: extract → process → compose → generate_gif → save_gif."""
        num_frames = 6
        canvas_size = 400
        inner_r_px = 40
        outer_r_px = 180

        # Extract
        frames = extract_frames(str(sample_video), num_frames=num_frames, size=256)
        assert len(frames) == num_frames

        # Process
        processed = [process_frame(f, style="bw", threshold=128) for f in frames]

        # Compose
        disc, coverage = compose_disc(
            processed,
            canvas_size=canvas_size,
            inner_radius_px=inner_r_px,
            outer_radius_px=outer_r_px,
            direction="ccw",
        )

        # Generate GIF frames
        gif_frames, duration_ms = generate_gif(
            disc, coverage, num_frames=num_frames, rpm=33.33, gif_size=240,
        )
        assert len(gif_frames) == num_frames
        assert duration_ms > 0

        # Save GIF
        gif_path = tmp_dir / "test_preview.gif"
        save_gif(gif_frames, duration_ms, str(gif_path))
        assert gif_path.exists()
        assert gif_path.stat().st_size > 100

    def test_color_gif_pipeline(self, sample_video, tmp_dir):
        """Color pipeline with GIF output."""
        num_frames = 6
        canvas_size = 400
        inner_r_px = 40
        outer_r_px = 180

        frames = extract_frames(str(sample_video), num_frames=num_frames, size=256)
        processed = [process_frame(f, style="color") for f in frames]

        disc, coverage = compose_disc(
            processed,
            canvas_size=canvas_size,
            inner_radius_px=inner_r_px,
            outer_radius_px=outer_r_px,
            direction="ccw",
        )

        gif_frames, duration_ms = generate_gif(
            disc, coverage, num_frames=num_frames, rpm=45, gif_size=240,
        )
        assert len(gif_frames) == num_frames

        gif_path = tmp_dir / "test_color_preview.gif"
        save_gif(gif_frames, duration_ms, str(gif_path))
        assert gif_path.exists()


class TestVideoPreviewPipeline:
    def test_full_video_pipeline(self, sample_video, tmp_dir):
        """Full pipeline: extract → process → compose → generate_video_frames → save_video."""
        num_frames = 6
        canvas_size = 400
        inner_r_px = 40
        outer_r_px = 180

        # Extract
        frames = extract_frames(str(sample_video), num_frames=num_frames, size=256)
        assert len(frames) == num_frames

        # Process
        processed = [process_frame(f, style="bw", threshold=128) for f in frames]

        # Compose
        disc, coverage = compose_disc(
            processed,
            canvas_size=canvas_size,
            inner_radius_px=inner_r_px,
            outer_radius_px=outer_r_px,
            direction="ccw",
        )

        # Generate video frames
        video_frames = generate_video_frames(
            disc, coverage, num_wedges=num_frames, rpm=33.33,
            video_fps=30, video_duration=1.0, video_size=240,
        )
        assert len(video_frames) == 30
        assert video_frames[0].shape == (240, 240, 3)

        # Save video
        video_path = tmp_dir / "test_preview.mp4"
        save_video(video_frames, 30, str(video_path))
        assert video_path.exists()
        assert video_path.stat().st_size > 100

    def test_color_video_pipeline(self, sample_video, tmp_dir):
        """Color pipeline with video output."""
        num_frames = 6
        canvas_size = 400
        inner_r_px = 40
        outer_r_px = 180

        frames = extract_frames(str(sample_video), num_frames=num_frames, size=256)
        processed = [process_frame(f, style="color") for f in frames]

        disc, coverage = compose_disc(
            processed,
            canvas_size=canvas_size,
            inner_radius_px=inner_r_px,
            outer_radius_px=outer_r_px,
            direction="ccw",
        )

        video_frames = generate_video_frames(
            disc, coverage, num_wedges=num_frames, rpm=45,
            video_fps=30, video_duration=1.0, video_size=240,
        )
        assert len(video_frames) == 30

        video_path = tmp_dir / "test_color_preview.mp4"
        save_video(video_frames, 30, str(video_path))
        assert video_path.exists()


class TestBandHeight:
    def test_band_height_limits_content_to_outer_ring(self, sample_video, tmp_dir):
        """--band-height should place content only in outer ring, not fill to hole."""
        num_frames = 6
        canvas_size = 400

        frames = extract_frames(str(sample_video), num_frames=num_frames, size=256)
        processed = [process_frame(f, style="bw", threshold=128) for f in frames]

        # Full disc: content from inner_r=40 to outer_r=200
        _, coverage_full = compose_disc(
            processed,
            canvas_size=canvas_size,
            inner_radius_px=40,
            outer_radius_px=200,
            direction="ccw",
        )

        # Band: content only in outer 60px ring (inner=140 to outer=200)
        _, coverage_band = compose_disc(
            processed,
            canvas_size=canvas_size,
            inner_radius_px=140,
            outer_radius_px=200,
            direction="ccw",
        )

        # Band should have fewer covered pixels than full disc
        assert coverage_band.sum() < coverage_full.sum()

        # Band should have no content near the center
        center = canvas_size // 2
        inner_region = coverage_band[
            center - 50 : center + 50, center - 50 : center + 50
        ]
        assert not inner_region.any()

    def test_cli_band_height_produces_output(self, sample_video, tmp_dir):
        """--band-height should be accepted and produce output files."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "6",
                "--band-height",
                "15",
                "--output",
                str(tmp_dir / "output"),
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"CLI failed: {result.stderr}"
        assert (tmp_dir / "output.svg").exists()
        assert (tmp_dir / "output.png").exists()

    def test_cli_auto_band_height_for_aspect_ratio(self, sample_video, tmp_dir):
        """Without --band-height, auto-computes band to match frame aspect ratio."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "6",
                "--output",
                str(tmp_dir / "output"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        # Sample video is 640x480 (4:3), frame aspect = 640/480 = 1.333
        # h = 50 * 2*pi / (6 * 1.333 + pi) = 314.16 / 11.14 = 28.2mm
        assert "auto" in result.stdout.lower()
        assert "28.2mm" in result.stdout

    def test_cli_explicit_band_height_shown_without_auto(self, sample_video, tmp_dir):
        """With explicit --band-height, should show the value without 'auto'."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "6",
                "--band-height",
                "15",
                "--output",
                str(tmp_dir / "output"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "15.0mm" in result.stdout

    def test_cli_band_height_too_large_errors(self, sample_video, tmp_dir):
        """--band-height larger than available space should error."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "6",
                "--band-height",
                "50",
                "--output",
                str(tmp_dir / "output"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        assert "band-height" in result.stderr.lower()

    def test_squash_warning_uses_band_height(self, sample_video, tmp_dir):
        """Squash warning should be based on band-height, not full radial depth."""
        # With --band-height 15 and 9 frames on 100mm disc:
        # mid_r = (50 + 35) / 2 = 42.5, wedge_rad = 2*pi/9 = 0.698
        # arc = 42.5 * 0.698 = 29.7, depth = 15, aspect = 1.98 → no warning
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "9",
                "--band-height",
                "15",
                "--output",
                str(tmp_dir / "output"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "squash" not in result.stderr.lower()


class TestSquashWarning:
    def test_explicit_band_height_squash_warning(self, sample_video, tmp_dir):
        """Explicit --band-height with too many frames should warn about squash."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "18",
                "--band-height",
                "40",
                "--output",
                str(tmp_dir / "output"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "squash" in result.stderr.lower()

    def test_explicit_band_height_no_squash_when_few_frames(self, sample_video, tmp_dir):
        """Explicit --band-height with few frames should not warn."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "6",
                "--band-height",
                "15",
                "--output",
                str(tmp_dir / "output"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "squash" not in result.stderr.lower()

    def test_squash_warning_suggests_max_frames(self, sample_video, tmp_dir):
        """Squash warning should suggest a max frame count."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "18",
                "--band-height",
                "40",
                "--output",
                str(tmp_dir / "output"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "--frames" in result.stderr

    def test_auto_band_height_never_squashes(self, sample_video, tmp_dir):
        """Auto-computed band-height should always produce ~1:1 aspect, no warning."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "18",
                "--output",
                str(tmp_dir / "output"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "squash" not in result.stderr.lower()


class TestCLIDryRun:
    def test_dry_run_produces_no_files(self, sample_video, tmp_dir):
        """--dry-run should print info but not create output files."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "6",
                "--output",
                str(tmp_dir / "output"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert not (tmp_dir / "output.svg").exists()
        assert not (tmp_dir / "output.png").exists()
        assert "frames" in result.stdout.lower() or "dry" in result.stdout.lower()

    def test_cli_produces_output_files(self, sample_video, tmp_dir):
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "6",
                "--output",
                str(tmp_dir / "output"),
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"CLI failed: {result.stderr}"
        assert (tmp_dir / "output.svg").exists()
        assert (tmp_dir / "output.png").exists()

    def test_dry_run_with_preview_gif_produces_no_gif(self, sample_video, tmp_dir):
        """--dry-run with --preview-gif should mention GIF but not create it."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "6",
                "--output",
                str(tmp_dir / "output"),
                "--preview-gif",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert not (tmp_dir / "output_preview.gif").exists()
        assert "gif" in result.stdout.lower()

    def test_cli_with_preview_gif_produces_gif(self, sample_video, tmp_dir):
        """--preview-gif should create a .gif file alongside SVG/PNG."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "6",
                "--output",
                str(tmp_dir / "output"),
                "--preview-gif",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"CLI failed: {result.stderr}"
        assert (tmp_dir / "output.svg").exists()
        assert (tmp_dir / "output.png").exists()
        assert (tmp_dir / "output_preview.gif").exists()
        assert (tmp_dir / "output_preview.gif").stat().st_size > 100

    def test_dry_run_with_preview_video_produces_no_mp4(self, sample_video, tmp_dir):
        """--dry-run with --preview-video should mention MP4 but not create it."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "6",
                "--output",
                str(tmp_dir / "output"),
                "--preview-video",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert not (tmp_dir / "output_preview.mp4").exists()
        assert "mp4" in result.stdout.lower()

    def test_cli_with_preview_video_produces_mp4(self, sample_video, tmp_dir):
        """--preview-video should create a .mp4 file alongside SVG/PNG."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames",
                "6",
                "--output",
                str(tmp_dir / "output"),
                "--preview-video",
                "--video-fps",
                "30",
                "--video-duration",
                "1",
                "--video-size",
                "240",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"CLI failed: {result.stderr}"
        assert (tmp_dir / "output.svg").exists()
        assert (tmp_dir / "output.png").exists()
        assert (tmp_dir / "output_preview.mp4").exists()
        assert (tmp_dir / "output_preview.mp4").stat().st_size > 100


class TestDebugFlag:
    def test_debug_flag_accepted(self, sample_video, tmp_dir):
        """--debug is a valid flag and does not cause an error."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames", "6",
                "--output", str(tmp_dir / "output"),
                "--debug",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"CLI failed: {result.stderr}"

    def test_debug_dry_run_mentions_debug(self, sample_video, tmp_dir):
        """--debug --dry-run mentions debug in output."""
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames", "6",
                "--output", str(tmp_dir / "output"),
                "--debug",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        combined = result.stdout.lower() + result.stderr.lower()
        assert "debug" in combined


class TestUpscale:
    def test_upscale_dry_run_accepted(self, sample_video, tmp_dir, capsys):
        """--upscale --dry-run should be accepted and mention upscaling."""
        with patch("zoetrope.find_waifu2x", return_value="/usr/bin/waifu2x-ncnn-vulkan"):
            rc = main([
                str(sample_video),
                "--frames", "6",
                "--upscale",
                "--output", str(tmp_dir / "output"),
                "--dry-run",
            ])
        assert rc == 0
        captured = capsys.readouterr()
        assert "waifu2x" in captured.out.lower()

    def test_upscale_errors_when_binary_not_found(self, sample_video, tmp_dir, capsys):
        """--upscale should error gracefully when binary is not on PATH."""
        with patch("zoetrope.find_waifu2x", return_value=None):
            rc = main([
                str(sample_video),
                "--frames", "6",
                "--upscale",
                "--output", str(tmp_dir / "output"),
            ])
        assert rc == 1
        captured = capsys.readouterr()
        assert "waifu2x-ncnn-vulkan" in captured.err.lower()
