"""Tests for --debug pipeline image output."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image

from composer import compose_disc
from gif_output import generate_gif
from zoetrope import main


class TestComposeDiscDebugDir:
    """compose_disc should save individual wedge images when debug_dir is set."""

    def test_saves_wedge_images(self, tmp_dir):
        """Each wedge should be saved as a PNG in the debug_dir."""
        frames = [np.full((100, 100), 128, dtype=np.uint8) for _ in range(6)]
        debug_dir = tmp_dir / "wedges"

        compose_disc(
            frames,
            canvas_size=400,
            inner_radius_px=40,
            outer_radius_px=180,
            direction="ccw",
            debug_dir=debug_dir,
        )

        assert debug_dir.exists()
        for i in range(6):
            assert (debug_dir / f"wedge_{i:02d}.png").exists()

    def test_saves_wedge_mask_images(self, tmp_dir):
        """Each wedge mask should be saved as a grayscale PNG."""
        frames = [np.full((100, 100), 128, dtype=np.uint8) for _ in range(6)]
        debug_dir = tmp_dir / "wedges"

        compose_disc(
            frames,
            canvas_size=400,
            inner_radius_px=40,
            outer_radius_px=180,
            direction="ccw",
            debug_dir=debug_dir,
        )

        for i in range(6):
            mask_path = debug_dir / f"wedge_{i:02d}_mask.png"
            assert mask_path.exists()
            # Mask should be a grayscale image (0 or 255)
            img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            assert img is not None
            unique = set(np.unique(img))
            assert unique <= {0, 255}

    def test_no_debug_dir_by_default(self, tmp_dir):
        """Without debug_dir, no files should be created."""
        frames = [np.full((100, 100), 128, dtype=np.uint8) for _ in range(6)]

        compose_disc(
            frames,
            canvas_size=400,
            inner_radius_px=40,
            outer_radius_px=180,
            direction="ccw",
        )

        # tmp_dir should be empty (no wedge files created)
        assert list(tmp_dir.iterdir()) == []

    def test_color_wedge_images(self, tmp_dir):
        """Color frames should produce color wedge images."""
        frames = [np.full((100, 100, 3), 128, dtype=np.uint8) for _ in range(4)]
        debug_dir = tmp_dir / "wedges"

        compose_disc(
            frames,
            canvas_size=400,
            inner_radius_px=40,
            outer_radius_px=180,
            direction="ccw",
            debug_dir=debug_dir,
        )

        wedge_img = cv2.imread(str(debug_dir / "wedge_00.png"))
        assert wedge_img is not None
        assert wedge_img.ndim == 3


class TestGenerateGifDebugDir:
    """generate_gif should save rotated frames when debug_dir is set."""

    def test_saves_rotated_frames(self, tmp_dir):
        disc = np.full((200, 200), 128, dtype=np.uint8)
        mask = np.zeros((200, 200), dtype=bool)
        y, x = np.ogrid[:200, :200]
        dist_sq = (x - 100) ** 2 + (y - 100) ** 2
        mask[(dist_sq <= 95**2) & (dist_sq >= 20**2)] = True

        debug_dir = tmp_dir / "gif_frames"

        frames, _ = generate_gif(
            disc, mask, num_frames=6, debug_dir=debug_dir,
        )

        assert debug_dir.exists()
        for i in range(6):
            frame_path = debug_dir / f"frame_{i:02d}.png"
            assert frame_path.exists()
            img = Image.open(str(frame_path))
            assert img.mode == "RGBA"

    def test_no_debug_dir_by_default(self, tmp_dir):
        disc = np.full((200, 200), 128, dtype=np.uint8)
        mask = np.zeros((200, 200), dtype=bool)
        y, x = np.ogrid[:200, :200]
        dist_sq = (x - 100) ** 2 + (y - 100) ** 2
        mask[(dist_sq <= 95**2) & (dist_sq >= 20**2)] = True

        generate_gif(disc, mask, num_frames=6)

        # tmp_dir should be empty
        assert list(tmp_dir.iterdir()) == []


class TestCLIDebugOutput:
    """CLI --debug should create debug/ directory with numbered stage subdirectories."""

    def test_debug_creates_directory_structure(self, sample_video, tmp_dir):
        """--debug should create debug/ with stage subdirectories."""
        output_prefix = str(tmp_dir / "output")
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames", "6",
                "--output", output_prefix,
                "--debug",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"CLI failed: {result.stderr}"

        debug_dir = tmp_dir / "debug"
        assert debug_dir.exists(), "debug/ directory not created"

        # Check stage subdirectories exist
        assert (debug_dir / "1_extracted").is_dir()
        assert (debug_dir / "3_processed").is_dir()
        assert (debug_dir / "4_wedges").is_dir()
        assert (debug_dir / "5_composed").is_dir()
        assert (debug_dir / "6_png").is_dir()

    def test_debug_extracted_frames(self, sample_video, tmp_dir):
        """Stage 1 should save extracted raw frames."""
        output_prefix = str(tmp_dir / "output")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames", "6",
                "--output", output_prefix,
                "--debug",
            ],
            capture_output=True,
            text=True,
        )

        extracted_dir = tmp_dir / "debug" / "1_extracted"
        pngs = sorted(extracted_dir.glob("*.png"))
        assert len(pngs) == 6

    def test_debug_processed_frames(self, sample_video, tmp_dir):
        """Stage 3 should save processed frames."""
        output_prefix = str(tmp_dir / "output")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames", "6",
                "--output", output_prefix,
                "--debug",
            ],
            capture_output=True,
            text=True,
        )

        processed_dir = tmp_dir / "debug" / "3_processed"
        pngs = sorted(processed_dir.glob("*.png"))
        assert len(pngs) == 6

    def test_debug_wedge_images(self, sample_video, tmp_dir):
        """Stage 4 should save individual wedge + mask images."""
        output_prefix = str(tmp_dir / "output")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames", "6",
                "--output", output_prefix,
                "--debug",
            ],
            capture_output=True,
            text=True,
        )

        wedges_dir = tmp_dir / "debug" / "4_wedges"
        wedge_imgs = sorted(wedges_dir.glob("wedge_*.png"))
        # 6 wedges + 6 masks = 12 files
        assert len(wedge_imgs) == 12

    def test_debug_composed_disc(self, sample_video, tmp_dir):
        """Stage 5 should save composed disc and coverage mask."""
        output_prefix = str(tmp_dir / "output")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames", "6",
                "--output", output_prefix,
                "--debug",
            ],
            capture_output=True,
            text=True,
        )

        composed_dir = tmp_dir / "debug" / "5_composed"
        assert (composed_dir / "disc.png").exists()
        assert (composed_dir / "coverage_mask.png").exists()

    def test_debug_png_output(self, sample_video, tmp_dir):
        """Stage 6 should save the final PNG."""
        output_prefix = str(tmp_dir / "output")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames", "6",
                "--output", output_prefix,
                "--debug",
            ],
            capture_output=True,
            text=True,
        )

        png_dir = tmp_dir / "debug" / "6_png"
        assert (png_dir / "output.png").exists()

    def test_debug_gif_frames(self, sample_video, tmp_dir):
        """Stage 7 should save GIF frames when --preview-gif is used."""
        output_prefix = str(tmp_dir / "output")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames", "6",
                "--output", output_prefix,
                "--debug",
                "--preview-gif",
            ],
            capture_output=True,
            text=True,
        )

        gif_dir = tmp_dir / "debug" / "7_gif"
        assert gif_dir.exists()
        pngs = sorted(gif_dir.glob("*.png"))
        assert len(pngs) == 6

    def test_debug_no_gif_dir_without_preview_gif(self, sample_video, tmp_dir):
        """Stage 7 should NOT exist when --preview-gif is not used."""
        output_prefix = str(tmp_dir / "output")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames", "6",
                "--output", output_prefix,
                "--debug",
            ],
            capture_output=True,
            text=True,
        )

        gif_dir = tmp_dir / "debug" / "7_gif"
        assert not gif_dir.exists()

    def test_no_debug_dir_without_flag(self, sample_video, tmp_dir):
        """Without --debug, no debug/ directory should be created."""
        output_prefix = str(tmp_dir / "output")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames", "6",
                "--output", output_prefix,
            ],
            capture_output=True,
            text=True,
        )

        debug_dir = tmp_dir / "debug"
        assert not debug_dir.exists()

    def test_debug_dry_run_mentions_debug_dir(self, sample_video, tmp_dir):
        """--debug --dry-run should mention the debug directory."""
        output_prefix = str(tmp_dir / "output")
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "zoetrope.py"),
                str(sample_video),
                "--frames", "6",
                "--output", output_prefix,
                "--debug",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        combined = result.stdout + result.stderr
        assert "debug/" in combined.lower() or "debug\\" in combined.lower()
