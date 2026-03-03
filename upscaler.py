"""AI upscaling via waifu2x-ncnn-vulkan."""

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent


def find_waifu2x() -> str | None:
    """Locate the waifu2x-ncnn-vulkan binary.

    Checks PATH first, then falls back to ./tools/waifu2x/ relative to the
    project root.

    Returns:
        Absolute path to the binary, or None if not found.
    """
    path_result = shutil.which("waifu2x-ncnn-vulkan")
    if path_result:
        return path_result

    local_bin = PROJECT_ROOT / "tools" / "waifu2x" / "waifu2x-ncnn-vulkan"
    if local_bin.is_file():
        return str(local_bin)

    return None


def _run_waifu2x_pass(
    binary_path: str,
    input_path: str,
    output_path: str,
) -> None:
    """Run a single 2x waifu2x pass.

    Args:
        binary_path: Absolute path to the waifu2x-ncnn-vulkan binary.
        input_path: Path to the input image.
        output_path: Path where the upscaled output will be written.

    Raises:
        RuntimeError: If the binary exits with a non-zero status.
    """
    cmd = [
        binary_path,
        "-i", input_path,
        "-o", output_path,
        "-s", "2",
        "-n", "-1",
    ]

    # When using a local install, point to the adjacent models-cunet/ directory
    models_dir = Path(binary_path).parent / "models-cunet"
    if models_dir.is_dir():
        cmd.extend(["-m", str(models_dir)])

    logger.debug("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.stderr:
        logger.debug("waifu2x stderr: %s", result.stderr.strip())

    if result.returncode != 0:
        raise RuntimeError(
            f"waifu2x-ncnn-vulkan failed (exit {result.returncode}): "
            f"{result.stderr}"
        )


def upscale_frame(
    frame: np.ndarray,
    binary_path: str,
    scale: int = 4,
    debug_dir: Path | None = None,
    frame_index: int = 0,
) -> np.ndarray:
    """Upscale a single BGR frame using waifu2x.

    waifu2x-ncnn-vulkan supports a max 2x per pass, so 4x upscaling runs
    two consecutive 2x passes.

    Args:
        frame: BGR numpy array.
        binary_path: Absolute path to the waifu2x-ncnn-vulkan binary.
        scale: Upscale factor (2 or 4). @default 4
        debug_dir: When set, write intermediate frames here instead of a
            temp dir, and skip cleanup. @default None
        frame_index: Frame number used for debug filenames. @default 0

    Returns:
        Upscaled BGR numpy array.

    Raises:
        RuntimeError: If the binary exits with a non-zero status.
    """
    num_passes = 1 if scale <= 2 else 2

    if debug_dir is not None:
        work_dir = debug_dir
        prefix = f"frame_{frame_index:02d}"
        logger.debug("Debug dir for frame %d: %s", frame_index, debug_dir)
    else:
        work_dir = Path(tempfile.mkdtemp())
        prefix = None

    try:
        if prefix:
            input_path = str(work_dir / f"{prefix}_input.png")
        else:
            input_path = str(work_dir / "input.png")
        cv2.imwrite(input_path, frame)

        current_input = input_path
        for pass_num in range(num_passes):
            if prefix:
                output_path = str(work_dir / f"{prefix}_pass{pass_num}.png")
            else:
                output_path = str(work_dir / f"pass{pass_num}.png")
            _run_waifu2x_pass(binary_path, current_input, output_path)
            current_input = output_path

        upscaled = cv2.imread(current_input)
        if upscaled is None:
            raise RuntimeError(
                "waifu2x-ncnn-vulkan produced no output file. "
                "Check that model files exist alongside the binary."
            )
        if upscaled.mean() == 0 and frame.mean() > 0:
            raise RuntimeError(
                "waifu2x-ncnn-vulkan produced an all-black image. "
                "This usually means the model files are missing. "
                "Re-run setup_waifu2x.py to download models."
            )
        return upscaled
    finally:
        if debug_dir is None:
            shutil.rmtree(str(work_dir))


def upscale_frames(
    frames: list[np.ndarray],
    binary_path: str,
    scale: int = 4,
    debug_dir: Path | None = None,
) -> list[np.ndarray]:
    """Upscale a list of BGR frames using waifu2x.

    Args:
        frames: List of BGR numpy arrays.
        binary_path: Absolute path to the waifu2x-ncnn-vulkan binary.
        scale: Upscale factor. @default 4
        debug_dir: When set, preserve intermediate frames in this
            directory for inspection. @default None

    Returns:
        List of upscaled BGR numpy arrays.
    """
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        logger.debug("Upscale debug dir: %s", debug_dir)

    results = []
    total = len(frames)
    for i, frame in enumerate(frames):
        print(f"  Upscaling frame {i + 1}/{total}...")
        results.append(
            upscale_frame(
                frame, binary_path, scale,
                debug_dir=debug_dir, frame_index=i,
            )
        )
    return results
