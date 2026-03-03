"""Unit tests for the upscaler module (all subprocess calls mocked)."""

from unittest.mock import MagicMock, patch, call
from pathlib import Path

import numpy as np
import pytest

from upscaler import find_waifu2x, upscale_frame, upscale_frames


class TestFindWaifu2x:
    def test_found_on_path(self):
        """Returns the binary path when waifu2x-ncnn-vulkan is on PATH."""
        with patch("upscaler.shutil.which", return_value="/usr/bin/waifu2x-ncnn-vulkan"):
            result = find_waifu2x()
        assert result == "/usr/bin/waifu2x-ncnn-vulkan"

    def test_path_takes_priority_over_local(self, tmp_path):
        """PATH binary is preferred over the local tools/ install."""
        local_bin = tmp_path / "tools" / "waifu2x" / "waifu2x-ncnn-vulkan"
        local_bin.parent.mkdir(parents=True)
        local_bin.touch()
        local_bin.chmod(0o755)

        with patch("upscaler.shutil.which", return_value="/usr/bin/waifu2x-ncnn-vulkan"):
            result = find_waifu2x()
        assert result == "/usr/bin/waifu2x-ncnn-vulkan"

    def test_falls_back_to_local_install(self, tmp_path, monkeypatch):
        """Falls back to ./tools/waifu2x/ when not on PATH."""
        tools_dir = tmp_path / "tools" / "waifu2x"
        tools_dir.mkdir(parents=True)
        local_bin = tools_dir / "waifu2x-ncnn-vulkan"
        local_bin.touch()
        local_bin.chmod(0o755)

        # Point the module-level PROJECT_ROOT to tmp_path
        monkeypatch.setattr("upscaler.PROJECT_ROOT", tmp_path)

        with patch("upscaler.shutil.which", return_value=None):
            result = find_waifu2x()
        assert result == str(local_bin)

    def test_not_found_anywhere(self):
        """Returns None when not on PATH and no local install exists."""
        with patch("upscaler.shutil.which", return_value=None):
            # Use a non-existent PROJECT_ROOT so local fallback also fails
            with patch("upscaler.PROJECT_ROOT", Path("/nonexistent")):
                result = find_waifu2x()
        assert result is None


class TestUpscaleFrameModelPath:
    def test_local_binary_passes_model_dir(self, tmp_path):
        """When binary is under tools/waifu2x/, -m points to adjacent models-cunet/ dir."""
        tools_dir = tmp_path / "tools" / "waifu2x"
        tools_dir.mkdir(parents=True)
        binary_path = str(tools_dir / "waifu2x-ncnn-vulkan")
        models_dir = tools_dir / "models-cunet"
        models_dir.mkdir()

        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        upscaled = np.ones((256, 256, 3), dtype=np.uint8)

        mock_run = MagicMock(return_value=MagicMock(returncode=0))

        with (
            patch("upscaler.subprocess.run", mock_run),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.cv2.imread", return_value=upscaled),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path / "work")),
            patch("upscaler.shutil.rmtree"),
        ):
            (tmp_path / "work").mkdir(exist_ok=True)
            upscale_frame(frame, binary_path, scale=4)

        # Both passes should contain -m flag pointing to models-cunet
        assert mock_run.call_count == 2
        for c in mock_run.call_args_list:
            cmd = c[0][0]
            assert "-m" in cmd
            m_idx = cmd.index("-m")
            assert cmd[m_idx + 1] == str(models_dir)

    def test_system_binary_no_model_flag(self, tmp_path):
        """When binary is a system path (not under tools/), no -m flag is added."""
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        upscaled = np.ones((256, 256, 3), dtype=np.uint8)

        mock_run = MagicMock(return_value=MagicMock(returncode=0))

        with (
            patch("upscaler.subprocess.run", mock_run),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.cv2.imread", return_value=upscaled),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree"),
        ):
            upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan", scale=4)

        for c in mock_run.call_args_list:
            cmd = c[0][0]
            assert "-m" not in cmd


class TestUpscaleFrameValidation:
    def test_raises_on_none_output(self, tmp_path):
        """Raises RuntimeError when cv2.imread returns None (no output file)."""
        frame = np.ones((64, 64, 3), dtype=np.uint8) * 128

        with (
            patch("upscaler.subprocess.run", return_value=MagicMock(returncode=0)),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.cv2.imread", return_value=None),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree"),
        ):
            with pytest.raises(RuntimeError, match="no output file"):
                upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan")

    def test_raises_on_all_black_output(self, tmp_path):
        """Raises RuntimeError when output is all-black (missing models)."""
        frame = np.ones((64, 64, 3), dtype=np.uint8) * 128
        black_output = np.zeros((256, 256, 3), dtype=np.uint8)

        with (
            patch("upscaler.subprocess.run", return_value=MagicMock(returncode=0)),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.cv2.imread", return_value=black_output),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree"),
        ):
            with pytest.raises(RuntimeError, match="all-black"):
                upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan")

    def test_allows_black_output_for_black_input(self, tmp_path):
        """Does not raise when both input and output are black (legitimate)."""
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        black_output = np.zeros((256, 256, 3), dtype=np.uint8)

        with (
            patch("upscaler.subprocess.run", return_value=MagicMock(returncode=0)),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.cv2.imread", return_value=black_output),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree"),
        ):
            result = upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan")
        assert result.mean() == 0


class TestUpscaleFrame:
    def test_calls_binary_with_correct_args(self, tmp_path):
        """Verifies the subprocess call uses waifu2x args: -s 2 -n -1."""
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        upscaled = np.ones((256, 256, 3), dtype=np.uint8) * 128

        mock_run = MagicMock(return_value=MagicMock(returncode=0))

        with (
            patch("upscaler.subprocess.run", mock_run),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.cv2.imread", return_value=upscaled),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree"),
        ):
            upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan", scale=4)

        # Should be called twice (two 2x passes for 4x total)
        assert mock_run.call_count == 2
        for c in mock_run.call_args_list:
            cmd = c[0][0]
            assert cmd[0] == "/usr/bin/waifu2x-ncnn-vulkan"
            assert "-i" in cmd
            assert "-o" in cmd
            assert "-s" in cmd
            s_idx = cmd.index("-s")
            assert cmd[s_idx + 1] == "2"
            assert "-n" in cmd
            n_idx = cmd.index("-n")
            assert cmd[n_idx + 1] == "-1"

    def test_two_pass_upscaling(self, tmp_path):
        """4x upscale runs the binary twice (2x each pass), chaining output→input."""
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        upscaled = np.ones((256, 256, 3), dtype=np.uint8) * 200

        mock_run = MagicMock(return_value=MagicMock(returncode=0))

        with (
            patch("upscaler.subprocess.run", mock_run),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.cv2.imread", return_value=upscaled),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree"),
        ):
            result = upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan", scale=4)

        assert mock_run.call_count == 2
        # First pass output feeds into second pass input
        first_cmd = mock_run.call_args_list[0][0][0]
        second_cmd = mock_run.call_args_list[1][0][0]
        first_output = first_cmd[first_cmd.index("-o") + 1]
        second_input = second_cmd[second_cmd.index("-i") + 1]
        assert first_output == second_input

    def test_single_pass_for_scale_2(self, tmp_path):
        """2x upscale runs the binary only once."""
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        upscaled_2x = np.ones((128, 128, 3), dtype=np.uint8) * 128

        mock_run = MagicMock(return_value=MagicMock(returncode=0))

        with (
            patch("upscaler.subprocess.run", mock_run),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.cv2.imread", return_value=upscaled_2x),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree"),
        ):
            result = upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan", scale=2)

        mock_run.assert_called_once()

    def test_returns_upscaled_result(self, tmp_path):
        """Returns the BGR array read from the upscaler output."""
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        upscaled = np.ones((256, 256, 3), dtype=np.uint8) * 200

        with (
            patch("upscaler.subprocess.run", return_value=MagicMock(returncode=0)),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.cv2.imread", return_value=upscaled),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree"),
        ):
            result = upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan")

        assert result.shape == (256, 256, 3)
        assert np.all(result == 200)

    def test_raises_on_nonzero_exit(self, tmp_path):
        """Raises RuntimeError when the binary exits with non-zero status."""
        frame = np.zeros((64, 64, 3), dtype=np.uint8)

        mock_result = MagicMock(returncode=1, stderr="segfault")

        with (
            patch("upscaler.subprocess.run", return_value=mock_result),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree"),
        ):
            with pytest.raises(RuntimeError, match="waifu2x-ncnn-vulkan failed"):
                upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan")

    def test_cleans_up_temp_dir(self, tmp_path):
        """Temp directory is cleaned up even on success."""
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        upscaled = np.ones((256, 256, 3), dtype=np.uint8)

        mock_rmtree = MagicMock()

        with (
            patch("upscaler.subprocess.run", return_value=MagicMock(returncode=0)),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.cv2.imread", return_value=upscaled),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree", mock_rmtree),
        ):
            upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan")

        mock_rmtree.assert_called_once_with(str(tmp_path))

    def test_cleans_up_temp_dir_on_failure(self, tmp_path):
        """Temp directory is cleaned up even when the binary fails."""
        frame = np.zeros((64, 64, 3), dtype=np.uint8)

        mock_rmtree = MagicMock()

        with (
            patch("upscaler.subprocess.run", return_value=MagicMock(returncode=1, stderr="error")),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree", mock_rmtree),
        ):
            with pytest.raises(RuntimeError):
                upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan")

        mock_rmtree.assert_called_once_with(str(tmp_path))


class TestUpscaleFrameDebugDir:
    def test_debug_dir_preserves_frames(self, tmp_path):
        """When debug_dir is set, input is written there and passes target the debug dir."""
        debug_dir = tmp_path / "debug_upscale"
        debug_dir.mkdir()

        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        upscaled = np.ones((256, 256, 3), dtype=np.uint8) * 128

        mock_run = MagicMock(return_value=MagicMock(returncode=0, stderr=""))

        with (
            patch("upscaler.subprocess.run", mock_run),
            patch("upscaler.cv2.imread", return_value=upscaled),
        ):
            upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan", scale=4,
                          debug_dir=debug_dir, frame_index=0)

        # Input file is written to debug dir by cv2.imwrite
        assert (debug_dir / "frame_00_input.png").exists()

        # Pass output paths (written by waifu2x) should target the debug dir
        for c in mock_run.call_args_list:
            cmd = c[0][0]
            output_path = cmd[cmd.index("-o") + 1]
            assert output_path.startswith(str(debug_dir))

    def test_debug_dir_names_by_index(self, tmp_path):
        """Debug filenames include the frame index."""
        debug_dir = tmp_path / "debug_upscale"
        debug_dir.mkdir()

        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        upscaled = np.ones((256, 256, 3), dtype=np.uint8) * 128

        mock_run = MagicMock(return_value=MagicMock(returncode=0, stderr=""))

        with (
            patch("upscaler.subprocess.run", mock_run),
            patch("upscaler.cv2.imread", return_value=upscaled),
        ):
            upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan", scale=4,
                          debug_dir=debug_dir, frame_index=5)

        # Input file is written with the frame index prefix
        assert (debug_dir / "frame_05_input.png").exists()

        # All subprocess output paths use the frame_05 prefix
        for c in mock_run.call_args_list:
            cmd = c[0][0]
            output_path = Path(cmd[cmd.index("-o") + 1])
            assert output_path.name.startswith("frame_05_")

    def test_no_cleanup_when_debug_dir_set(self, tmp_path):
        """When debug_dir is set, shutil.rmtree is NOT called."""
        debug_dir = tmp_path / "debug_upscale"
        debug_dir.mkdir()

        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        upscaled = np.ones((256, 256, 3), dtype=np.uint8) * 128

        mock_rmtree = MagicMock()

        with (
            patch("upscaler.subprocess.run",
                  return_value=MagicMock(returncode=0, stderr="")),
            patch("upscaler.cv2.imread", return_value=upscaled),
            patch("upscaler.shutil.rmtree", mock_rmtree),
        ):
            upscale_frame(frame, "/usr/bin/waifu2x-ncnn-vulkan", scale=4,
                          debug_dir=debug_dir, frame_index=0)

        mock_rmtree.assert_not_called()


class TestUpscaleFrames:
    def test_processes_all_frames(self, tmp_path):
        """All frames in the list are upscaled."""
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(4)]
        upscaled = np.ones((256, 256, 3), dtype=np.uint8)

        with (
            patch("upscaler.subprocess.run", return_value=MagicMock(returncode=0)),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.cv2.imread", return_value=upscaled),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree"),
        ):
            results = upscale_frames(frames, "/usr/bin/waifu2x-ncnn-vulkan")

        assert len(results) == 4
        assert all(r.shape == (256, 256, 3) for r in results)

    def test_prints_progress(self, tmp_path, capsys):
        """Progress messages are printed for each frame."""
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(3)]
        upscaled = np.ones((256, 256, 3), dtype=np.uint8)

        with (
            patch("upscaler.subprocess.run", return_value=MagicMock(returncode=0)),
            patch("upscaler.cv2.imwrite", return_value=True),
            patch("upscaler.cv2.imread", return_value=upscaled),
            patch("upscaler.tempfile.mkdtemp", return_value=str(tmp_path)),
            patch("upscaler.shutil.rmtree"),
        ):
            upscale_frames(frames, "/usr/bin/waifu2x-ncnn-vulkan")

        captured = capsys.readouterr()
        assert "Upscaling frame 1/3" in captured.out
        assert "Upscaling frame 2/3" in captured.out
        assert "Upscaling frame 3/3" in captured.out
