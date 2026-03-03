"""Unit tests for setup_waifu2x.py (all network calls mocked)."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest


# Import the setup module
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup_waifu2x


class TestPlatformDetection:
    def test_linux(self):
        with patch("setup_waifu2x.sys") as mock_sys:
            mock_sys.platform = "linux"
            assert setup_waifu2x.detect_platform() == "linux"

    def test_macos(self):
        with patch("setup_waifu2x.sys") as mock_sys:
            mock_sys.platform = "darwin"
            assert setup_waifu2x.detect_platform() == "macos"

    def test_windows(self):
        with patch("setup_waifu2x.sys") as mock_sys:
            mock_sys.platform = "win32"
            assert setup_waifu2x.detect_platform() == "windows"

    def test_unsupported(self):
        with patch("setup_waifu2x.sys") as mock_sys:
            mock_sys.platform = "freebsd"
            with pytest.raises(SystemExit):
                setup_waifu2x.detect_platform()


class TestDryRun:
    def test_dry_run_does_not_download(self, tmp_path, capsys):
        """--dry-run prints the plan but does not download or extract."""
        with (
            patch("setup_waifu2x.detect_platform", return_value="linux"),
            patch("setup_waifu2x.PROJECT_ROOT", tmp_path),
            patch("setup_waifu2x.urllib.request.urlretrieve") as mock_download,
        ):
            setup_waifu2x.main(dry_run=True)

        mock_download.assert_not_called()
        assert not (tmp_path / "tools" / "waifu2x").exists()

        output = capsys.readouterr().out
        assert "dry run" in output.lower() or "Dry run" in output

    def test_dry_run_shows_url(self, tmp_path, capsys):
        """--dry-run output includes the download URL."""
        with (
            patch("setup_waifu2x.detect_platform", return_value="linux"),
            patch("setup_waifu2x.PROJECT_ROOT", tmp_path),
            patch("setup_waifu2x.urllib.request.urlretrieve"),
        ):
            setup_waifu2x.main(dry_run=True)

        output = capsys.readouterr().out
        assert "waifu2x-ncnn-vulkan-20250915-linux.zip" in output


class TestInstall:
    def test_extracts_to_tools_dir(self, tmp_path):
        """The binary is extracted to tools/waifu2x/ under the project root."""
        zip_content = self._make_fake_zip(tmp_path)

        with (
            patch("setup_waifu2x.detect_platform", return_value="linux"),
            patch("setup_waifu2x.PROJECT_ROOT", tmp_path),
            patch(
                "setup_waifu2x.urllib.request.urlretrieve",
                side_effect=lambda url, path: self._write_fake_zip(path, zip_content),
            ),
            patch("setup_waifu2x.subprocess.run", return_value=MagicMock(returncode=0)),
        ):
            setup_waifu2x.main(dry_run=False)

        install_dir = tmp_path / "tools" / "waifu2x"
        assert install_dir.exists()
        assert (install_dir / "waifu2x-ncnn-vulkan").exists()
        assert (install_dir / "models-cunet").is_dir()
        assert (install_dir / "models-cunet" / "noise0_model.param").exists()

    def _make_fake_zip(self, tmp_path):
        """Create a minimal fake zip matching the waifu2x release structure.

        The waifu2x release zip nests files in a versioned subdirectory:
        waifu2x-ncnn-vulkan-20250915-linux/waifu2x-ncnn-vulkan
        waifu2x-ncnn-vulkan-20250915-linux/models-cunet/...
        """
        import io
        import zipfile

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            prefix = "waifu2x-ncnn-vulkan-20250915-linux/"
            zf.writestr(prefix + "waifu2x-ncnn-vulkan", "#!/bin/sh\necho ok\n")
            zf.writestr(prefix + "models-cunet/noise0_model.param", "param data")
            zf.writestr(prefix + "models-cunet/noise0_model.bin", "bin data")
        return buf.getvalue()

    def _write_fake_zip(self, path, content):
        """Write pre-made zip bytes to the given path."""
        Path(path).write_bytes(content)
