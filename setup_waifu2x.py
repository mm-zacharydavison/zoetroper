#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.8"
# dependencies = []
# ///
"""Download and install waifu2x-ncnn-vulkan to ./tools/waifu2x/."""

import argparse
import os
import shutil
import stat
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

RELEASE_TAG = "20250915"
BASE_URL = (
    "https://github.com/nihui/waifu2x-ncnn-vulkan/releases/download"
    f"/{RELEASE_TAG}"
)

PROJECT_ROOT = Path(__file__).resolve().parent


def detect_platform() -> str:
    """Map sys.platform to the release asset platform suffix.

    Returns:
        One of 'linux', 'macos', or 'windows'.

    Raises:
        SystemExit: If the platform is not supported.
    """
    platform = sys.platform
    if platform.startswith("linux"):
        return "linux"
    elif platform == "darwin":
        return "macos"
    elif platform == "win32":
        return "windows"
    else:
        print(f"Error: unsupported platform '{platform}'", file=sys.stderr)
        raise SystemExit(1)


def main(dry_run: bool = False) -> None:
    platform_name = detect_platform()
    zip_name = f"waifu2x-ncnn-vulkan-{RELEASE_TAG}-{platform_name}.zip"
    url = f"{BASE_URL}/{zip_name}"
    install_dir = PROJECT_ROOT / "tools" / "waifu2x"

    binary_name = "waifu2x-ncnn-vulkan"
    if platform_name == "windows":
        binary_name += ".exe"

    print(f"Platform:    {platform_name}")
    print(f"Asset:       {zip_name}")
    print(f"URL:         {url}")
    print(f"Install dir: {install_dir}")

    if dry_run:
        print("\n[Dry run] Would download, extract, and verify. No changes made.")
        return

    # Download
    install_dir.mkdir(parents=True, exist_ok=True)
    zip_path = install_dir / zip_name
    print(f"\nDownloading {zip_name}...")
    urllib.request.urlretrieve(url, str(zip_path))
    print(f"Downloaded {zip_path.stat().st_size / 1024 / 1024:.1f} MB")

    # Extract
    print("Extracting...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(install_dir)
    zip_path.unlink()

    # Release zips nest everything in a versioned subdirectory — flatten
    subdirs = [
        d for d in install_dir.iterdir()
        if d.is_dir() and d.name != "models-cunet"
    ]
    if len(subdirs) == 1 and (subdirs[0] / binary_name).exists():
        nested_dir = subdirs[0]
        for item in nested_dir.iterdir():
            dest = install_dir / item.name
            if dest.exists():
                if dest.is_dir():
                    shutil.rmtree(dest)
                else:
                    dest.unlink()
            item.rename(dest)
        nested_dir.rmdir()

    # Set executable permission (Linux/macOS)
    binary_path = install_dir / binary_name
    if sys.platform != "win32" and binary_path.exists():
        binary_path.chmod(binary_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)

    # Verify — the binary prints usage to stderr and exits with 255 for -h,
    # so check for the usage string rather than a zero exit code
    print("Verifying...")
    result = subprocess.run(
        [str(binary_path), "-h"],
        capture_output=True,
        text=True,
    )
    if "Usage" in result.stdout or "Usage" in result.stderr:
        print(f"OK: {binary_path}")
    else:
        print(
            f"Warning: binary exited with code {result.returncode}",
            file=sys.stderr,
        )
        print(result.stderr, file=sys.stderr)

    print("\nDone. You can now use --upscale with zoetrope.py.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download and install waifu2x-ncnn-vulkan"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making changes",
    )
    args = parser.parse_args()
    main(dry_run=args.dry_run)
