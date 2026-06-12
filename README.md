# Zoetroper

A vinyl zoetrope center sticker generator. Takes a short video clip and produces a circular zoetrope animation graphic (SVG, PNG, and optionally an animated GIF preview) designed to be printed as a vinyl record center sticker.

## Example

Source video → generated sticker → animated preview:

<table>
<tr>
<td align="center"><strong>Input video</strong></td>
<td align="center"><strong>Sticker output</strong></td>
<td align="center"><strong>Animated preview</strong></td>
</tr>
<tr>
<td align="center">
<video src="Spinning_Barrels_Video_Generation_cropped.mp4" width="240" autoplay loop muted></video>
</td>
<td align="center">
<img src="zoetrope_sticker.png" width="240" alt="Generated zoetrope sticker (PNG)">
</td>
<td align="center">
<img src="zoetrope_sticker_preview.gif" width="240" alt="Animated GIF preview of the spinning sticker">
</td>
</tr>
</table>

Strobe video preview (simulates turntable + strobe on screen):

<video src="zoetrope_sticker_preview.mp4" width="320" autoplay loop muted></video>

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)

## Install

```bash
uv sync
```

## Usage

```bash
uv run python zoetrope.py <video> [options]
```

### Examples

Generate a black & white sticker from a video:

```bash
uv run python zoetrope.py my_animation.mp4
```

Generate a color sticker at 45 RPM with an animated GIF preview:

```bash
uv run python zoetrope.py my_animation.mp4 --style color --rpm 45 --preview-gif
```

Preview what would be generated without writing any files:

```bash
uv run python zoetrope.py my_animation.mp4 --dry-run
```

### Options

| Flag              | Default          | Description                             |
|-------------------|------------------|-----------------------------------------|
| `--frames`        | 18               | Number of animation frames to extract   |
| `--rpm`           | 33.33            | Record speed (33.33 or 45)              |
| `--diameter`      | 100              | Sticker diameter in mm                  |
| `--inner-radius`  | 10               | Inner hole radius in mm                 |
| `--band-height`   | (auto)           | Radial height of animation band in mm. When omitted, auto-computed to match the video's aspect ratio |
| `--style`         | bw               | Rendering style: `bw`, `gray`, `color`  |
| `--threshold`     | Otsu             | B&W threshold 0-255 (only `--style bw`). When omitted, Otsu's method picks the optimal threshold per-frame |
| `--direction`     | ccw              | Frame direction: `cw` or `ccw`          |
| `--rotate-offset` | 0                | Rotation offset in degrees              |
| `--camera-fps`    | 30               | Target camera fps (info display only)   |
| `--dpi`           | 300              | PNG output resolution                   |
| `--output`        | zoetrope_sticker | Output filename prefix                  |
| `--preview-gif`   | off              | Generate an animated GIF preview        |
| `--gif-size`      | 480              | GIF preview frame size in pixels        |
| `--preview-video` | off              | Generate an MP4 video for strobe testing|
| `--video-fps`     | 60               | Video preview frame rate                |
| `--video-duration` | 3.0             | Video preview duration in seconds       |
| `--video-size`    | 480              | Video preview frame size in pixels      |
| `--upscale`       | off              | AI upscale frames with waifu2x          |
| `--debug`         | off              | Enable verbose logging and save intermediate images at every pipeline stage into a `debug/` directory |
| `--dry-run`       | off              | Show plan without writing files         |

### Output files

By default, two files are created:

- `{output}.svg` -- vector sticker graphic (B&W style uses true vector paths; gray/color embeds a raster image)
- `{output}.png` -- print-ready raster with transparent background at the specified DPI

With `--preview-gif`, a third file is added:

- `{output}_preview.gif` -- animated GIF simulating the spinning disc as a camera would see it

With `--preview-video`, an MP4 video is added:

- `{output}_preview.mp4` -- smooth continuous-rotation video for strobe testing (play on a monitor, point a phone strobe app at the screen)

## Debug Mode

The `--debug` flag enables verbose logging and saves intermediate images from every pipeline stage into a `debug/` directory alongside the output. This is useful for diagnosing issues with frame extraction, processing, or composition.

```bash
uv run python zoetrope.py my_animation.mp4 --debug
```

The debug directory contains numbered subdirectories for each stage:

| Directory        | Contents                               |
|------------------|----------------------------------------|
| `1_extracted/`   | Raw frames as extracted from the video |
| `2_upscaled/`    | Frames after AI upscaling (if `--upscale` is used) |
| `3_processed/`   | Frames after style processing (bw/gray/color) |
| `4_wedges/`      | Individual polar-warped wedges and their masks |
| `5_composed/`    | Full composed disc and coverage mask   |
| `6_png/`         | Final PNG output copy                  |
| `7_gif/`         | Individual GIF animation frames (if `--preview-gif` is used) |
| `8_video/`       | Individual video flash frames (if `--preview-video` is used) |

## AI Upscaling

When your source video is low-resolution, the `--upscale` flag uses [waifu2x-ncnn-vulkan](https://github.com/nihui/waifu2x-ncnn-vulkan) to 4x upscale each frame before compositing. It uses the `models-cunet` model with no denoising (`-n -1`), which preserves line weights well for B&W line art.

Requires `waifu2x-ncnn-vulkan` on your PATH. It runs locally using your GPU via Vulkan — no PyTorch or CUDA needed.

### Install waifu2x-ncnn-vulkan

Run the setup script to automatically download and install to `./tools/waifu2x/`:

```bash
uv run python setup_waifu2x.py
```

Preview what the script will do without making changes:

```bash
uv run python setup_waifu2x.py --dry-run
```

Alternatively, you can manually download the binary from
[the releases page](https://github.com/nihui/waifu2x-ncnn-vulkan/releases)
and place it on your PATH.

### Usage

```bash
uv run python zoetrope.py low_res_video.mp4 --frames 18 --upscale
```

## How it works

1. **Extract** -- evenly-spaced frames are pulled from the input video.
2. **Process** -- frames are converted to the chosen style (black & white, grayscale, or color).
3. **Compose** -- each frame is polar-warped into a wedge and composited onto a circular disc.
4. **Output** -- the disc is rendered as SVG and PNG. The optional GIF preview rotates the composed disc one wedge per frame to simulate the stroboscopic playback effect.

## Running tests

```bash
uv run --with pytest pytest tests/ -v
```

## Restrobe: digital strobe from a slo-mo

`restrobe.py` does the opposite of the sticker generator: give it a high-fps
slo-mo of your *already-spinning* sticker on a turntable, and it resamples the
clip to one frame per wedge-advance. The disc appears frozen and the animation
plays in place — no physical strobe needed.

```bash
uv run python restrobe.py slomo.mov --frames 18 --rpm 33.33
```

It keeps every *n*th source frame where `n = fps / (rpm/60 × frames)` (a
fractional `n` is accumulated and rounded per pick so error never compounds),
then writes the kept frames as an MP4 at the true animation rate
(`rpm/60 × frames`, e.g. 10 fps for 18 frames at 33⅓).

| Option            | Default           | Meaning                                |
| ----------------- | ----------------- | -------------------------------------- |
| `--frames N`      | 18                | Wedges on the disc                     |
| `--rpm R`         | 33.33             | Record speed                           |
| `--fps F`         | read from file    | Source capture fps override            |
| `--playback MODE` | true              | `true` = real rate; `smooth` = 30 fps  |
| `--output-fps F`  | from `--playback` | Explicit playback fps (overrides mode) |
| `--output NAME`   | restrobed         | Output prefix → `NAME.mp4`             |
| `--size PX`       | native            | Downscale longest side                 |
| `--start-frame I` | 0                 | Skip lead-in source frames             |
| `--dry-run`       | off               | Print the plan, write nothing          |
| `--debug`         | off               | Verbose logging + dump kept frames     |

`--playback smooth` plays the same kept frames at 30 fps: smoother on screen,
but the animation runs faster than a real strobe-lit zoetrope (3× for 18 frames
at 33⅓). Use `--playback true` (the default) for the true zoetrope speed, or
`--output-fps` to set any rate yourself.

> **iPhone tip:** A slo-mo exported/shared from Photos is often time-stretched
> to 30 fps with the slowdown baked in. Feed the **original** high-fps capture,
> or pass the true `--fps`; otherwise the reported fps won't match reality and
> the lock will drift.
