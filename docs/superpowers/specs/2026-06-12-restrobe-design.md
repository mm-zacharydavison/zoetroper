# Restrobe — Digital Strobe from a Slo-Mo Video

**Date:** 2026-06-12
**Status:** Approved design, pending implementation

## Purpose

Take a high-fps slo-mo video of a *physically spinning* zoetrope sticker and
resample it down to exactly one frame per wedge-advance. The result is a video
where the spinning disc appears frozen in place and the painted animation plays
— a digital strobe, achieved purely by frame selection.

This is the inverse of the existing `zoetrope.py` flow: that tool *generates*
a printable sticker from source art; `restrobe.py` *consumes* a real-world
recording of the finished sticker on a turntable.

## The Math

```
rps          = rpm / 60
step         = video_fps / (rps × frames)   # source frames per one-wedge advance
kept index k = round(k × step)              # k = 0,1,2… while < total_frames
output_fps   = rps × frames                 # true animation rate (default)
```

`step` is generally fractional (e.g. 24.0 at 240 fps / 33.33 rpm / 18 frames;
21.6 at a real 33⅓ rpm). It is accumulated as a float and rounded at each pick
(`round(k × step)`), so rounding error never compounds across the clip. This is
exactly "extract every nth frame" with `n` allowed to be non-integer.

Playing the kept frames back at `output_fps = rps × frames` reproduces the speed
a real strobe-lit zoetrope would show. Each kept frame has the disc advanced by
one wedge, so wedge `k+1` sits where wedge `k` was → the disc looks stationary
while the animation advances.

### Worked example

240 fps slo-mo, 33.33 rpm, 18 frames:
- `rps = 0.5555`
- `step = 240 / (0.5555 × 18) = 24.0`
- kept indices: 0, 24, 48, 72, …
- `output_fps = 0.5555 × 18 = 10.0`

## CLI

Flag names mirror `zoetrope.py` where they overlap (`--frames`, `--rpm`,
`--output`, `--dry-run`, `--debug`).

```
uv run python restrobe.py <slomo_video> [options]
  --frames N        Wedges on the disc                      (default: 18)
  --rpm R           Record speed                            (default: 33.33)
  --fps F           Source capture fps override             (default: read from file)
  --output-fps F    Playback fps                            (default: rps × frames)
  --output NAME     Output prefix → NAME.mp4                (default: restrobed)
  --size PX         Downscale longest side to PX            (default: native)
  --start-frame I   Skip lead-in source frames             (default: 0)
  --dry-run         Print the plan, write nothing
  --debug           Verbose logging + dump kept frames to debug/
```

## Components

### `restrobe.py` (new, entry point)
Argument parsing, validation, orchestration, and an info printout (wedge rate,
computed `step`, kept-frame count, output duration) in the same style as
`zoetrope.py`. Uses the `uv` inline-script header consistent with the repo.

### `resampler.py` (new module)
Splits pure index math from I/O so the math is the natural TDD target.

- `compute_indices(total_frames, video_fps, rpm, frames, start_frame) -> list[int]`
  Pure function. Returns the source frame indices to keep. Raises `ValueError`
  when `step < 1`.
- `extract_indexed_frames(video_path, indices, size) -> list[np.ndarray]`
  Reads the specific frames at `indices` via cv2 (`CAP_PROP_POS_FRAMES`),
  optionally resizing the longest side to `size`. Returns BGR arrays.

### Reused as-is
- `extractor.get_video_info` — source fps and dimensions.
- `video_output.save_video` — MP4 writer.

## Validation / Edge Cases

- `step < 1` → **error**: source fps too low for this rpm × frames combination
  (input is not a slo-mo, or `--fps` is wrong).
- `step < 2` → **warn**: undersampled; the animation will look rough.
- Fewer than `frames` kept indices → **warn**: clip too short for a full loop.
- **iPhone slo-mo gotcha** (documented in `--help` and printed at runtime): a
  slo-mo shared or exported from Photos is often *time-stretched to 30 fps* with
  the slowdown baked in. Feed the original high-fps capture, or pass the true
  `--fps`; otherwise the file's reported fps will not match reality and the lock
  will drift.

## Testing (TDD)

Write failing tests first for `resampler.compute_indices`:
1. Known integer case: 240 fps / 33.33 rpm / 18 frames → `step` 24, indices
   `[0, 24, 48, …]`.
2. Fractional-step rounding: indices use `round(k × step)`, with no compounding
   drift over a long clip.
3. `start_frame` offset shifts all indices by the offset.
4. `step < 1` raises `ValueError`.

A smoke test exercises `extract_indexed_frames` + `save_video` on a tiny
synthetic clip to confirm the end-to-end path writes a valid MP4.

## Out of Scope (deferred)

Per the "naive resample first" decision:
- Optical drift / phase-lock correction for real-world turntable speed error.
- Auto-centering or stabilization of the disc within the frame.

These can be added later if the naive resample visibly drifts.
