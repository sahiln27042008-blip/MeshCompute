# Fern-Style Blender Template (CPU-Optimized + 20-Shard CI)

Standalone template kept outside `chess-shorts-engine` so your frozen chess pipeline stays untouched.

## What's Inside
- `fern_scene.py` — Headless Blender (`bpy`) scene:
  - Nishita dawn sky (`sun_elevation = 4.5°`)
  - Bounded volumetric fog box (single-scatter, `volume_bounces=0`, `volume_step_rate=2.0`, `volume_max_steps=32` — much faster than infinite world volume on CPU Cycles)
  - Wet procedural slate ground plane
  - Hero object: imports `--glb path/to/hero.glb` (auto-scaled to `2.8m` and grounded at `z=0`), or falls back to a procedural dark monolith with an amber emissive slit
  - Receding depth pillars for fog parallax
  - Slow 50mm camera push-in (`y=-10.8` → `-7.2`)
- `render_20shards.yml` — GitHub Actions workflow splitting frames across **20 concurrent Ubuntu CPU runners**, then stitching them into `fern_preview.mp4` with `ffmpeg`.

## Quick Local Test (Low-Res Speed Benchmark)
```bash
blender --background --python fern_scene.py -- \
  --out ./frames --start 1 --end 24 --total-frames 120 \
  --width 640 --height 360 --samples 24
```

With a custom hero `.glb`:
```bash
blender --background --python fern_scene.py -- \
  --out ./frames --start 1 --end 24 --total-frames 120 \
  --width 640 --height 360 --samples 24 --glb ./hero.glb
```

## GitHub Actions (20 Concurrent CPUs)
Copy `render_20shards.yml` into `.github/workflows/` in your documentary repo (alongside `blender_fern/fern_scene.py`), then trigger it from **Actions → Render Fern 3D Template (20 Concurrent CPUs)**.
