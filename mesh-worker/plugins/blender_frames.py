from __future__ import annotations

import shutil
import subprocess
import tarfile
from pathlib import Path

from plugins.base import BasePlugin, TaskContext

# Executed inside Blender 5.0.1 via `--python-exit-code 1 -P configure_render.py`
BLENDER_5_CONFIGURE_SCRIPT = """\
import sys
import bpy

argv = sys.argv
args = argv[argv.index("--") + 1:] if "--" in argv else []
engine = args[0] if len(args) > 0 else "CYCLES"
samples = int(args[1]) if len(args) > 1 else 32
out_pattern = args[2] if len(args) > 2 else "//frame_######"
start_frame = int(args[3]) if len(args) > 3 else 1
end_frame = int(args[4]) if len(args) > 4 else 1

scene = bpy.context.scene
scene.render.engine = engine
scene.render.threads_mode = "AUTO"
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = out_pattern
scene.frame_start = start_frame
scene.frame_end = end_frame

if engine == "CYCLES" and hasattr(scene, "cycles"):
    scene.cycles.samples = samples
    if hasattr(scene.cycles, "device"):
        scene.cycles.device = "CPU"

# Blender 5.0.1 safe guards for optional ShaderNodeTexSky properties
for world in bpy.data.worlds:
    if not world.use_nodes or not world.node_tree:
        continue
    for node in world.node_tree.nodes:
        if node.type == "TEX_SKY":
            if hasattr(node, "sky_type"):
                try:
                    node.sky_type = "SINGLE_SCATTERING"
                except Exception:
                    pass
            if hasattr(node, "aerosol_density"):
                try:
                    node.aerosol_density = float(getattr(node, "aerosol_density", 1.0))
                except Exception:
                    pass
"""


class BlenderFramesPlugin(BasePlugin):
    """Blender 5.0.1 compatible headless frame-range renderer (Map plugin).

    Uses `scene.render.threads_mode = "AUTO"`, `--python-exit-code 1`, and `hasattr()`
    guards on optional `ShaderNodeTexSky` properties (`sky_type="SINGLE_SCATTERING"`,
    `aerosol_density`).
    """

    name = "blender_frames"

    def execute(self, ctx: TaskContext) -> Path:
        blender_bin = shutil.which("blender")
        if not blender_bin:
            raise RuntimeError(
                "Blender binary not found on PATH. Install Blender 5.0.1+ on this worker "
                "or restrict --plugins to exclude blender_frames."
            )

        input_key = ctx.payload.get("input_key")
        if not input_key:
            raise RuntimeError("blender_frames payload missing input_key")

        start_frame = int(ctx.payload["start_frame"])
        end_frame = int(ctx.payload["end_frame"])
        engine = str(ctx.payload.get("engine", "CYCLES"))
        samples = int(ctx.payload.get("samples", 32))

        blend_path = ctx.download_input(input_key, ctx.workdir / "scene.blend")
        frames_dir = ctx.workdir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        cfg_script = ctx.workdir / "configure_render.py"
        cfg_script.write_text(BLENDER_5_CONFIGURE_SCRIPT, encoding="utf-8")

        output_pattern = str(frames_dir / "frame_######")
        cmd = [
            blender_bin,
            "-b",
            str(blend_path),
            "--python-exit-code",
            "1",
            "-P",
            str(cfg_script),
            "-a",
            "--",
            engine,
            str(samples),
            output_pattern,
            str(start_frame),
            str(end_frame),
        ]

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Blender 5.0.1 render failed (exit={proc.returncode}): "
                f"{proc.stderr[-800:] or proc.stdout[-800:]}"
            )

        rendered = sorted(frames_dir.glob("frame_*.png"))
        expected = end_frame - start_frame + 1
        if len(rendered) != expected:
            raise RuntimeError(f"Expected {expected} rendered PNGs, found {len(rendered)}")

        archive_path = ctx.workdir / f"shard_{int(ctx.payload['shard_index']):04d}.tar.gz"
        with tarfile.open(archive_path, "w:gz") as tar:
            for img in rendered:
                tar.add(img, arcname=img.name)

        return archive_path
