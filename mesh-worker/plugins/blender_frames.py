from __future__ import annotations

import shutil
import subprocess
import tarfile
from pathlib import Path

from plugins.base import BasePlugin, TaskContext


class BlenderFramesPlugin(BasePlugin):
    """Headless Blender frame-range renderer (Map plugin).

    Downloads the .blend asset via presigned R2 GET URL, renders [start_frame..end_frame]
    as 6-digit zero-padded PNGs, and packages them into a deterministic tar.gz shard archive.
    """

    name = "blender_frames"

    def execute(self, ctx: TaskContext) -> Path:
        blender_bin = shutil.which("blender")
        if not blender_bin:
            raise RuntimeError(
                "Blender binary not found on PATH. Install Blender on this worker "
                "or restrict this worker's --plugins to exclude blender_frames."
            )

        input_key = ctx.payload.get("input_key")
        if not input_key:
            raise RuntimeError("blender_frames payload missing input_key")

        start_frame = int(ctx.payload["start_frame"])
        end_frame = int(ctx.payload["end_frame"])
        engine = str(ctx.payload.get("engine", "CYCLES"))

        blend_path = ctx.download_input(input_key, ctx.workdir / "scene.blend")
        frames_dir = ctx.workdir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        output_pattern = str(frames_dir / "frame_######")
        cmd = [
            blender_bin,
            "-b",
            str(blend_path),
            "-E",
            engine,
            "-o",
            output_pattern,
            "-F",
            "PNG",
            "-s",
            str(start_frame),
            "-e",
            str(end_frame),
            "-a",
        ]

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Blender exited {proc.returncode}: {proc.stderr[-600:]}")

        rendered = sorted(frames_dir.glob("frame_*.png"))
        expected = end_frame - start_frame + 1
        if len(rendered) != expected:
            raise RuntimeError(f"Expected {expected} rendered PNGs, found {len(rendered)}")

        archive_path = ctx.workdir / f"shard_{int(ctx.payload['shard_index']):04d}.tar.gz"
        with tarfile.open(archive_path, "w:gz") as tar:
            for img in rendered:
                tar.add(img, arcname=img.name)

        return archive_path
