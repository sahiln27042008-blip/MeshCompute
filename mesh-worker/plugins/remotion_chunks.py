from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
from pathlib import Path

from plugins.base import BasePlugin, TaskContext


class RemotionChunksPlugin(BasePlugin):
    """Map plugin: downloads a Remotion project bundle (.tar.gz) from R2, installs deps
    if node_modules is absent, and renders `--frames=start-end` into a shard MP4.
    """

    name = "remotion_chunks"

    def execute(self, ctx: TaskContext) -> Path:
        npx_bin = shutil.which("npx")
        if not npx_bin:
            raise RuntimeError("npx/Node.js not found on PATH for remotion_chunks")

        input_key = ctx.payload.get("input_key")
        composition = ctx.payload.get("composition")
        if not input_key or not composition:
            raise RuntimeError("remotion_chunks requires input_key and composition")

        entry_point = str(ctx.payload.get("entry_point") or "src/index.ts")
        start_frame = int(ctx.payload["start_frame"])
        end_frame = int(ctx.payload["end_frame"])
        shard_index = int(ctx.payload["shard_index"])

        bundle_tar = ctx.download_input(input_key, ctx.workdir / "project.tar.gz")
        project_dir = ctx.workdir / "project"
        project_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(bundle_tar, "r:gz") as tar:
            tar.extractall(project_dir)

        if not (project_dir / "node_modules").exists() and (project_dir / "package.json").exists():
            npm_bin = shutil.which("npm") or "npm"
            install = subprocess.run([npm_bin, "ci", "--no-audit", "--no-fund"], cwd=project_dir, capture_output=True, text=True, check=False)
            if install.returncode != 0:
                install2 = subprocess.run([npm_bin, "install", "--no-audit", "--no-fund"], cwd=project_dir, capture_output=True, text=True, check=False)
                if install2.returncode != 0:
                    raise RuntimeError(f"Remotion npm install failed: {install2.stderr[-600:]}")

        out_mp4 = ctx.workdir / f"shard_{shard_index:04d}.mp4"
        cmd = [
            npx_bin,
            "remotion",
            "render",
            entry_point,
            str(composition),
            str(out_mp4),
            f"--frames={start_frame}-{end_frame}",
            "--codec=h264",
            "--pixel-format=yuv420p",
        ]

        props = ctx.payload.get("props_json")
        if props:
            props_path = ctx.workdir / "props.json"
            props_path.write_text(json.dumps(props), encoding="utf-8")
            cmd.append(f"--props={props_path}")

        proc = subprocess.run(cmd, cwd=project_dir, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
            raise RuntimeError(f"Remotion render failed (exit={proc.returncode}): {proc.stderr[-800:] or proc.stdout[-800:]}")

        return out_mp4
