from __future__ import annotations

import shutil
import subprocess
import tarfile
from pathlib import Path

from plugins.base import BasePlugin, TaskContext, sha256_file


class FfmpegAssemblePlugin(BasePlugin):
    """Reduce plugin: downloads all map shard archives, verifies every shard SHA-256,
    extracts frames in deterministic order, stitches H.264 MP4 via FFmpeg, and verifies
    the output stream with ffprobe.
    """

    name = "ffmpeg_assemble"

    def execute(self, ctx: TaskContext) -> Path:
        ffmpeg_bin = shutil.which("ffmpeg")
        ffprobe_bin = shutil.which("ffprobe")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg binary not found on PATH")

        shards = ctx.payload.get("shard_outputs") or []
        if not shards:
            raise RuntimeError("ffmpeg_assemble payload missing shard_outputs")

        fps = int(ctx.payload.get("fps", 24))
        frames_dir = ctx.workdir / "all_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        for shard in sorted(shards, key=lambda s: int(s["shard_index"])):
            output_key = shard["output_key"]
            expected_sha = shard.get("output_sha256")
            local_tar = ctx.download_input(output_key, ctx.workdir / f"shard_{int(shard['shard_index']):04d}.tar.gz")

            if expected_sha:
                actual_sha = sha256_file(local_tar)
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"SHA-256 mismatch on shard {shard['shard_index']}: "
                        f"expected {expected_sha}, got {actual_sha}"
                    )

            with tarfile.open(local_tar, "r:gz") as tar:
                for member in tar.getmembers():
                    if not member.isfile() or not member.name.endswith(".png"):
                        continue
                    safe_name = Path(member.name).name
                    src = tar.extractfile(member)
                    if src is None:
                        continue
                    (frames_dir / safe_name).write_bytes(src.read())

        pngs = sorted(frames_dir.glob("*.png"))
        if not pngs:
            raise RuntimeError("No PNG frames extracted across all shards")

        # Write concat demuxer list so arbitrary starting frame numbers assemble cleanly
        frame_dur = 1.0 / max(1, fps)
        concat_file = ctx.workdir / "frames.txt"
        lines = []
        for p in pngs:
            lines.append(f"file '{p.resolve().as_posix()}'")
            lines.append(f"duration {frame_dur:.6f}")
        # FFmpeg concat demuxer requires repeating the last frame without duration
        lines.append(f"file '{pngs[-1].resolve().as_posix()}'")
        concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        out_mp4 = ctx.workdir / "final.mp4"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-vsync",
            "vfr",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg assembly failed ({proc.returncode}): {proc.stderr[-600:]}")

        if ffprobe_bin:
            probe = subprocess.run(
                [ffprobe_bin, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height", "-of", "csv=p=0", str(out_mp4)],
                capture_output=True,
                text=True,
                check=False,
            )
            if probe.returncode != 0 or "h264" not in probe.stdout:
                raise RuntimeError(f"ffprobe validation failed: {probe.stdout} {probe.stderr}")

        return out_mp4
