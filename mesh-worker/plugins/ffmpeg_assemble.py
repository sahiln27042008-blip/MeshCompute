from __future__ import annotations

import shutil
import subprocess
import tarfile
from pathlib import Path

from plugins.base import BasePlugin, TaskContext, sha256_file


class FfmpegAssemblePlugin(BasePlugin):
    """Reduce plugin supporting BOTH:
      1. PNG frame tar.gz shards (blender_frames / synthetic_frame) -> H.264 MP4
      2. MP4 video chunk shards (remotion_chunks) -> lossless `-c copy` concat MP4
    Verifies every shard's SHA-256 before stitching and validates final.mp4 via ffprobe.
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

        sorted_shards = sorted(shards, key=lambda s: int(s["shard_index"]))
        is_mp4_chunks = all(str(s["output_key"]).endswith(".mp4") for s in sorted_shards)
        out_mp4 = ctx.workdir / "final.mp4"

        if is_mp4_chunks:
            local_mp4s: list[Path] = []
            for shard in sorted_shards:
                local_path = ctx.download_input(
                    shard["output_key"], ctx.workdir / f"shard_{int(shard['shard_index']):04d}.mp4"
                )
                expected_sha = shard.get("output_sha256")
                if expected_sha and sha256_file(local_path) != expected_sha:
                    raise RuntimeError(f"SHA-256 mismatch on MP4 shard {shard['shard_index']}")
                local_mp4s.append(local_path)

            concat_file = ctx.workdir / "chunks.txt"
            concat_file.write_text(
                "\n".join(f"file '{p.resolve().as_posix()}'" for p in local_mp4s) + "\n",
                encoding="utf-8",
            )
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]
        else:
            fps = int(ctx.payload.get("fps", 24))
            frames_dir = ctx.workdir / "all_frames"
            frames_dir.mkdir(parents=True, exist_ok=True)

            for shard in sorted_shards:
                local_tar = ctx.download_input(
                    shard["output_key"], ctx.workdir / f"shard_{int(shard['shard_index']):04d}.tar.gz"
                )
                expected_sha = shard.get("output_sha256")
                if expected_sha and sha256_file(local_tar) != expected_sha:
                    raise RuntimeError(f"SHA-256 mismatch on shard {shard['shard_index']}")

                with tarfile.open(local_tar, "r:gz") as tar:
                    for member in tar.getmembers():
                        if not member.isfile() or not member.name.endswith(".png"):
                            continue
                        safe_name = Path(member.name).name
                        src = tar.extractfile(member)
                        if src is not None:
                            (frames_dir / safe_name).write_bytes(src.read())

            pngs = sorted(frames_dir.glob("*.png"))
            if not pngs:
                raise RuntimeError("No PNG frames extracted across all shards")

            frame_dur = 1.0 / max(1, fps)
            concat_file = ctx.workdir / "frames.txt"
            lines = []
            for p in pngs:
                lines.append(f"file '{p.resolve().as_posix()}'")
                lines.append(f"duration {frame_dur:.6f}")
            lines.append(f"file '{pngs[-1].resolve().as_posix()}'")
            concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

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
