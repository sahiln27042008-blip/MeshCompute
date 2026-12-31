from __future__ import annotations

import struct
import tarfile
import time
import zlib
from pathlib import Path

from plugins.base import BasePlugin, TaskContext


def _write_minimal_png(path: Path, width: int, height: int, rgb: tuple[int, int, int]) -> None:
    """Zero-dependency valid RGB PNG writer (uses Pillow if available, falls back to stdlib zlib)."""
    try:
        from PIL import Image, ImageDraw  # type: ignore

        img = Image.new("RGB", (width, height), rgb)
        draw = ImageDraw.Draw(img)
        draw.rectangle([12, 12, width - 12, height - 12], outline=(255, 255, 255), width=3)
        img.save(path, format="PNG")
        return
    except Exception:
        pass

    r, g, b = rgb
    raw_row = b"\x00" + bytes([r, g, b]) * width
    raw_data = raw_row * height

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw_data, level=6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


class SyntheticFramePlugin(BasePlugin):
    """Lightweight Map plugin for local end-to-end and chaos testing without Blender.

    Supports chaos injection via payload['chaos']:
      - sleep_ms: artificial delay per shard to test heartbeats / lease expiry
      - fail_shard: shard_index that raises a simulated crash
    """

    name = "synthetic_frame"

    def execute(self, ctx: TaskContext) -> Path:
        shard_index = int(ctx.payload["shard_index"])
        start_frame = int(ctx.payload["start_frame"])
        end_frame = int(ctx.payload["end_frame"])
        width = int(ctx.payload.get("width", 320))
        height = int(ctx.payload.get("height", 180))
        chaos = ctx.payload.get("chaos") or {}

        sleep_ms = int(chaos.get("sleep_ms", 0))
        if sleep_ms > 0:
            time.sleep(sleep_ms / 1000.0)

        if chaos.get("fail_shard") == shard_index:
            raise RuntimeError(f"Chaos injected crash on shard {shard_index}")

        frames_dir = ctx.workdir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        rendered: list[Path] = []
        for frame_no in range(start_frame, end_frame + 1):
            if ctx.is_fenced():
                raise RuntimeError("Worker fenced out during synthetic render")
            color = (
                (frame_no * 17 + shard_index * 53) % 256,
                (frame_no * 29 + 40) % 256,
                (frame_no * 43 + 90) % 256,
            )
            frame_path = frames_dir / f"frame_{frame_no:06d}.png"
            _write_minimal_png(frame_path, width, height, color)
            rendered.append(frame_path)

        archive_path = ctx.workdir / f"shard_{shard_index:04d}.tar.gz"
        with tarfile.open(archive_path, "w:gz") as tar:
            for img in rendered:
                tar.add(img, arcname=img.name)

        return archive_path
