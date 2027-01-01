"""MeshCompute v2 Map plugin: clip_vault_shard.

Downloads 1 (or more) raw videos directly from Google Drive (or R2) inside the worker,
runs HSV cut detection + 2x2 temporal filmstrips + Gemini VLM tagging (with rotating
GEMINI_API_KEYS + 429 failover + jitter/pacing) + 384-dim embeddings, and bundles
`shard_XXXX.json` + all referenced `strips/*.jpg` into `shard_XXXX.tar.gz`.
"""

from __future__ import annotations

import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

from plugins.base import BasePlugin, TaskContext

_WORKER_ROOT = Path(__file__).resolve().parents[1]
if str(_WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKER_ROOT))

from vision_director.atomic_splitter import split_video_to_atomic_segments
from vision_director.vault_db import BgeOnnxEmbedder, build_indexed_text


class ClipVaultShardPlugin(BasePlugin):
    name = "clip_vault"

    def execute(self, ctx: TaskContext) -> Path:
        t0 = time.time()
        drive_items = list(ctx.payload.get("drive_items") or [])
        input_keys = list(ctx.payload.get("input_keys") or [])
        domain = str(ctx.payload.get("domain", "football"))
        shard_index = int(ctx.payload.get("shard_index", 0))

        # Apply shard-specific Gemini pacing & key offset so 176 shards don't slam 1 key at T=0
        os.environ["GEMINI_KEY_OFFSET"] = str(shard_index)
        if ctx.payload.get("gemini_strict") is not None:
            os.environ["GEMINI_STRICT"] = "1" if ctx.payload.get("gemini_strict") else "0"
        if ctx.payload.get("gemini_jitter_max") is not None:
            os.environ["GEMINI_INITIAL_JITTER_MAX"] = str(ctx.payload["gemini_jitter_max"])
        if ctx.payload.get("gemini_batch_delay") is not None:
            os.environ["GEMINI_BATCH_DELAY_SEC"] = str(ctx.payload["gemini_batch_delay"])
        if ctx.payload.get("gemini_model"):
            os.environ["GEMINI_MODEL"] = str(ctx.payload["gemini_model"])

        strips_dir = ctx.workdir / "strips"
        strips_dir.mkdir(parents=True, exist_ok=True)
        embedder = BgeOnnxEmbedder()
        segments_out: list[dict[str, Any]] = []
        strip_files: set[Path] = set()
        work_items: list[tuple[str, Path]] = []

        t_dl = time.time()
        if drive_items:
            import gdown

            for idx, item in enumerate(drive_items):
                if ctx.is_fenced():
                    raise RuntimeError("Worker fenced out during Drive download")
                dest = ctx.workdir / f"drive_{idx:03d}.mp4"
                ok = False
                last_err = ""
                for attempt in range(3):
                    try:
                        out_file = gdown.download(id=item["id"], output=str(dest), quiet=True)
                        if out_file and dest.is_file() and dest.stat().st_size > 1000:
                            ok = True
                            break
                    except Exception as exc:
                        last_err = str(exc)
                    time.sleep(3 * (attempt + 1))
                if not ok:
                    raise RuntimeError(f"Drive download failed for {item.get('name', item['id'])}: {last_err}")
                work_items.append((item.get("name", item["id"]), dest))

        for idx, key in enumerate(input_keys):
            if ctx.is_fenced():
                raise RuntimeError("Worker fenced out during R2 download")
            dest = ctx.download_input(key, ctx.workdir / f"r2_{idx:03d}.mp4")
            work_items.append((key, dest))
        dl_sec = round(time.time() - t_dl, 2)

        t_proc = time.time()
        for ref, local_mp4 in work_items:
            if ctx.is_fenced():
                raise RuntimeError("Worker fenced out before processing video")
            segs = split_video_to_atomic_segments(local_mp4, strips_dir, domain=domain)
            for s in segs:
                d = s.to_dict()
                sp = Path(s.strip_path)
                if sp.is_file():
                    strip_files.add(sp)
                    d["strip_path"] = f"vault_strips/{sp.name}"
                doc = build_indexed_text(
                    action_verb=s.action_verb,
                    scene_caption=s.scene_caption,
                    subject=s.subject,
                    camera=s.camera,
                    energy=s.energy,
                )
                d["embedding"] = embedder.embed(doc).tolist()
                d["source_ref"] = ref
                segments_out.append(d)
            # Free disk immediately
            try:
                local_mp4.unlink(missing_ok=True)
            except Exception:
                pass
        proc_sec = round(time.time() - t_proc, 2)

        meta_path = ctx.workdir / f"shard_{shard_index:04d}.json"
        meta_path.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "shard_index": shard_index,
                    "domain": domain,
                    "embedder_backend": embedder.backend_name,
                    "gemini_model": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                    "sources_count": len(work_items),
                    "segments_count": len(segments_out),
                    "dl_sec": dl_sec,
                    "proc_sec": proc_sec,
                    "total_sec": round(time.time() - t0, 2),
                    "segments": segments_out,
                }
            ),
            encoding="utf-8",
        )

        # Bundle JSON + all referenced JPEG contact strips into 1 tarball so strips survive cleanup!
        archive_path = ctx.workdir / f"shard_{shard_index:04d}.tar.gz"
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(meta_path, arcname=meta_path.name)
            for sp in sorted(strip_files):
                tar.add(sp, arcname=f"vault_strips/{sp.name}")
        return archive_path
