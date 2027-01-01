"""MeshCompute v2 Reduce plugin: clip_vault_merge.

Downloads all `shard_XXXX.tar.gz` archives from R2, extracts `shard_XXXX.json` +
`vault_strips/*.jpg`, merges every segment idempotently into `clip_vault.db`
(SQLite + FTS5 + 384-dim embeddings), writes `ingest_summary.json`, and packs
everything into `vault_bundle.tar.gz`.
"""

from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from plugins.base import BasePlugin, TaskContext

_WORKER_ROOT = Path(__file__).resolve().parents[1]
if str(_WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKER_ROOT))

from vision_director.vault_db import ClipVaultDB


class ClipVaultMergePlugin(BasePlugin):
    name = "clip_vault_merge"

    def execute(self, ctx: TaskContext) -> Path:
        t0 = time.time()
        shards = list(ctx.payload.get("shard_outputs") or [])
        if not shards:
            raise RuntimeError("clip_vault_merge payload missing shard_outputs")

        out_dir = ctx.workdir / "bundle"
        strips_dir = out_dir / "vault_strips"
        strips_dir.mkdir(parents=True, exist_ok=True)
        vault_path = out_dir / "clip_vault.db"
        vault = ClipVaultDB(vault_path)

        backends: set[str] = set()
        models: set[str] = set()
        total_sources = 0
        total_segments = 0
        total_shard_sec = 0.0
        dl_secs: list[float] = []
        proc_secs: list[float] = []
        strips_copied = 0

        for idx, sh in enumerate(shards):
            if ctx.is_fenced():
                vault.close()
                raise RuntimeError("Worker fenced out during vault merge")
            key = sh["output_key"]
            tar_path = ctx.download_input(key, ctx.workdir / f"in_{idx:04d}.tar.gz")
            extract_dir = ctx.workdir / f"ext_{idx:04d}"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(extract_dir)

            for jpg in (extract_dir / "vault_strips").glob("*.jpg"):
                dest = strips_dir / jpg.name
                if not dest.exists():
                    dest.write_bytes(jpg.read_bytes())
                    strips_copied += 1

            for jf in sorted(extract_dir.glob("shard_*.json")):
                data: dict[str, Any] = json.loads(jf.read_text(encoding="utf-8"))
                if data.get("embedder_backend"):
                    backends.add(str(data["embedder_backend"]))
                if data.get("gemini_model"):
                    models.add(str(data["gemini_model"]))
                total_sources += int(data.get("sources_count", 0))
                total_shard_sec += float(data.get("total_sec", 0.0))
                dl_secs.append(float(data.get("dl_sec", 0.0)))
                proc_secs.append(float(data.get("proc_sec", 0.0)))
                for seg in data.get("segments", []):
                    emb = (
                        np.asarray(seg["embedding"], dtype=np.float32)
                        if seg.get("embedding") is not None
                        else None
                    )
                    vault.upsert_clip(seg, embedding=emb)
                    total_segments += 1

        vault.close()
        merge_sec = round(time.time() - t0, 2)
        summary = {
            "job_id": ctx.job_id,
            "shards_merged": len(shards),
            "total_videos": total_sources,
            "total_atomic_segments": total_segments,
            "strips_saved": strips_copied,
            "embedder_backends": sorted(backends),
            "gemini_models": sorted(models),
            "sum_shard_cpu_sec": round(total_shard_sec, 1),
            "avg_dl_sec": round(sum(dl_secs) / max(1, len(dl_secs)), 2),
            "avg_proc_sec": round(sum(proc_secs) / max(1, len(proc_secs)), 2),
            "merge_sec": merge_sec,
        }
        summary_path = out_dir / "ingest_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        bundle_path = ctx.workdir / "vault_bundle.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as tar:
            tar.add(vault_path, arcname="clip_vault.db")
            tar.add(summary_path, arcname="ingest_summary.json")
            for jpg in sorted(strips_dir.glob("*.jpg")):
                tar.add(jpg, arcname=f"vault_strips/{jpg.name}")
        return bundle_path
