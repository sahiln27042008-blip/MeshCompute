#!/usr/bin/env python3
"""Dead-simple CLI helper for `editX` and manual job submission to mesh-control-plane v2.

Reads MESH_API_URL and MESH_API_TOKEN from environment variables.
Supports:
  - Uploading a local .blend or Remotion .tar.gz via POST /storage/presign
  - Submitting with a deterministic Idempotency-Key
  - Optional --wait polling + --download of the final output (or exit immediately for Telegram)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import requests


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def upload_to_r2(session: requests.Session, api_url: str, local_path: Path, key: str) -> str:
    r = session.post(f"{api_url}/storage/presign", json={"method": "PUT", "key": key}, timeout=30)
    r.raise_for_status()
    put_url = r.json()["url"]
    with local_path.open("rb") as f:
        up = requests.put(put_url, data=f, headers={"Content-Type": "application/octet-stream"}, timeout=600)
        up.raise_for_status()
    print(f"Uploaded {local_path.name} -> r2://{key}")
    return key


def download_from_r2(session: requests.Session, api_url: str, key: str, dest: Path) -> None:
    r = session.post(f"{api_url}/storage/presign", json={"method": "GET", "key": key}, timeout=30)
    r.raise_for_status()
    get_url = r.json()["url"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(get_url, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"Downloaded r2://{key} -> {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit jobs from editX / CLI to mesh-control-plane v2")
    parser.add_argument("--api-url", default=os.environ.get("MESH_API_URL", ""))
    parser.add_argument("--api-token", default=os.environ.get("MESH_API_TOKEN", ""))
    parser.add_argument("--idempotency-key", default="")
    parser.add_argument("--priority", type=int, default=10)
    parser.add_argument("--target-pool", default="", help="Optional target pool ID for explicit routing")
    parser.add_argument("--required-caps", default="", help="Optional comma-separated caps (e.g. gpu,vram:24gb)")
    parser.add_argument("--wait", action="store_true", help="Poll GET /jobs/<id> until COMPLETED or FAILED")
    parser.add_argument("--poll-sec", type=float, default=5.0)
    parser.add_argument("--download", default="", help="Optional local path to download final output when --wait completes")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bl = sub.add_parser("blender", help="Submit blender_frames job")
    p_bl.add_argument("--blend", default="", help="Local .blend file to upload to R2")
    p_bl.add_argument("--input-key", default="", help="Existing R2 key if already uploaded")
    p_bl.add_argument("--start", type=int, required=True)
    p_bl.add_argument("--end", type=int, required=True)
    p_bl.add_argument("--per-shard", type=int, default=20)
    p_bl.add_argument("--fps", type=int, default=24)
    p_bl.add_argument("--engine", default="CYCLES")
    p_bl.add_argument("--samples", type=int, default=32)

    p_rem = sub.add_parser("remotion", help="Submit remotion_chunks job")
    p_rem.add_argument("--bundle", default="", help="Local Remotion project .tar.gz to upload")
    p_rem.add_argument("--bundle-key", default="", help="Existing R2 key for project .tar.gz")
    p_rem.add_argument("--composition", required=True)
    p_rem.add_argument("--entry-point", default="src/index.ts")
    p_rem.add_argument("--start", type=int, required=True)
    p_rem.add_argument("--end", type=int, required=True)
    p_rem.add_argument("--per-shard", type=int, default=300)
    p_rem.add_argument("--fps", type=int, default=30)

    p_tts = sub.add_parser("tts", help="Submit orpheus_tts job")
    p_tts.add_argument("--script", required=True, help="Path to plain-text script file or raw text")
    p_tts.add_argument("--shards", type=int, default=3)

    p_syn = sub.add_parser("synthetic", help="Submit synthetic_frame test job")
    p_syn.add_argument("--start", type=int, default=1)
    p_syn.add_argument("--end", type=int, default=18)
    p_syn.add_argument("--per-shard", type=int, default=6)
    p_syn.add_argument("--fps", type=int, default=12)

    args = parser.parse_args()
    if not args.api_url or not args.api_token:
        parser.error("MESH_API_URL and MESH_API_TOKEN env vars (or --api-url/--api-token) are required")

    api_url = args.api_url.rstrip("/")
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {args.api_token}", "Content-Type": "application/json"})

    body: Dict[str, Any] = {"priority": args.priority}
    if args.cmd == "blender":
        input_key = args.input_key
        if args.blend:
            p = Path(args.blend)
            digest = sha256_file(p)[:16]
            input_key = upload_to_r2(session, api_url, p, f"inputs/blender/{digest}_{p.name}")
        if not input_key:
            parser.error("Provide --blend or --input-key")
        body["job_type"] = "blender_frames"
        body["spec"] = {
            "input_key": input_key,
            "start_frame": args.start,
            "end_frame": args.end,
            "frames_per_shard": args.per_shard,
            "fps": args.fps,
            "engine": args.engine,
            "samples": args.samples,
        }
    elif args.cmd == "remotion":
        input_key = args.bundle_key
        if args.bundle:
            p = Path(args.bundle)
            digest = sha256_file(p)[:16]
            input_key = upload_to_r2(session, api_url, p, f"inputs/remotion/{digest}_{p.name}")
        if not input_key:
            parser.error("Provide --bundle or --bundle-key")
        body["job_type"] = "remotion_chunks"
        body["spec"] = {
            "input_key": input_key,
            "composition": args.composition,
            "entry_point": args.entry_point,
            "start_frame": args.start,
            "end_frame": args.end,
            "frames_per_shard": args.per_shard,
            "fps": args.fps,
        }
    elif args.cmd == "tts":
        sp = Path(args.script)
        script_text = sp.read_text(encoding="utf-8") if sp.exists() else args.script
        body["job_type"] = "orpheus_tts"
        body["spec"] = {"script_text": script_text, "num_shards": args.shards}
    else:
        body["job_type"] = "synthetic_frame"
        body["spec"] = {
            "start_frame": args.start,
            "end_frame": args.end,
            "frames_per_shard": args.per_shard,
            "fps": args.fps,
        }

    idem = args.idempotency_key or hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
    if args.target_pool.strip():
        body["target_pool"] = args.target_pool.strip()
    if args.required_caps.strip():
        body["required_caps"] = [c.strip() for c in args.required_caps.split(",") if c.strip()]
    resp = session.post(f"{api_url}/jobs", headers={"Idempotency-Key": idem}, json=body, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    job = data["job"]
    job_id = job["job_id"]
    print(f"Submitted {job_id} ({job['job_type']}, shards={job['total_map_tasks']}, cache_hits={data.get('cache_hits', 0)}, status={job['status']})")

    if not args.wait:
        return

    while True:
        time.sleep(args.poll_sec)
        st = session.get(f"{api_url}/jobs/{job_id}", timeout=30)
        st.raise_for_status()
        j = st.json()["job"]
        print(f"  [{job_id}] status={j['status']} ({j['completed_map_tasks']}/{j['total_map_tasks']} shards)")
        if j["status"] == "COMPLETED":
            print(f"COMPLETED: output_key={j['output_key']} sha256={j['output_sha256']}")
            if args.download and j.get("output_key"):
                download_from_r2(session, api_url, j["output_key"], Path(args.download))
            return
        if j["status"] == "FAILED":
            print(f"FAILED: {j.get('error')}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
