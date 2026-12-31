#!/usr/bin/env python3
"""Universal mesh-worker v2 execution agent.

Features:
  - Pull mode (--loop / --once) and Push mode (--task-id / --epoch)
  - Background heartbeat thread with instant 409 fencing abort
  - True Lamport clock merge via X-Mesh-Lamport header
  - Direct R2 presigned GET/PUT (primary + secondary outputs) with SHA-256 verification
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plugins import PLUGIN_REGISTRY, get_plugin  # noqa: E402
from plugins.base import TaskContext  # noqa: E402


class MeshWorkerAgent:
    def __init__(
        self,
        api_url: str,
        api_token: str,
        worker_id: str,
        plugins: Optional[List[str]] = None,
        pool_id: Optional[str] = None,
        caps: Optional[List[str]] = None,
        heartbeat_sec: float = 30.0,
    ) -> None:
        self.api_url = api_url.strip().rstrip("/")
        api_token = api_token.strip()
        self.worker_id = worker_id.strip()
        self.plugins = plugins or list(PLUGIN_REGISTRY.keys())
        self.pool_id = pool_id
        self.caps = caps or []
        self.heartbeat_sec = heartbeat_sec
        self.lamport_ts = 0
        self._clock_lock = threading.Lock()
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json",
                "User-Agent": "mesh-worker/2.0",
            }
        )

    def _tick(self, received: int = 0) -> int:
        with self._clock_lock:
            self.lamport_ts = max(self.lamport_ts, received) + 1
            return self.lamport_ts

    def _merge_header(self, resp: requests.Response) -> None:
        raw = resp.headers.get("X-Mesh-Lamport")
        if raw and raw.isdigit():
            self._tick(int(raw))

    def claim_task(self) -> Optional[Dict[str, Any]]:
        ts = self._tick()
        resp = self.session.post(
            f"{self.api_url}/tasks/claim",
            headers={"X-Mesh-Lamport": str(ts)},
            json={
                "worker_id": self.worker_id,
                "plugins": self.plugins,
                "pool_id": self.pool_id,
                "caps": self.caps,
                "lamport_ts": ts,
            },
            timeout=30,
        )
        self._merge_header(resp)
        if resp.status_code == 204:
            return None
        resp.raise_for_status()
        return resp.json()

    def fetch_bundle(self, task_id: str, attempt_epoch: int) -> Dict[str, Any]:
        ts = self._tick()
        resp = self.session.get(
            f"{self.api_url}/tasks/{task_id}/bundle",
            headers={"X-Mesh-Lamport": str(ts)},
            params={"epoch": attempt_epoch},
            timeout=30,
        )
        self._merge_header(resp)
        resp.raise_for_status()
        return resp.json()

    def execute_bundle(self, bundle: Dict[str, Any]) -> bool:
        task = bundle["task"]
        io_cfg = bundle["io"]
        task_id = task["task_id"]
        job_id = task["job_id"]
        attempt_epoch = int(task["attempt_epoch"])
        plugin_name = task["plugin"]

        stop_evt = threading.Event()
        fenced_evt = threading.Event()

        def heartbeat_loop() -> None:
            while not stop_evt.wait(self.heartbeat_sec):
                try:
                    ts = self._tick()
                    hb = self.session.post(
                        f"{self.api_url}/tasks/{task_id}/heartbeat",
                        headers={"X-Mesh-Lamport": str(ts)},
                        json={"attempt_epoch": attempt_epoch, "lamport_ts": ts},
                        timeout=15,
                    )
                    self._merge_header(hb)
                    if hb.status_code == 409:
                        fenced_evt.set()
                        stop_evt.set()
                        return
                except Exception:
                    pass

        hb_thread = threading.Thread(target=heartbeat_loop, daemon=True)
        hb_thread.start()

        workdir = Path(tempfile.mkdtemp(prefix=f"mesh_{task_id}_"))
        try:
            plugin = get_plugin(plugin_name)
            ctx = TaskContext(
                task_id=task_id,
                job_id=job_id,
                attempt_epoch=attempt_epoch,
                plugin=plugin_name,
                payload=bundle["payload"],
                input_get_urls=io_cfg.get("input_get_urls") or {},
                output_key=io_cfg["output_key"],
                output_put_url=io_cfg["output_put_url"],
                workdir=workdir,
                is_fenced=fenced_evt.is_set,
                secondary_output_key=io_cfg.get("secondary_output_key"),
                secondary_put_url=io_cfg.get("secondary_put_url"),
            )
            artifact_path = plugin.execute(ctx)
            digest = ctx.upload_output(artifact_path)

            ts = self._tick()
            commit = self.session.post(
                f"{self.api_url}/tasks/{task_id}/complete",
                headers={"X-Mesh-Lamport": str(ts)},
                json={
                    "attempt_epoch": attempt_epoch,
                    "output_key": io_cfg["output_key"],
                    "output_sha256": digest,
                    "lamport_ts": ts,
                },
                timeout=30,
            )
            self._merge_header(commit)
            if commit.status_code == 409:
                print(f"[{self.worker_id}] Fenced out on commit for {task_id} (epoch={attempt_epoch})")
                return False
            commit.raise_for_status()
            print(f"[{self.worker_id}] Completed {task_id} (plugin={plugin_name}, sha256={digest[:12]}...)")
            return True
        except Exception as exc:
            tb_tail = traceback.format_exc()[-900:]
            err_msg = f"{type(exc).__name__}: {exc}\n{tb_tail}"
            print(f"[{self.worker_id}] Task {task_id} failed: {err_msg}", file=sys.stderr)
            if not fenced_evt.is_set():
                try:
                    ts = self._tick()
                    self.session.post(
                        f"{self.api_url}/tasks/{task_id}/fail",
                        headers={"X-Mesh-Lamport": str(ts)},
                        json={"attempt_epoch": attempt_epoch, "error": err_msg, "lamport_ts": ts},
                        timeout=15,
                    )
                except Exception:
                    pass
            return False
        finally:
            stop_evt.set()
            hb_thread.join(timeout=2.0)
            shutil.rmtree(workdir, ignore_errors=True)

    def run_once(self) -> bool:
        bundle = self.claim_task()
        if not bundle:
            return False
        return self.execute_bundle(bundle)

    def run_loop(self, poll_sec: float = 3.0) -> None:
        print(f"[{self.worker_id}] Polling {self.api_url} for plugins={self.plugins}")
        while True:
            try:
                worked = self.run_once()
                if not worked:
                    time.sleep(poll_sec)
            except KeyboardInterrupt:
                print(f"[{self.worker_id}] Shutting down.")
                return
            except Exception as exc:
                print(f"[{self.worker_id}] Poll error: {exc}", file=sys.stderr)
                time.sleep(poll_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="mesh-worker v2 universal execution agent")
    parser.add_argument("--api-url", default=os.environ.get("MESH_API_URL", ""))
    parser.add_argument("--api-token", default=os.environ.get("MESH_API_TOKEN", ""))
    parser.add_argument("--worker-id", default=os.environ.get("WORKER_ID", f"worker-{os.getpid()}"))
    parser.add_argument("--plugins", default="", help="Comma-separated plugin allowlist")
    parser.add_argument("--pool-id", default=os.environ.get("MESH_POOL_ID", ""), help="Optional worker pool ID")
    parser.add_argument("--caps", default=os.environ.get("MESH_CAPS", ""), help="Comma-separated capability tags (e.g. gpu,vram:24gb)")
    parser.add_argument("--heartbeat-sec", type=float, default=30.0)
    parser.add_argument("--poll-sec", type=float, default=3.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--task-id", default="")
    parser.add_argument("--epoch", type=int, default=0)
    args = parser.parse_args()

    if not args.api_url or not args.api_token:
        parser.error("MESH_API_URL (--api-url) and MESH_API_TOKEN (--api-token) are required")

    allowed = [p.strip() for p in args.plugins.split(",") if p.strip()] or None
    caps = [c.strip() for c in args.caps.split(",") if c.strip()]
    agent = MeshWorkerAgent(
        api_url=args.api_url,
        api_token=args.api_token,
        worker_id=args.worker_id,
        plugins=allowed,
        pool_id=args.pool_id.strip() or None,
        caps=caps,
        heartbeat_sec=args.heartbeat_sec,
    )

    if args.task_id:
        bundle = agent.fetch_bundle(args.task_id, args.epoch)
        ok = agent.execute_bundle(bundle)
        sys.exit(0 if ok else 1)
    elif args.loop:
        agent.run_loop(poll_sec=args.poll_sec)
    else:
        agent.run_once()


if __name__ == "__main__":
    main()
