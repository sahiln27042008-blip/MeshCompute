#!/usr/bin/env python3
"""Headless Kaggle on-demand pull worker for MeshCompute.

Reads MESH_API_URL and MESH_API_TOKEN from Kaggle Secrets (never hardcoded).
Auto-exits after 2 consecutive empty polls so zero Kaggle quota is wasted.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]


def run(cmd: list[str], env: dict[str, str] | None = None) -> int:
    return subprocess.run(cmd, env=env, check=False).returncode


def main() -> None:
    secrets = UserSecretsClient()
    api_url = secrets.get_secret("MESH_API_URL").strip().rstrip("/")
    api_token = secrets.get_secret("MESH_API_TOKEN").strip()
    caps = os.environ.get("MESH_CAPS", "cpu,gpu").strip()
    worker_id = f"kaggle-{socket.gethostname()}-{uuid.uuid4().hex[:6]}"

    print(f"[{worker_id}] Booting Kaggle MeshCompute worker (caps={caps})")
    repo_dir = Path("/tmp/MeshCompute")
    if repo_dir.exists():
        run(["git", "-C", str(repo_dir), "pull", "--ff-only"])
    else:
        run(["git", "clone", "--depth", "1", "https://github.com/sahiln27042008-blip/MeshCompute.git", str(repo_dir)])

    run(["apt-get", "-qq", "update"])
    run(["apt-get", "-qq", "install", "-y", "ffmpeg"])
    run([sys.executable, "-m", "pip", "install", "-q", "-r", str(repo_dir / "mesh-worker" / "requirements.txt")])

    env = os.environ.copy()
    env["MESH_API_URL"] = api_url
    env["MESH_API_TOKEN"] = api_token
    env["WORKER_ID"] = worker_id

    agent_py = str(repo_dir / "mesh-worker" / "agent.py")
    empty_streak = 0
    while empty_streak < 2:
        t0 = time.time()
        rc = run([sys.executable, agent_py, "--once", "--caps", caps], env=env)
        elapsed = time.time() - t0
        # If --once returned in <2.5s with exit 0, queue was likely empty
        if rc == 0 and elapsed < 2.5:
            empty_streak += 1
            time.sleep(2.0)
        elif rc == 0:
            empty_streak = 0
        else:
            print(f"[{worker_id}] Task exited rc={rc}; continuing", file=sys.stderr)
            empty_streak += 1
            time.sleep(2.0)

    print(f"[{worker_id}] Queue empty — exiting cleanly to save Kaggle quota.")


if __name__ == "__main__":
    main()
